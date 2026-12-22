#!/usr/bin/env python3
"""Differential test: the CPU backend against the translated SPIR-V running on a Vulkan device.

Run from anywhere after building (see README.md in this folder). Exit code 0 only when every kernel gives the same result."""
import os, random, struct, subprocess, sys, shutil, glob

from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = str(HERE.parents[1])
AIR2SPIRV = f"{REPO}/target/release/air2spirv"
CPURUN = f"{REPO}/target/release/examples/cpu_run"
VKRUN = f"{HERE}/vkrun"
VKIMG = f"{HERE}/vkimg"
WORK = f"{REPO}/target/vulkan-check"
ENV = dict(os.environ)
LVP = "/usr/share/vulkan/icd.d/lvp_icd.json"  # the software driver (llvmpipe), when installed
if os.path.exists(LVP) and "VK_ICD_FILENAMES" not in ENV:
    ENV["VK_ICD_FILENAMES"] = LVP
rng = random.Random(12345)

missing = [p for p in (AIR2SPIRV, CPURUN, VKRUN, VKIMG) if not os.path.exists(p)]
if missing:
    print("missing programs (see README.md for how to build them):")
    for p in missing: print("  " + p)
    sys.exit(2)

def words(vals, fmt):  return b"".join(struct.pack("<" + fmt, v) for v in vals)
def zeros(n):          return bytes(n)

results = []

def run_case(name, module, entry, groups, tpt, buffers, compare, extra=()):
    """buffers: {slot: bytes}; compare: {slot: (dtype, options)}"""
    d = f"{WORK}/{name}"
    shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    specs = []
    for slot, data in buffers.items():
        p = f"{d}/b{slot}.bin"; open(p, "wb").write(data); specs.append(f"{slot}:{p}")
    # CPU interpreter
    r = subprocess.run([CPURUN, module, entry, *map(str, groups), *map(str, tpt), *specs, *extra], capture_output=True, text=True)
    if r.returncode != 0:
        results.append((name, "CPU-ERROR", r.stderr.strip()[:140])); return
    # translate
    r = subprocess.run([AIR2SPIRV, module, "-o", d], capture_output=True, text=True)
    spv = f"{d}/{entry}.spv"
    if not os.path.exists(spv):
        results.append((name, "NO-SPIRV", (r.stdout + r.stderr).strip().replace("\n", " ")[:150])); return
    v = subprocess.run(["spirv-val", spv], capture_output=True, text=True)
    if v.returncode != 0:
        results.append((name, "INVALID", v.stderr.strip()[:140])); return
    # run on Vulkan
    r = subprocess.run([VKRUN, spv, entry, *map(str, groups), *map(str, tpt), *specs], capture_output=True, text=True, env=ENV, timeout=60)
    if r.returncode != 0:
        results.append((name, "VK-ERROR", r.stderr.strip()[:140])); return
    problems = []
    for slot, (dtype, opts) in compare.items():
        n = len(buffers[slot])
        a = open(f"{d}/b{slot}.bin.cpuout", "rb").read()[:n]
        b = open(f"{d}/b{slot}.bin.vkout", "rb").read()[:n]
        fmt = {"f": "f", "i": "i", "u": "I"}[dtype]
        x = list(struct.unpack(f"<{n // 4}{fmt}", a)); y = list(struct.unpack(f"<{n // 4}{fmt}", b))
        if "sort" in opts: x.sort(); y.sort()
        skip = set(opts.get("skip", []))
        bad = []
        for i, (p, q) in enumerate(zip(x, y)):
            if i in skip: continue
            same = (p == q) if dtype != "f" else abs(p - q) <= 1e-4 * (1 + abs(p))
            if not same: bad.append((i, p, q))
        if bad: problems.append(f"slot {slot}: {len(bad)} of {len(x)} differ, first: index {bad[0][0]} cpu={bad[0][1]} vulkan={bad[0][2]}")
    results.append((name, "SAME" if not problems else "DIFFERENT", "; ".join(problems)))

# ---- A. their 12 control-flow kernels:  K(out buffer 0, gid)
for bc in sorted(glob.glob(f"{REPO}/tests/data/cf_*.bc")):
    name = os.path.basename(bc)[:-3]
    run_case(name, bc, "K", (2, 1, 1), (32, 1, 1), {0: zeros(64 * 4)}, {0: ("u", {})})

# ---- B. real kernels compiled by Apple's compiler
S = f"{REPO}/tests/data/samples"
fl = lambda n: [rng.uniform(-50, 50) for _ in range(n)]
run_case("k_add", f"{S}/07_compute.metallib", "k_add", (4, 1, 1), (64, 1, 1),
         {0: words(fl(256), "f"), 1: words(fl(256), "f"), 2: zeros(1024)}, {2: ("f", {})})
N = 64
perm = list(range(N)); rng.shuffle(perm)
params = struct.pack("<3f f 2f f 3f I", 1.0, 2.0, 3.0, 2.0, 0.5, 9.0, 10.0, 100.0, 200.0, 300.0, 7) + zeros(64 - 56)
particles = b"".join(struct.pack("<3f f 3f f", *fl(3), 0, *fl(3), 0) for _ in range(N))
run_case("k_layouts", f"{S}/08_buffer_layouts.metallib", "k_layouts", (2, 1, 1), (32, 1, 1),
         {0: params, 1: particles, 2: zeros(N * 16), 3: words(perm, "I")},
         {1: ("f", {"skip": [i for i in range(N * 8) if i % 8 in (3, 7)]}), 2: ("f", {"skip": [i for i in range(N * 4) if i % 4 == 3]})})
run_case("k_builtins", f"{S}/09_compute_builtins.metallib", "k_builtins", (4, 1, 1), (16, 1, 1), {0: zeros(64 * 4)}, {0: ("u", {})})
run_case("k_builtins_2d", f"{S}/11_compute_builtins_2d.metallib", "k_builtins_2d", (2, 2, 1), (4, 2, 1), {0: zeros(32 * 4)}, {0: ("u", {})})
vals = [rng.randint(-1000, 1000) for _ in range(128)]
run_case("k_atomics", f"{S}/13_atomics.metallib", "k_atomics", (4, 1, 1), (32, 1, 1),
         {0: zeros(4), 1: words([0, -2**31, 2**31 - 1], "i"), 2: words(vals, "i")}, {0: ("u", {}), 1: ("i", {})})
run_case("k_cas_loop", f"{S}/15_cas.metallib", "k_cas_loop", (2, 1, 1), (32, 1, 1), {0: zeros(4)}, {0: ("u", {})})
run_case("k_cas_nonzero", f"{S}/15_cas.metallib", "k_cas_nonzero", (1, 1, 1), (32, 1, 1),
         {0: words([5], "I"), 1: zeros(32 * 4)}, {0: ("u", {}), 1: ("u", {"sort": 1})})
run_case("k_more_atomics", f"{S}/16_more_atomics.metallib", "k_more_atomics", (2, 1, 1), (32, 1, 1),
         {0: words([1000, 0xFFFFFFFF, 0, 0, 0, 0xFFFFFFFF], "I"), 1: words([0, 7, 0], "i")},
         {0: ("u", {}), 1: ("i", {"skip": [0]})})

# ---- C. threadgroup memory, barriers and threadgroup atomics
run_case("k_reduce", f"{S}/12_threadgroup_reduce.metallib", "k_reduce", (4, 1, 1), (64, 1, 1),
         {0: words(fl(256), "f"), 1: zeros(16)}, {1: ("f", {})}, extra=["tg:0:256"])
run_case("k_static_tile", f"{S}/12_threadgroup_reduce.metallib", "k_static_tile", (3, 1, 1), (64, 1, 1),
         {0: zeros(3 * 64 * 4)}, {0: ("f", {})})
run_case("k_threadgroup_atomics", f"{S}/17_threadgroup_atomics.metallib", "k_threadgroup_atomics", (4, 1, 1), (64, 1, 1),
         {0: zeros(16)}, {0: ("u", {})})

# ---- E. SIMD-group functions. Metal's SIMD-group has 32 lanes; a Vulkan subgroup has whatever the
# device uses, so the CPU backend is told to use the same width for the comparison.
def subgroup_size():
    try:
        out = subprocess.run(["vulkaninfo"], capture_output=True, text=True, env=ENV, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    import re
    m = re.search(r"subgroupSize\s*=\s*(\d+)", out)
    return int(m.group(1)) if m else None

sg = subgroup_size()
if sg is None:
    print("note: vulkaninfo did not report a subgroup size: the SIMD-group kernels are not run")
else:
    for name, module, fmt in (("k_simd", "14_simd", "f"), ("k_simd_more", "18_simd_more", "f"), ("k_ballot", "19_simd_ballot", "u")):
        # shuffle_up / shuffle_down past the edge of a SIMD-group is undefined in Metal (the CPU backend
        # gives the lane its own value, llvmpipe wraps around), so the first and last lane of each
        # group are left out for the kernel that does that
        skip = [i for i in range(64) if i % sg in (0, sg - 1)] if name == "k_simd_more" else []
        run_case(name, f"{S}/{module}.metallib", name, (1, 1, 1), (64, 1, 1),
                 {0: zeros(64 * 4)}, {0: (fmt, {"skip": skip})}, extra=[f"simd:{sg}"])

# ---- D. textures: a compute kernel that reads one image, swizzles and writes another
def run_texture_copy():
    name = "k_texture_copy"
    d = f"{WORK}/{name}"; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    W, H = 20, 12   # not a multiple of the 8x8 groups: the kernel checks the size itself
    src, dst = f"{d}/src.bin", f"{d}/dst.bin"
    open(src, "wb").write(words([rng.uniform(0, 1) for _ in range(W * H * 4)], "f"))
    open(dst, "wb").write(zeros(W * H * 16))
    module = f"{S}/20_texture_read_write.metallib"
    groups, tpt = (3, 2, 1), (8, 8, 1)
    r = subprocess.run([CPURUN, module, name, *map(str, groups), *map(str, tpt), f"tex:0:{W}x{H}:{src}", f"tex:1:{W}x{H}:{dst}"], capture_output=True, text=True)
    if r.returncode != 0:
        results.append((name, "CPU-ERROR", r.stderr.strip()[:140])); return
    r = subprocess.run([AIR2SPIRV, module, "-o", d], capture_output=True, text=True)
    spv = f"{d}/{name}.spv"
    v = subprocess.run(["spirv-val", spv], capture_output=True, text=True) if os.path.exists(spv) else None
    if v is None or v.returncode != 0:
        results.append((name, "NO-SPIRV", (r.stdout + r.stderr).strip().replace("\n", " ")[:140])); return
    r = subprocess.run([VKIMG, spv, name, *map(str, groups), *map(str, tpt), str(W), str(H), src, dst], capture_output=True, text=True, env=ENV, timeout=60)
    if r.returncode != 0:
        results.append((name, "VK-ERROR", r.stderr.strip()[:140])); return
    n = W * H * 4
    a = struct.unpack(f"<{n}f", open(f"{dst}.cpuout", "rb").read()[:n * 4])
    b = struct.unpack(f"<{n}f", open(f"{dst}.vkout", "rb").read()[:n * 4])
    bad = [(i, p, q) for i, (p, q) in enumerate(zip(a, b)) if abs(p - q) > 1e-5]
    nonzero = sum(1 for p in a if p != 0)
    if nonzero == 0: results.append((name, "DIFFERENT", "the CPU result is all zeros")); return
    results.append((name, "SAME" if not bad else "DIFFERENT", "" if not bad else f"{len(bad)} of {n} differ, first: index {bad[0][0]} cpu={bad[0][1]} vulkan={bad[0][2]}"))
run_texture_copy()

width = max(len(r[0]) for r in results)
same = 0
for name, status, note in results:
    print(f"{name:<{width}}  {status:<10} {note}")
    same += status == "SAME"
print(f"\n{same} of {len(results)} identical")
sys.exit(0 if same == len(results) else 1)
