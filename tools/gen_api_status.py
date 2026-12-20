#!/usr/bin/env python3
"""Make docs/API-STATUS.md from docs/data/metal-api-index.txt and docs/data/implemented.tsv."""
import re
from collections import OrderedDict, defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent.parent
index = OrderedDict()
cur = None
for line in (root / "docs/data/metal-api-index.txt").read_text().splitlines():
    if line.startswith("#") or not line.strip():
        continue
    if line.startswith("  "):
        kind, name = line.strip().split(" ", 1)
        index[cur]["members"].append((kind, name))
    else:
        head = line.split()
        cur = head[1]
        index[cur] = {"kind": head[0], "header": line[line.rfind("[") + 1:-1], "members": []}

impl = {}
for line in (root / "docs/data/implemented.tsv").read_text().splitlines():
    if line.startswith("#") or not line.strip():
        continue
    f = line.split("\t")
    f += [""] * (5 - len(f))
    impl[(f[0], f[1])] = (f[2], f[3], f[4])

# every implemented member must exist in the real API
bad = [k for k in impl if k[0] not in index or k[1] not in {m for _, m in index[k[0]]["members"]}]
if bad:
    raise SystemExit(f"implemented.tsv names something that is not in Metal: {bad}")

AREAS = [
    ("Metal 4 (MTL4*)", lambda n: n.startswith("MTL4")),
    ("Ray tracing and acceleration structures", lambda n: "Acceleration" in n or "Intersection" in n or "Instance" in n or "Curve" in n),
    ("Textures, samplers and pixel formats", lambda n: any(k in n for k in ("Texture", "Sampler", "Stencil", "Attachment"))),
    ("Render pipelines and render encoding", lambda n: any(k in n for k in ("Render", "Vertex", "Tile", "Mesh", "Depth", "Rasterization", "Stage"))),
    ("Compute pipelines and compute encoding", lambda n: any(k in n for k in ("Compute", "Dispatch", "Linked", "Visible"))),
    ("Command queues, buffers and encoders", lambda n: any(k in n for k in ("Command", "Blit", "Encoder", "Parallel", "Capture", "Log"))),
    ("Buffers, heaps and resources", lambda n: any(k in n for k in ("Buffer", "Heap", "Resource", "Fence", "Event", "Residency", "Tensor"))),
    ("Libraries, functions and shader linking", lambda n: any(k in n for k in ("Library", "Function", "Binary", "Archive", "Argument", "Dynamic", "Compiler", "Pipeline"))),
    ("Counters, indirect commands and I/O", lambda n: any(k in n for k in ("Counter", "Indirect", "IO", "Statistic"))),
]

def area(n):
    for title, test in AREAS:
        if test(n):
            return title
    return "Device and other"

stats = defaultdict(lambda: [0, 0, 0])  # area -> [protocols, members, implemented]
total_members = 0
impl_members = 0
for n, it in index.items():
    a = area(n)
    members = {m for _, m in it["members"]}
    done = sum(1 for m in members if (n, m) in impl)
    stats[a][0] += 1
    stats[a][1] += len(members)
    stats[a][2] += done
    total_members += len(members)
    impl_members += done

out = []
w = out.append
w("# Metal API coverage\n")
w("This page is **generated** by `tools/gen_api_status.py` from `docs/data/metal-api-index.txt`")
w("(the names in Apple's public Metal headers) and `docs/data/implemented.tsv` (what OpenMetal provides).")
w("Do not edit it by hand.\n")
w(f"Metal has **{len(index)}** protocols and classes with **{total_members}** methods and properties.")
w(f"OpenMetal implements **{impl_members}** of them ({impl_members * 100 / total_members:.1f}%).")
w("So far this covers the compute path: devices, buffers, libraries, compute pipelines, command")
w("queues and buffers, and the compute encoder. Everything else is still to do; see `ROADMAP.md`.\n")
w("Every name below was checked against the real Metal headers: a name that is not in Metal makes the generator fail.\n")
w("## What is implemented\n")
w("| Metal protocol | Metal member | OpenMetal | Status | Note |")
w("| --- | --- | --- | --- | --- |")
for (p, m), (rust, st, note) in impl.items():
    w(f"| `{p}` | `{m}` | `{rust}` | {st} | {note} |")
w("\n## Coverage by area\n")
w("| Area | Protocols and classes | Members | Implemented |")
w("| --- | ---: | ---: | ---: |")
for title, (p, m, d) in sorted(stats.items(), key=lambda kv: -kv[1][1]):
    w(f"| {title} | {p} | {m} | {d} |")
w("\n## Every protocol and class\n")
w("| Name | Kind | Members | Implemented | Header |")
w("| --- | --- | ---: | ---: | --- |")
for n, it in index.items():
    members = {m for _, m in it["members"]}
    done = sum(1 for m in members if (n, m) in impl)
    w(f"| `{n}` | {it['kind']} | {len(members)} | {done} | {it['header']} |")
(root / "docs/API-STATUS.md").write_text("\n".join(out) + "\n")
print(f"{len(index)} protocols/classes, {total_members} members, {impl_members} implemented")
