//! AIR (LLVM IR from Apple's Metal compiler) to SPIR-V for Vulkan.
//!
//! Step 2 handles one entry point (vertex or fragment) with straight-line
//! code: arithmetic, vectors, local arrays, math calls and the shader
//! inputs/outputs. Branches, loops, buffers, textures and compute come in
//! later steps. Anything not supported gives a clear error.

use crate::ir::*;
use crate::cfg::Term;
use crate::spirv::*;
use std::collections::HashMap;
use std::fmt;

#[derive(Debug)]
pub struct TranslateError(pub String);

impl fmt::Display for TranslateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}
impl std::error::Error for TranslateError {}

type Res<T> = std::result::Result<T, TranslateError>;

fn bail<T>(s: impl Into<String>) -> Res<T> {
    Err(TranslateError(s.into()))
}

/// A resource the Vulkan pipeline must provide for this shader.
#[derive(Debug, Clone)]
pub struct Binding {
    pub set: u32,
    pub binding: u32,
    pub kind: &'static str,
    pub name: String,
    pub read_only: bool,
}

pub struct Translation {
    pub words: Vec<u32>,
    pub warnings: Vec<String>,
    pub bindings: Vec<Binding>,
}

#[derive(Clone, Copy)]
enum L {
    Id(u32),
    /// zext/sext of a 32-bit integer to 64 bits, made only if really needed
    Widened { src: u32, signed: bool, ty: TypeId },
    /// pointer-to-pointer bitcast (only lifetime markers use these)
    PtrCast,
    /// a buffer argument: element 0 of a runtime array in a storage buffer
    BufferBase { var: u32, elem: TypeId },
    /// a threadgroup memory argument: an array in workgroup storage
    TgBase { var: u32, elem: TypeId },
    /// a texture argument (its image variable and how the shader uses it)
    Tex { var: u32, img: u32, kind: TexKind, access: TexAccess },
    /// a sampler argument
    Samp { var: u32 },
    /// the result of a sample or read: the colour (Metal also returns a residency flag)
    Sampled { color: u32 },
    /// what `air.get_read_sampler` returns; only passed on to `read`
    ReadSampler,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum TexKind {
    Tex2D,
    Tex2DArray,
    Cube,
    Depth2D,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum TexAccess {
    Sample,
    Read,
    Write,
}

struct Tr<'a> {
    m: &'a Module,
    f: &'a Function,
    b: Builder,
    types: HashMap<TypeId, u32>,
    laid: HashMap<TypeId, u32>,
    blocks: HashMap<TypeId, u32>,
    vals: HashMap<ValueId, L>,
    consts: HashMap<ValueId, u32>,
    glsl: Option<u32>,
    wg_size: Option<u32>,
    vars: Vec<Vec<u32>>,
    code: Vec<Vec<u32>>,
    warnings: Vec<String>,
    bindings: Vec<Binding>,
    lowering: Vec<TypeId>,
    const_depth: u32,
    /// `constexpr` samplers of the shader: global value -> variable
    samplers: HashMap<ValueId, u32>,
}

struct OutVar {
    var: u32,
}

#[derive(Clone, Copy)]
enum Adapt {
    None,
    Extract0,
    Shuffle2,
}

/// A shader input that is read from an Input variable at the start.
struct InputLoad {
    arg: ValueId,
    /// the Input variable, or None when `value` is a ready constant
    var: Option<u32>,
    var_ty: u32,
    value: u32,
    adapt: Adapt,
    arg_ty: u32,
}

pub fn translate(m: &Module, entry: &EntryPoint) -> Res<Translation> {
    let model = match entry.stage {
        Stage::Vertex => EXEC_VERTEX,
        Stage::Fragment => EXEC_FRAGMENT,
        Stage::Kernel => EXEC_GLCOMPUTE,
    };
    let f = &m.functions[entry.function];
    if f.is_decl || f.blocks.is_empty() {
        return bail("entry point has no body");
    }
    // a block that calls discard_fragment ends there (OpKill); only its branch may follow the call
    let mut kills = std::collections::HashSet::new();
    for (bi, insts) in f.blocks.iter().enumerate() {
        for (k, inst) in insts.iter().enumerate() {
            let Op::Call { callee, .. } = &inst.op else { continue };
            let Some(ValueKind::Function(fi)) = m.value(f, *callee).map(|v| &v.kind) else { continue };
            if m.functions[*fi].name == "air.discard_fragment" {
                if k + 2 != insts.len() || !matches!(insts[k + 1].op, Op::Br(_)) {
                    return bail("discard_fragment must be the last thing a block does before it branches");
                }
                kills.insert(bi);
            }
        }
    }
    let plan = crate::cfg::structure(f, &kills).map_err(TranslateError)?;
    let mut t = Tr {
        m,
        f,
        b: Builder::new(),
        types: HashMap::new(),
        laid: HashMap::new(),
        blocks: HashMap::new(),
        vals: HashMap::new(),
        consts: HashMap::new(),
        glsl: None,
        wg_size: None,
        vars: Vec::new(),
        code: Vec::new(),
        warnings: Vec::new(),
        bindings: Vec::new(),
        lowering: Vec::new(),
        const_depth: 0,
        samplers: HashMap::new(),
    };
    t.b.capability(CAP_SHADER);

    let void = t.b.type_decl(OP_TYPE_VOID, &[]);
    let fn_ty = t.b.type_decl(OP_TYPE_FUNCTION, &[void]);
    let fn_id = t.b.id();
    let mut interface: Vec<u32> = Vec::new();

    if entry.stage == Stage::Kernel {
        // Vulkan needs the threadgroup size at pipeline creation: spec constants 0, 1, 2
        t.workgroup_size();
        t.warnings.push(
            "compute: set specialization constants 0, 1, 2 to the threadgroup size (Metal's threadsPerThreadgroup)".into(),
        );
    }

    // ---- inputs
    let mut in_loc = 0u32;
    let mut input_loads: Vec<InputLoad> = Vec::new();
    let mut used_slots: Vec<u32> = Vec::new();
    let mut covered = vec![false; f.args.len()];
    for item in &entry.inputs {
        let idx = item.first_int().ok_or_else(|| TranslateError("input without an argument index".into()))? as usize;
        let arg = *f.args.get(idx).ok_or_else(|| TranslateError(format!("input refers to missing argument {idx}")))?;
        covered[idx] = true;
        let llty = f.values[idx].ty;
        let kind = item.kind().unwrap_or("").to_string();

        if kind == "air.buffer" && matches!(m.ty(llty), Type::Ptr { addrspace: 3, .. }) {
            t.threadgroup_input(item, llty, arg)?;
            continue;
        }
        if kind == "air.buffer" {
            let slot = t.buffer_input(item, llty, arg)?;
            if used_slots.contains(&slot) {
                return bail(format!("two buffers use slot {slot}"));
            }
            used_slots.push(slot);
            continue;
        }
        if kind == "air.texture" {
            t.texture_input(item, arg)?;
            continue;
        }
        if kind == "air.sampler" {
            t.sampler_input(item, arg)?;
            continue;
        }
        if entry.stage == Stage::Kernel {
            let load = t.compute_input(&kind, llty, arg)?;
            if let Some(v) = load.var {
                if let Some(n) = item.after("air.arg_name") {
                    t.b.name(v, n);
                }
                interface.push(v);
            }
            input_loads.push(load);
            continue;
        }

        let ty = t.lower_type(llty)?;
        let ptr = t.b.type_decl(OP_TYPE_POINTER, &[SC_INPUT, ty]);
        let var = t.b.global_variable(ptr, SC_INPUT);
        if let Some(n) = item.after("air.arg_name") {
            t.b.name(var, n);
        }
        match (entry.stage, kind.as_str()) {
            (Stage::Vertex, "air.vertex_id") => {
                t.expect_int32(llty, "vertex_id")?;
                t.b.decorate(var, DEC_BUILTIN, &[BI_VERTEX_INDEX]);
                t.warn("vertex_id maps to Vulkan VertexIndex, which also includes the draw's first vertex; Metal's vertex_id does not");
            }
            (Stage::Vertex, "air.instance_id") => {
                t.expect_int32(llty, "instance_id")?;
                t.b.decorate(var, DEC_BUILTIN, &[BI_INSTANCE_INDEX]);
                t.warn("instance_id maps to Vulkan InstanceIndex, which also includes the draw's first instance; Metal's instance_id does not");
            }
            (Stage::Vertex, "air.vertex_input") => {
                // ints are [argument index, attribute location, 1] (checked on real Apple output)
                let loc = item.ints().get(1).copied().unwrap_or(0) as u32;
                t.b.decorate(var, DEC_LOCATION, &[loc]);
            }
            (Stage::Fragment, "air.position") => {
                t.b.decorate(var, DEC_BUILTIN, &[BI_FRAG_COORD]);
            }
            (Stage::Fragment, "air.primitive_id") => {
                t.expect_int32(llty, "primitive_id")?;
                t.b.decorate(var, DEC_BUILTIN, &[BI_PRIMITIVE_ID]);
                t.b.decorate(var, DEC_FLAT, &[]);
                t.b.capability(CAP_GEOMETRY);
                t.warn("primitive_id: Vulkan only has PrimitiveId in a fragment shader when the device supports geometry shaders");
            }
            (Stage::Fragment, "air.point_coord") => {
                t.b.decorate(var, DEC_BUILTIN, &[BI_POINT_COORD]);
            }
            (Stage::Fragment, "air.front_facing") => {
                t.b.decorate(var, DEC_BUILTIN, &[BI_FRONT_FACING]);
            }
            (Stage::Fragment, "air.fragment_input") => {
                t.b.decorate(var, DEC_LOCATION, &[in_loc]);
                in_loc += 1;
                if item.has("air.flat") {
                    t.b.decorate(var, DEC_FLAT, &[]);
                }
                if item.has("air.no_perspective") {
                    t.b.decorate(var, DEC_NO_PERSPECTIVE, &[]);
                }
                if item.has("air.centroid") {
                    t.b.decorate(var, DEC_CENTROID, &[]);
                }
                if item.has("air.sample") {
                    t.b.decorate(var, DEC_SAMPLE, &[]);
                }
            }
            (_, k) => return bail(format!("unsupported shader input '{k}' (not implemented yet)")),
        }
        interface.push(var);
        input_loads.push(InputLoad { arg, var: Some(var), var_ty: ty, value: 0, adapt: Adapt::None, arg_ty: ty });
    }
    if let Some(i) = covered.iter().position(|c| !c) {
        return bail(format!("argument {i} is not described by the shader metadata"));
    }

    // ---- outputs
    let ret_ty = match m.ty(f.fn_type) {
        Type::Func { ret, .. } => *ret,
        _ => return bail("entry point has no function type"),
    };
    let out_types: Vec<TypeId> = match m.ty(ret_ty) {
        Type::Void => Vec::new(),
        Type::Struct { elems, .. } => elems.clone(),
        _ => vec![ret_ty],
    };
    if out_types.len() != entry.outputs.len() {
        return bail(format!(
            "the shader returns {} value(s) but its metadata describes {}",
            out_types.len(),
            entry.outputs.len()
        ));
    }
    let mut out_loc = 0u32;
    let mut depth_mode: Option<u32> = None;
    let mut outs: Vec<OutVar> = Vec::new();
    for (k, item) in entry.outputs.iter().enumerate() {
        let ty = t.lower_type(out_types[k])?;
        let ptr = t.b.type_decl(OP_TYPE_POINTER, &[SC_OUTPUT, ty]);
        let var = t.b.global_variable(ptr, SC_OUTPUT);
        if let Some(n) = item.after("air.arg_name") {
            t.b.name(var, n);
        }
        let kind = item.kind().unwrap_or("").to_string();
        match (entry.stage, kind.as_str()) {
            (Stage::Vertex, "air.position") => t.b.decorate(var, DEC_BUILTIN, &[BI_POSITION]),
            (Stage::Vertex, "air.point_size") => t.b.decorate(var, DEC_BUILTIN, &[BI_POINT_SIZE]),
            (Stage::Vertex, "air.vertex_output") => {
                t.b.decorate(var, DEC_LOCATION, &[out_loc]);
                out_loc += 1;
            }
            (Stage::Fragment, "air.render_target") => {
                let ints = item.ints();
                let rt = ints.first().copied().unwrap_or(0) as u32;
                if ints.get(1).copied().unwrap_or(0) != 0 {
                    return bail("dual-source blending outputs are not supported yet");
                }
                t.b.decorate(var, DEC_LOCATION, &[rt]);
            }
            (Stage::Fragment, "air.depth") => {
                t.b.decorate(var, DEC_BUILTIN, &[BI_FRAG_DEPTH]);
                depth_mode = Some(if item.has("air.greater") {
                    MODE_DEPTH_GREATER
                } else if item.has("air.less") {
                    MODE_DEPTH_LESS
                } else {
                    MODE_DEPTH_REPLACING
                });
            }
            (_, k) => return bail(format!("unsupported shader output '{k}' (not implemented yet)")),
        }
        interface.push(var);
        outs.push(OutVar { var });
    }

    // ---- body
    let labels: Vec<u32> = plan.blocks.iter().map(|_| t.b.id()).collect();
    // phi results get their ids first: a loop reads values that are defined later
    let mut syn_ids: Vec<u32> = Vec::new();
    for _ in &plan.syn_types {
        syn_ids.push(t.b.id());
    }
    let mut phi_ids: Vec<Vec<u32>> = vec![Vec::new(); plan.blocks.len()];
    for &bi in &plan.order {
        for p in &plan.blocks[bi].phis {
            let id = match p.syn {
                Some(k) => syn_ids[k],
                None => t.b.id(),
            };
            if let Some(v) = p.result {
                t.vals.insert(v, L::Id(id));
            }
            phi_ids[bi].push(id);
        }
    }
    let mut loads: Vec<Vec<u32>> = Vec::new();
    for il in &input_loads {
        let mut v = match il.var {
            Some(var) => {
                let r = t.b.id();
                loads.push(enc(OP_LOAD, &[il.var_ty, r, var]));
                r
            }
            None => il.value,
        };
        match il.adapt {
            Adapt::None => {}
            Adapt::Extract0 => {
                let r = t.b.id();
                loads.push(enc(OP_COMPOSITE_EXTRACT, &[il.arg_ty, r, v, 0]));
                v = r;
            }
            Adapt::Shuffle2 => {
                let r = t.b.id();
                loads.push(enc(OP_VECTOR_SHUFFLE, &[il.arg_ty, r, v, v, 0, 1]));
                v = r;
            }
        }
        t.vals.insert(il.arg, L::Id(v));
    }
    let mut block_code: Vec<Vec<u32>> = vec![Vec::new(); plan.blocks.len()];
    for &bi in &plan.order {
        let pb = &plan.blocks[bi];
        let start = t.code.len();
        let mut ended = false;
        if let Some(src) = pb.src {
            for inst in &f.blocks[src] {
                if ended {
                    if matches!(inst.op, Op::Br(_)) {
                        continue; // the branch after discard_fragment: the block ends in OpKill
                    }
                    return bail("code after the end of a block");
                }
                if t.inst(inst, &outs)? {
                    ended = true;
                }
            }
        }
        match pb.term {
            Term::End => {
                if pb.src.is_none() {
                    t.code.push(enc(OP_UNREACHABLE, &[]));
                } else if !ended {
                    return bail("function does not return");
                }
            }
            Term::Br(x) => {
                t.merge_decl(pb.merge, &labels);
                t.code.push(enc(OP_BRANCH, &[labels[x]]));
            }
            Term::Cond { cond, t: tt, f: ff } => {
                let c = t.val(cond)?;
                t.merge_decl(pb.merge, &labels);
                t.code.push(enc(OP_BRANCH_CONDITIONAL, &[c, labels[tt], labels[ff]]));
            }
        }
        block_code[bi] = t.code.split_off(start).into_iter().flatten().collect();
    }
    // phi inputs can refer to values from later blocks, so they come last
    let mut block_phis: Vec<Vec<u32>> = vec![Vec::new(); plan.blocks.len()];
    for &bi in &plan.order {
        for (k, p) in plan.blocks[bi].phis.iter().enumerate() {
            let ty = t.lower_type(p.ty)?;
            let mut w = vec![ty, phi_ids[bi][k]];
            for (src, from) in &p.inc {
                let v = match src {
                    crate::cfg::Src::Syn(k) => syn_ids[*k],
                    crate::cfg::Src::Val(v) => match t.vals.get(v) {
                        Some(L::Id(i)) => *i,
                        Some(_) => return bail("this kind of value cannot be used by a phi node yet"),
                        None => t.val(*v)?,
                    },
                };
                w.push(v);
                w.push(labels[*from]);
            }
            block_phis[bi].extend(enc(OP_PHI, &w));
        }
    }

    let mut words = Vec::new();
    words.extend(enc(OP_FUNCTION, &[void, fn_id, 0, fn_ty]));
    for (n, &bi) in plan.order.iter().enumerate() {
        words.extend(enc(OP_LABEL, &[labels[bi]]));
        if n == 0 {
            for v in &t.vars {
                words.extend(v);
            }
            for l in &loads {
                words.extend(l);
            }
        }
        words.extend(&block_phis[bi]);
        words.extend(&block_code[bi]);
    }
    words.extend(enc(OP_FUNCTION_END, &[]));
    t.b.function_words(words);
    t.b.name(fn_id, "main");
    t.b.entry_point(model, fn_id, &entry.name, &interface);
    if entry.stage == Stage::Fragment {
        t.b.execution_mode(fn_id, MODE_ORIGIN_UPPER_LEFT, &[]);
        if let Some(mode) = depth_mode {
            // DepthGreater and DepthLess are refinements: DepthReplacing is still required
            t.b.execution_mode(fn_id, MODE_DEPTH_REPLACING, &[]);
            if mode != MODE_DEPTH_REPLACING {
                t.b.execution_mode(fn_id, mode, &[]);
            }
        }
    }
    let warnings = std::mem::take(&mut t.warnings);
    let bindings = std::mem::take(&mut t.bindings);
    Ok(Translation { words: t.b.finish(), warnings, bindings })
}

impl<'a> Tr<'a> {
    /// `air.atomic.global.<op>[.<s|u>].i32(pointer, value, ...)`. Only 32-bit
    /// integers in buffers. Metal's memory order and scope arguments are not
    /// translated: every atomic is relaxed at device scope, as in the samples.
    fn atomic_call(&mut self, rest: &str, args: &[ValueId], inst: &Inst) -> Res<Option<u32>> {
        let parts: Vec<&str> = rest.split('.').collect();
        if parts.len() < 3 {
            return bail(format!("unsupported function call 'air.atomic.{rest}' (not implemented yet)"));
        }
        if parts[0] != "global" && parts[0] != "local" {
            return bail(format!("unsupported function call 'air.atomic.{rest}'"));
        }
        let space = if parts[0] == "local" { 3 } else { 1 };
        if parts[parts.len() - 1] != "i32" {
            return bail(format!("unsupported function call 'air.atomic.{rest}' (only 32-bit atomics are implemented)"));
        }
        let op = parts[1];
        let signed = parts.len() == 4 && parts[2] == "s";
        let Some(&ptr_v) = args.first() else { return bail("an atomic needs a pointer") };
        match self.m.type_of(Some(self.f), ptr_v).map(|t| self.m.ty(t)) {
            Some(Type::Ptr { elem, addrspace }) if *addrspace == space && matches!(self.m.ty(*elem), Type::Int(32)) => {}
            _ => return bail("an atomic must work on a 32-bit integer in a device buffer or in threadgroup memory"),
        }
        let ptr = self.val(ptr_v)?;
        let scope = self.const_u32(if space == 3 { 2 } else { 1 }); // Workgroup or Device
        let sem = self.const_u32(0); // Relaxed
        self.warn("atomics are translated as relaxed, at device or workgroup scope");
        let value = |t: &mut Self, i: usize| -> Res<u32> {
            match args.get(i) {
                Some(&v) => t.val(v),
                None => bail("an atomic is missing its value"),
            }
        };
        let rty = if inst.ty == self.void_ty() { None } else { Some(self.lower_type(inst.ty)?) };
        let simple = |t: &mut Self, opcode: u16, v: u32| -> Res<Option<u32>> {
            let Some(ty) = rty else { return bail("an atomic operation without a result") };
            Ok(Some(t.emit(opcode, ty, &[ptr, scope, sem, v])))
        };
        match op {
            "load" => {
                let Some(ty) = rty else { return bail("an atomic load without a result") };
                Ok(Some(self.emit(OP_ATOMIC_LOAD, ty, &[ptr, scope, sem])))
            }
            "store" => {
                let v = value(self, 1)?;
                self.code.push(enc(OP_ATOMIC_STORE, &[ptr, scope, sem, v]));
                Ok(None)
            }
            "add" => { let v = value(self, 1)?; simple(self, OP_ATOMIC_I_ADD, v) }
            "sub" => { let v = value(self, 1)?; simple(self, OP_ATOMIC_I_SUB, v) }
            "and" => { let v = value(self, 1)?; simple(self, OP_ATOMIC_AND, v) }
            "or" => { let v = value(self, 1)?; simple(self, OP_ATOMIC_OR, v) }
            "xor" => { let v = value(self, 1)?; simple(self, OP_ATOMIC_XOR, v) }
            "xchg" => { let v = value(self, 1)?; simple(self, OP_ATOMIC_EXCHANGE, v) }
            "min" => { let v = value(self, 1)?; simple(self, if signed { OP_ATOMIC_S_MIN } else { OP_ATOMIC_U_MIN }, v) }
            "max" => { let v = value(self, 1)?; simple(self, if signed { OP_ATOMIC_S_MAX } else { OP_ATOMIC_U_MAX }, v) }
            "cmpxchg" => {
                if parts[2] != "weak" {
                    return bail(format!("unsupported function call 'air.atomic.{rest}' (only the weak form has been seen)"));
                }
                // (pointer, pointer to the expected value, desired): returns the old value and,
                // when that is not the expected one, stores it into `expected`
                let Some(&exp_v) = args.get(1) else { return bail("compare-exchange needs a pointer to the expected value") };
                let exp_ptr = self.val(exp_v)?;
                let desired = value(self, 2)?;
                let Some(ty) = rty else { return bail("compare-exchange without a result") };
                let expected = self.emit(OP_LOAD, ty, &[exp_ptr]);
                let old = self.emit(OP_ATOMIC_COMPARE_EXCHANGE, ty, &[ptr, scope, sem, sem, desired, expected]);
                let bool_ty = self.b.type_decl(OP_TYPE_BOOL, &[]);
                let differs = self.emit(OP_I_NOT_EQUAL, bool_ty, &[old, expected]);
                let to_store = self.emit(OP_SELECT, ty, &[differs, old, expected]);
                self.code.push(enc(OP_STORE, &[exp_ptr, to_store]));
                Ok(Some(old))
            }
            other => bail(format!("unsupported function call 'air.atomic.{other}' (not implemented yet)")),
        }
    }

    /// Subgroup operations need SPIR-V 1.3 (Vulkan 1.1) and their capabilities.
    fn use_subgroups(&mut self, caps: &[u32]) {
        self.b.version = self.b.version.max(0x0001_0300);
        self.b.capability(CAP_GROUP_NON_UNIFORM);
        for &c in caps {
            self.b.capability(c);
        }
    }

    /// A lane number or delta: a constant 16-bit value becomes a 32-bit constant.
    fn lane_operand(&mut self, id: ValueId) -> Res<u32> {
        match self.m.int_const(self.f, id) {
            Some(v) => Ok(self.const_u32(v as u32)),
            None => self.val(id),
        }
    }

    /// `air.simd_*`: SIMD-group functions as Vulkan subgroup operations. A Metal SIMD-group has 32
    /// lanes and a Vulkan subgroup has whatever the device uses, so results that depend on the
    /// width (a sum, a prefix sum, a ballot) are only the same when the sizes are.
    fn simd_call(&mut self, name: &str, args: &[ValueId], inst: &Inst) -> Res<()> {
        let rest = &name["air.simd_".len()..];
        let mut parts = rest.split('.');
        let op = parts.next().unwrap_or("");
        let unsigned = rest.split('.').any(|p| p == "u");
        let unsupported = || TranslateError(format!("SIMD function '{name}' is not implemented yet"));
        let arg = |i: usize| args.get(i).copied().ok_or_else(unsupported);
        let scope = self.const_u32(3); // Subgroup
        let rty = self.lower_type(inst.ty)?;
        let float = matches!(self.m.ty(inst.ty), Type::Float);
        let int32 = matches!(self.m.ty(inst.ty), Type::Int(32));
        let reduce = |t: &mut Self, opcode: u16, group_op: u32, v: u32| -> Res<u32> {
            t.use_subgroups(&[CAP_GROUP_NON_UNIFORM_ARITHMETIC]);
            Ok(t.emit(opcode, rty, &[scope, group_op, v]))
        };
        let r = match op {
            "sum" | "min" | "max" | "prefix_inclusive_sum" | "prefix_exclusive_sum" => {
                if !float && !int32 {
                    return Err(unsupported());
                }
                let group_op = match op {
                    "prefix_inclusive_sum" => 1,
                    "prefix_exclusive_sum" => 2,
                    _ => 0,
                };
                let opcode = match (op, float) {
                    ("min", true) => OP_GROUP_NON_UNIFORM_F_MIN,
                    ("min", false) => if unsigned { OP_GROUP_NON_UNIFORM_U_MIN } else { OP_GROUP_NON_UNIFORM_S_MIN },
                    ("max", true) => OP_GROUP_NON_UNIFORM_F_MAX,
                    ("max", false) => if unsigned { OP_GROUP_NON_UNIFORM_U_MAX } else { OP_GROUP_NON_UNIFORM_S_MAX },
                    (_, true) => OP_GROUP_NON_UNIFORM_F_ADD,
                    (_, false) => OP_GROUP_NON_UNIFORM_I_ADD,
                };
                let v = self.val(arg(0)?)?;
                reduce(self, opcode, group_op, v)?
            }
            "broadcast_first" => {
                self.use_subgroups(&[CAP_GROUP_NON_UNIFORM_BALLOT]);
                let v = self.val(arg(0)?)?;
                self.emit(OP_GROUP_NON_UNIFORM_BROADCAST_FIRST, rty, &[scope, v])
            }
            "shuffle" | "shuffle_down" | "shuffle_up" => {
                let (opcode, cap) = match op {
                    "shuffle" => (OP_GROUP_NON_UNIFORM_SHUFFLE, CAP_GROUP_NON_UNIFORM_SHUFFLE),
                    "shuffle_down" => (OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN, CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE),
                    _ => (OP_GROUP_NON_UNIFORM_SHUFFLE_UP, CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE),
                };
                self.use_subgroups(&[cap]);
                let v = self.val(arg(0)?)?;
                let lane = self.lane_operand(arg(1)?)?;
                self.emit(opcode, rty, &[scope, v, lane])
            }
            "all" | "any" => {
                self.use_subgroups(&[CAP_GROUP_NON_UNIFORM_VOTE]);
                let p = self.val(arg(0)?)?;
                self.emit(if op == "all" { OP_GROUP_NON_UNIFORM_ALL } else { OP_GROUP_NON_UNIFORM_ANY }, rty, &[scope, p])
            }
            "ballot" => {
                // Metal's simd_vote is 64 bits wide; SPIR-V gives 4 words (128 lanes)
                if !matches!(self.m.ty(inst.ty), Type::Int(64)) {
                    return Err(unsupported());
                }
                self.use_subgroups(&[CAP_GROUP_NON_UNIFORM_BALLOT]);
                self.b.capability(CAP_INT64);
                let u32t = self.b.type_decl(OP_TYPE_INT, &[32, 0]);
                let v4 = self.b.type_decl(OP_TYPE_VECTOR, &[u32t, 4]);
                let p = self.val(arg(0)?)?;
                let ballot = self.emit(OP_GROUP_NON_UNIFORM_BALLOT, v4, &[scope, p]);
                let lo = self.emit(OP_COMPOSITE_EXTRACT, u32t, &[ballot, 0]);
                let hi = self.emit(OP_COMPOSITE_EXTRACT, u32t, &[ballot, 1]);
                let lo64 = self.emit(OP_U_CONVERT, rty, &[lo]);
                let hi64 = self.emit(OP_U_CONVERT, rty, &[hi]);
                let c32 = self.const_u32(32);
                let shifted = self.emit(OP_SHIFT_LEFT_LOGICAL, rty, &[hi64, c32]);
                self.emit(OP_BITWISE_OR, rty, &[lo64, shifted])
            }
            _ => return Err(unsupported()),
        };
        if let Some(res) = inst.result {
            self.vals.insert(res, L::Id(r));
        }
        Ok(())
    }

    /// `air.wg.barrier(mem_flags, scope)`: bit 0 device memory, bit 1 threadgroup
    /// memory, bit 2 textures. The execution scope is always the workgroup.
    fn barrier(&mut self, args: &[ValueId]) -> Res<()> {
        let flags = args.first().and_then(|&a| self.m.int_const(self.f, a)).ok_or_else(|| TranslateError("a barrier's memory flags are not a constant".into()))? as u32;
        let mut sem = if flags & 7 != 0 { 0x8 } else { 0 }; // AcquireRelease
        if flags & 1 != 0 {
            sem |= 0x40; // UniformMemory (buffers)
        }
        if flags & 2 != 0 {
            sem |= 0x100; // WorkgroupMemory
        }
        if flags & 4 != 0 {
            sem |= 0x800; // ImageMemory
        }
        let exec = self.const_u32(2); // Workgroup
        let mem = self.const_u32(if flags & 1 != 0 { 1 } else { 2 }); // Device or Workgroup
        let sem = self.const_u32(sem);
        self.code.push(enc(OP_CONTROL_BARRIER, &[exec, mem, sem]));
        Ok(())
    }

    fn void_ty(&self) -> TypeId {
        self.m.types.iter().position(|t| matches!(t, Type::Void)).map(|i| i as TypeId).unwrap_or(TypeId::MAX)
    }

    /// The merge instruction that goes right before a block's branch.
    fn merge_decl(&mut self, m: crate::cfg::Merge, labels: &[u32]) {
        match m {
            crate::cfg::Merge::None => {}
            crate::cfg::Merge::Selection(x) => self.code.push(enc(OP_SELECTION_MERGE, &[labels[x], 0])),
            crate::cfg::Merge::Loop { merge, cont } => self.code.push(enc(OP_LOOP_MERGE, &[labels[merge], labels[cont], 0])),
        }
    }

    fn warn(&mut self, s: &str) {
        if !self.warnings.iter().any(|w| w == s) {
            self.warnings.push(s.to_string());
        }
    }

    fn expect_int32(&self, ty: TypeId, what: &str) -> Res<()> {
        if matches!(self.m.ty(ty), Type::Int(32)) {
            Ok(())
        } else {
            bail(format!("{what} must be a 32-bit integer"))
        }
    }

    fn emit(&mut self, op: u16, ty: u32, extra: &[u32]) -> u32 {
        let r = self.b.id();
        let mut w = vec![ty, r];
        w.extend_from_slice(extra);
        self.code.push(enc(op, &w));
        r
    }

    // ----------------------------------------------------------- types

    fn lower_type(&mut self, ty: TypeId) -> Res<u32> {
        if let Some(&i) = self.types.get(&ty) {
            return Ok(i);
        }
        if self.lowering.contains(&ty) {
            return bail("a type contains itself");
        }
        self.lowering.push(ty);
        let r = self.lower_type_inner(ty);
        self.lowering.pop();
        let id = r?;
        self.types.insert(ty, id);
        Ok(id)
    }

    fn lower_type_inner(&mut self, ty: TypeId) -> Res<u32> {
        let m = self.m;
        let id = match m.ty(ty).clone() {
            Type::Void => self.b.type_decl(OP_TYPE_VOID, &[]),
            Type::Int(1) => self.b.type_decl(OP_TYPE_BOOL, &[]),
            Type::Int(w) => {
                match w {
                    8 => self.b.capability(CAP_INT8),
                    16 => self.b.capability(CAP_INT16),
                    32 => {}
                    64 => self.b.capability(CAP_INT64),
                    _ => return bail(format!("unsupported integer width {w}")),
                }
                self.b.type_decl(OP_TYPE_INT, &[w, 0])
            }
            Type::Half => {
                self.b.capability(CAP_FLOAT16);
                self.b.type_decl(OP_TYPE_FLOAT, &[16])
            }
            Type::Float => self.b.type_decl(OP_TYPE_FLOAT, &[32]),
            Type::Double => {
                self.b.capability(CAP_FLOAT64);
                self.b.type_decl(OP_TYPE_FLOAT, &[64])
            }
            Type::Vector { n, elem } => {
                if !(2..=4).contains(&n) {
                    return bail(format!("vectors with {n} elements are not supported"));
                }
                let e = self.lower_type(elem)?;
                self.b.type_decl(OP_TYPE_VECTOR, &[e, n])
            }
            Type::Array { n, elem } => {
                let e = self.lower_type(elem)?;
                let len = self.const_u32(n as u32);
                self.b.type_decl(OP_TYPE_ARRAY, &[e, len])
            }
            Type::Struct { elems, .. } => {
                let mut ids = Vec::new();
                for e in elems {
                    ids.push(self.lower_type(e)?);
                }
                self.b.type_decl(OP_TYPE_STRUCT, &ids)
            }
            Type::Ptr { elem, addrspace } => match addrspace {
                0 => {
                    let e = self.lower_type(elem)?;
                    self.b.type_decl(OP_TYPE_POINTER, &[SC_FUNCTION, e])
                }
                1 | 2 => {
                    let e = self.lower_laid(elem)?;
                    self.b.type_decl(OP_TYPE_POINTER, &[SC_STORAGE_BUFFER, e])
                }
                3 => {
                    let e = self.lower_type(elem)?;
                    self.b.type_decl(OP_TYPE_POINTER, &[SC_WORKGROUP, e])
                }
                n => return bail(format!("address space {n} is not supported")),
            },
            other => return bail(format!("unsupported type {other:?}")),
        };
        Ok(id)
    }

    fn const_u32(&mut self, v: u32) -> u32 {
        let t = self.b.type_decl(OP_TYPE_INT, &[32, 0]);
        self.b.constant(OP_CONSTANT, t, &[v])
    }

    // -------------------------------------------------------- buffers

    /// The type as it is stored in a buffer: structs get member offsets and
    /// arrays get strides. Scalars and vectors need nothing extra. These are
    /// separate type ids, so the plain types used in registers stay undecorated.
    fn lower_laid(&mut self, ty: TypeId) -> Res<u32> {
        if let Some(&i) = self.laid.get(&ty) {
            return Ok(i);
        }
        if !matches!(self.m.ty(ty), Type::Array { .. } | Type::Struct { .. } | Type::Ptr { .. }) {
            // scalars and vectors have no layout decorations
            return self.lower_type(ty);
        }
        if self.lowering.contains(&ty) {
            return bail("a type contains itself");
        }
        self.lowering.push(ty);
        let r = self.lower_laid_inner(ty);
        self.lowering.pop();
        let id = r?;
        self.laid.insert(ty, id);
        Ok(id)
    }

    fn lower_laid_inner(&mut self, ty: TypeId) -> Res<u32> {
        let m = self.m;
        match m.ty(ty).clone() {
            Type::Array { n, elem } => {
                let e = self.lower_laid(elem)?;
                let stride = crate::layout::size_of(m, elem).ok_or_else(|| TranslateError("cannot lay out array element".into()))?;
                let len = self.const_u32(n as u32);
                let id = self.b.type_decl_unique(OP_TYPE_ARRAY, &[e, len]);
                self.b.decorate(id, DEC_ARRAY_STRIDE, &[stride as u32]);
                Ok(id)
            }
            Type::Struct { elems, packed, .. } => {
                let offsets = crate::layout::struct_offsets(m, &elems, packed)
                    .ok_or_else(|| TranslateError("cannot lay out struct".into()))?;
                let mut members = Vec::new();
                for e in &elems {
                    members.push(self.lower_laid(*e)?);
                }
                let id = self.b.type_decl_unique(OP_TYPE_STRUCT, &members);
                for (k, off) in offsets.iter().enumerate() {
                    self.b.member_decorate(id, k as u32, DEC_OFFSET, &[*off as u32]);
                }
                Ok(id)
            }
            Type::Ptr { .. } => bail("pointers inside buffers are not supported"),
            _ => self.lower_type(ty),
        }
    }

    /// `struct Block { T data[]; }` for a buffer whose elements are `elem`.
    fn buffer_block(&mut self, elem: TypeId) -> Res<u32> {
        if let Some(&b) = self.blocks.get(&elem) {
            return Ok(b);
        }
        let stride = crate::layout::size_of(self.m, elem)
            .filter(|s| *s > 0)
            .ok_or_else(|| TranslateError("cannot lay out the buffer's element type".into()))?;
        let e = self.lower_laid(elem)?;
        let rt = self.b.type_decl_unique(OP_TYPE_RUNTIME_ARRAY, &[e]);
        self.b.decorate(rt, DEC_ARRAY_STRIDE, &[stride as u32]);
        let block = self.b.type_decl_unique(OP_TYPE_STRUCT, &[rt]);
        self.b.decorate(block, DEC_BLOCK, &[]);
        self.b.member_decorate(block, 0, DEC_OFFSET, &[0]);
        self.b.extension("SPV_KHR_storage_buffer_storage_class");
        self.blocks.insert(elem, block);
        Ok(block)
    }

    /// Set up a `device` or `constant` buffer argument. Returns its slot.
    fn buffer_input(&mut self, item: &IoItem, llty: TypeId, arg: ValueId) -> Res<u32> {
        let m = self.m;
        let (elem, aspace) = match m.ty(llty) {
            Type::Ptr { elem, addrspace } => (*elem, *addrspace),
            _ => return bail("a buffer argument is not a pointer"),
        };
        if aspace != 1 && aspace != 2 {
            return bail(format!("buffers in address space {aspace} are not supported yet"));
        }
        let slot = item
            .int_after("air.location_index")
            .ok_or_else(|| TranslateError("buffer without a slot number".into()))? as u32;
        let (size, align) = crate::layout::layout_of(m, elem)
            .ok_or_else(|| TranslateError("cannot work out the buffer's memory layout".into()))?;
        // The layout must agree with what Apple's compiler says, or data would be misread.
        if let Some(s) = item.int_after("air.arg_type_size") {
            if s as u64 != size {
                return bail(format!(
                    "buffer {slot}: our layout is {size} bytes per element but Metal says {s}"
                ));
            }
        }
        if let Some(a) = item.int_after("air.arg_type_align_size") {
            if a as u64 != align {
                return bail(format!("buffer {slot}: our alignment is {align} but Metal says {a}"));
            }
        }
        let block = self.buffer_block(elem)?;
        let ptr = self.b.type_decl(OP_TYPE_POINTER, &[SC_STORAGE_BUFFER, block]);
        let var = self.b.global_variable(ptr, SC_STORAGE_BUFFER);
        self.b.decorate(var, DEC_DESCRIPTOR_SET, &[0]);
        self.b.decorate(var, DEC_BINDING, &[slot]);
        let read_only = item.has("air.read");
        if read_only {
            self.b.decorate(var, DEC_NON_WRITABLE, &[]);
        } else if item.has("air.write") {
            self.b.decorate(var, DEC_NON_READABLE, &[]);
        }
        let name = item.after("air.arg_name").unwrap_or("buffer").to_string();
        self.b.name(var, &name);
        self.bindings.push(Binding { set: 0, binding: slot, kind: "storage buffer", name, read_only });
        self.vals.insert(arg, L::BufferBase { var, elem });
        Ok(slot)
    }

    // -------------------------------------------------------- textures

    /// `texture2d<float, sample|read|write>` and friends: set 1, binding = texture index.
    fn texture_input(&mut self, item: &IoItem, arg: ValueId) -> Res<()> {
        let slot = item.int_after("air.location_index").ok_or_else(|| TranslateError("texture without a slot number".into()))? as u32;
        let type_name = item.after("air.arg_type_name").unwrap_or("").to_string();
        let (base, rest) = type_name.split_once('<').ok_or_else(|| TranslateError(format!("cannot read the texture type '{type_name}'")))?;
        let mut parts = rest.trim_end_matches('>').split(',').map(str::trim);
        let element = parts.next().unwrap_or("");
        if !matches!(element, "float" | "int" | "uint") {
            return bail(format!("texture type '{type_name}' is not supported yet (only float, int and uint textures)"));
        }
        let access = match parts.next().unwrap_or("sample") {
            "sample" => TexAccess::Sample,
            "read" => TexAccess::Read,
            "write" => TexAccess::Write,
            other => return bail(format!("texture access '{other}' is not supported yet")),
        };
        let kind = match base {
            "texture2d" => TexKind::Tex2D,
            "texture2d_array" => TexKind::Tex2DArray,
            "texturecube" => TexKind::Cube,
            "depth2d" => TexKind::Depth2D,
            other => return bail(format!("texture type '{other}' is not supported yet")),
        };
        if kind != TexKind::Tex2D && access == TexAccess::Write {
            return bail("only 2D textures can be written");
        }
        // the sampled type: an image's integer signedness is part of its type
        let sampled_type = match element {
            "int" => self.b.type_decl(OP_TYPE_INT, &[32, 1]),
            "uint" => self.b.type_decl(OP_TYPE_INT, &[32, 0]),
            _ => self.b.type_decl(OP_TYPE_FLOAT, &[32]),
        };
        if element != "float" && access == TexAccess::Sample {
            return bail(format!("sampling the texture type '{type_name}' is not supported yet"));
        }
        let dim = if kind == TexKind::Cube { 3 } else { 1 };
        let depth = u32::from(kind == TexKind::Depth2D);
        let arrayed = u32::from(kind == TexKind::Tex2DArray);
        let sampled = if access == TexAccess::Write { 2 } else { 1 };
        let img = self.b.type_decl(OP_TYPE_IMAGE, &[sampled_type, dim, depth, arrayed, 0, sampled, 0]);
        let ptr = self.b.type_decl(OP_TYPE_POINTER, &[SC_UNIFORM_CONSTANT, img]);
        let var = self.b.global_variable(ptr, SC_UNIFORM_CONSTANT);
        self.b.decorate(var, DEC_DESCRIPTOR_SET, &[1]);
        self.b.decorate(var, DEC_BINDING, &[slot]);
        let name = item.after("air.arg_name").unwrap_or("texture").to_string();
        self.b.name(var, &name);
        if access == TexAccess::Write {
            self.b.capability(CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
            self.b.decorate(var, DEC_NON_READABLE, &[]);
        }
        let kind_name = if access == TexAccess::Write { "storage image" } else { "sampled image" };
        self.bindings.push(Binding { set: 1, binding: slot, kind: kind_name, name, read_only: access != TexAccess::Write });
        self.vals.insert(arg, L::Tex { var, img, kind, access });
        Ok(())
    }

    /// A sampler argument: set 2, binding = sampler index.
    fn sampler_input(&mut self, item: &IoItem, arg: ValueId) -> Res<()> {
        let slot = item.int_after("air.location_index").ok_or_else(|| TranslateError("sampler without a slot number".into()))? as u32;
        let name = item.after("air.arg_name").unwrap_or("sampler").to_string();
        let var = self.sampler_variable(slot, &name);
        self.vals.insert(arg, L::Samp { var });
        Ok(())
    }

    fn sampler_variable(&mut self, binding: u32, name: &str) -> u32 {
        let st = self.b.type_decl(OP_TYPE_SAMPLER, &[]);
        let ptr = self.b.type_decl(OP_TYPE_POINTER, &[SC_UNIFORM_CONSTANT, st]);
        let var = self.b.global_variable(ptr, SC_UNIFORM_CONSTANT);
        self.b.decorate(var, DEC_DESCRIPTOR_SET, &[2]);
        self.b.decorate(var, DEC_BINDING, &[binding]);
        self.b.name(var, name);
        self.bindings.push(Binding { set: 2, binding, kind: "sampler", name: name.to_string(), read_only: true });
        var
    }

    /// The variable for a sampler passed to a texture call: an argument, or a
    /// `constexpr sampler` of the shader. Vulkan cannot hold sampler settings
    /// in the shader, so a constexpr sampler becomes a binding too (set 2,
    /// binding 16 + n) and the note says which settings to create it with.
    fn sampler_for(&mut self, id: ValueId) -> Res<u32> {
        // Apple's compiler passes the sampler's global through a constant cast
        let mut id = id;
        while let Some(ValueKind::Const(Const::Cast(inner))) = self.m.value(self.f, id).map(|v| &v.kind) {
            id = *inner;
        }
        if let Some(L::Samp { var }) = self.vals.get(&id) {
            return Ok(*var);
        }
        if let Some(&v) = self.samplers.get(&id) {
            return Ok(v);
        }
        let is_state = matches!(self.m.value(self.f, id).map(|v| &v.kind), Some(ValueKind::GlobalVar(n)) if n.starts_with("__air_sampler_state"));
        if !is_state {
            return bail("a sampler must be an argument or a constexpr sampler of the shader");
        }
        let bits = self
            .m
            .global_inits
            .get(&id)
            .and_then(|&init| match self.m.value(self.f, init).map(|v| &v.kind) {
                Some(ValueKind::Const(Const::Aggregate(items))) => items.first().and_then(|&i| self.m.int_const(self.f, i)),
                Some(ValueKind::Const(Const::Int(i))) => Some(*i),
                Some(ValueKind::Const(Const::Data(d))) => d.first().map(|&x| x as i64),
                _ => None,
            })
            .ok_or_else(|| TranslateError("cannot read the settings of a constexpr sampler".into()))? as u64;
        let n = self.samplers.len() as u32;
        let described = crate::cpu::describe_sampler(bits).map_err(|e| TranslateError(e.to_string()))?;
        self.warn(&format!("constexpr sampler: create a sampler for set 2, binding {} with: {described}", 16 + n));
        let var = self.sampler_variable(16 + n, &format!("constexpr_sampler{n}"));
        self.samplers.insert(id, var);
        Ok(var)
    }

    fn flag(&self, id: ValueId) -> Res<bool> {
        match self.m.int_const(self.f, id) {
            Some(v) => Ok(v != 0),
            None => bail("a flag of a texture call is not a constant"),
        }
    }

    fn is_zero(&self, id: ValueId) -> bool {
        match self.m.value(self.f, id).map(|v| &v.kind) {
            Some(ValueKind::Const(Const::Null)) => true,
            Some(ValueKind::Const(Const::Float(bits))) => (*bits as u32) << 1 == 0,
            Some(ValueKind::Const(Const::Int(i))) => *i == 0,
            Some(ValueKind::Const(Const::Aggregate(items))) => items.iter().all(|&i| self.is_zero(i)),
            Some(ValueKind::Const(Const::Data(d))) => d.iter().all(|&x| x == 0),
            _ => false,
        }
    }

    /// `air.sample_*`, `air.read_texture_2d`, `air.write_texture_2d`, `air.get_width/height_texture_2d`.
    /// The argument positions are the ones the CPU backend uses (checked on real Apple output).
    fn texture_call(&mut self, name: &str, args: &[ValueId], inst: &Inst) -> Res<()> {
        if name == "air.get_read_sampler" {
            if let Some(r) = inst.result {
                self.vals.insert(r, L::ReadSampler);
            }
            return Ok(());
        }
        let unsupported = || TranslateError(format!("texture function '{name}' is not implemented yet"));
        let tex_arg = *args.first().ok_or_else(unsupported)?;
        let Some(L::Tex { var, img, kind, access }) = self.vals.get(&tex_arg).copied() else {
            return bail("a texture function needs a texture argument of the shader");
        };
        let arg = |i: usize| args.get(i).copied().ok_or_else(unsupported);
        let f32t = self.b.type_decl(OP_TYPE_FLOAT, &[32]);
        let u32t = self.b.type_decl(OP_TYPE_INT, &[32, 0]);
        let v4 = self.b.type_decl(OP_TYPE_VECTOR, &[f32t, 4]);
        let result = inst.result;

        // ---- size and read/write: no sampler
        match name {
            "air.get_width_texture_2d" | "air.get_height_texture_2d" => {
                if args.len() != 2 || kind != TexKind::Tex2D {
                    return Err(unsupported());
                }
                self.b.capability(CAP_IMAGE_QUERY);
                let v2u = self.b.type_decl(OP_TYPE_VECTOR, &[u32t, 2]);
                let image = self.emit(OP_LOAD, img, &[var]);
                let size = if access == TexAccess::Write {
                    self.emit(OP_IMAGE_QUERY_SIZE, v2u, &[image])
                } else {
                    let lod = self.val(arg(1)?)?;
                    self.emit(OP_IMAGE_QUERY_SIZE_LOD, v2u, &[image, lod])
                };
                let r = self.emit(OP_COMPOSITE_EXTRACT, u32t, &[size, u32::from(name.starts_with("air.get_height"))]);
                if let Some(res) = result {
                    self.vals.insert(res, L::Id(r));
                }
                return Ok(());
            }
            "air.read_texture_2d.v4f32" => {
                if args.len() != 6 || kind != TexKind::Tex2D || access == TexAccess::Write {
                    return Err(unsupported());
                }
                let mut coord = self.val(arg(2)?)?;
                if !self.is_zero(arg(3)?) {
                    let off = self.val(arg(3)?)?;
                    let v2u = self.b.type_decl(OP_TYPE_VECTOR, &[u32t, 2]);
                    coord = self.emit(OP_I_ADD, v2u, &[coord, off]);
                }
                let lod = self.val(arg(4)?)?;
                let image = self.emit(OP_LOAD, img, &[var]);
                let color = self.emit(OP_IMAGE_FETCH, v4, &[image, coord, 0x2, lod]);
                if let Some(res) = result {
                    self.vals.insert(res, L::Sampled { color });
                }
                return Ok(());
            }
            "air.read_texture_2d.u.v4i32" | "air.read_texture_2d.s.v4i32" => {
                if args.len() != 6 || kind != TexKind::Tex2D || access == TexAccess::Write {
                    return Err(unsupported());
                }
                let mut coord = self.val(arg(2)?)?;
                if !self.is_zero(arg(3)?) {
                    let off = self.val(arg(3)?)?;
                    let v2u = self.b.type_decl(OP_TYPE_VECTOR, &[u32t, 2]);
                    coord = self.emit(OP_I_ADD, v2u, &[coord, off]);
                }
                let lod = self.val(arg(4)?)?;
                let image = self.emit(OP_LOAD, img, &[var]);
                let v4u = self.b.type_decl(OP_TYPE_VECTOR, &[u32t, 4]);
                let color = if name.ends_with(".s.v4i32") {
                    // fetched as signed, kept unsigned like every other integer here
                    let i32t = self.b.type_decl(OP_TYPE_INT, &[32, 1]);
                    let v4i = self.b.type_decl(OP_TYPE_VECTOR, &[i32t, 4]);
                    let signed = self.emit(OP_IMAGE_FETCH, v4i, &[image, coord, 0x2, lod]);
                    self.emit(OP_BITCAST, v4u, &[signed])
                } else {
                    self.emit(OP_IMAGE_FETCH, v4u, &[image, coord, 0x2, lod])
                };
                if let Some(res) = result {
                    self.vals.insert(res, L::Sampled { color });
                }
                return Ok(());
            }
            "air.write_texture_2d.u.v4i32" | "air.write_texture_2d.s.v4i32" => {
                if args.len() != 5 || kind != TexKind::Tex2D || access != TexAccess::Write {
                    return Err(unsupported());
                }
                if !self.is_zero(arg(3)?) {
                    return bail("only mip level 0 can be written");
                }
                let coord = self.val(arg(1)?)?;
                let mut texel = self.val(arg(2)?)?;
                if name.ends_with(".s.v4i32") {
                    let i32t = self.b.type_decl(OP_TYPE_INT, &[32, 1]);
                    let v4i = self.b.type_decl(OP_TYPE_VECTOR, &[i32t, 4]);
                    texel = self.emit(OP_BITCAST, v4i, &[texel]);
                }
                let image = self.emit(OP_LOAD, img, &[var]);
                self.code.push(enc(OP_IMAGE_WRITE, &[image, coord, texel]));
                return Ok(());
            }
            "air.gather_texture_2d.v4f32" | "air.gather_depth_2d.v4f32" | "air.gather_compare_depth_2d.f32" => {
                // where the coordinate and the "has offset" flag are
                let (want, coord_at, flag_at) = match name {
                    "air.gather_texture_2d.v4f32" => (TexKind::Tex2D, 2, 3),
                    "air.gather_depth_2d.v4f32" => (TexKind::Depth2D, 3, 4),
                    _ => (TexKind::Depth2D, 3, 5),
                };
                if args.len() < flag_at + 3 || kind != want || access != TexAccess::Sample {
                    return Err(unsupported());
                }
                let samp = self.sampler_for(arg(1)?)?;
                let coord = self.val(arg(coord_at)?)?;
                // the component to gather, or the reference value of a comparison
                let compare = name.starts_with("air.gather_compare_");
                let third = if compare {
                    self.val(arg(coord_at + 1)?)?
                } else if want == TexKind::Depth2D {
                    self.const_u32(0)
                } else {
                    let c = arg(flag_at + 2)?;
                    let Some(c) = self.m.int_const(self.f, c) else { return bail("the gather component must be a constant") };
                    self.const_u32(c as u32)
                };
                let mut operands = Vec::new();
                if self.flag(arg(flag_at)?)? && !self.is_zero(arg(flag_at + 1)?) {
                    let off = arg(flag_at + 1)?;
                    if self.m.value(self.f, off).map(|v| matches!(v.kind, ValueKind::Const(_))) != Some(true) {
                        return bail("a texture offset must be a constant");
                    }
                    operands.push(0x8);
                    operands.push(self.lower_const(off)?);
                }
                let image = self.emit(OP_LOAD, img, &[var]);
                let st = self.b.type_decl(OP_TYPE_SAMPLER, &[]);
                let sampler = self.emit(OP_LOAD, st, &[samp]);
                let sit = self.b.type_decl(OP_TYPE_SAMPLED_IMAGE, &[img]);
                let sampled = self.emit(OP_SAMPLED_IMAGE, sit, &[image, sampler]);
                let mut words = vec![sampled, coord, third];
                words.extend(operands);
                let color = self.emit(if compare { OP_IMAGE_DREF_GATHER } else { OP_IMAGE_GATHER }, v4, &words);
                if let Some(res) = result {
                    self.vals.insert(res, L::Sampled { color });
                }
                return Ok(());
            }
            "air.write_texture_2d.v4f32" => {
                if args.len() != 5 || kind != TexKind::Tex2D || access != TexAccess::Write {
                    return Err(unsupported());
                }
                if !self.is_zero(arg(3)?) {
                    return bail("only mip level 0 can be written");
                }
                let coord = self.val(arg(1)?)?;
                let texel = self.val(arg(2)?)?;
                let image = self.emit(OP_LOAD, img, &[var]);
                self.code.push(enc(OP_IMAGE_WRITE, &[image, coord, texel]));
                return Ok(());
            }
            _ => {}
        }

        // ---- sampling
        struct S {
            argc: usize,
            want: TexKind,
            coord: usize,
            layer: Option<usize>,
            dref: Option<usize>,
            grad: Option<(usize, usize)>,
            min: usize,
            off: Option<usize>,
            explicit: Option<usize>,
        }
        let s = match name {
            "air.sample_texture_2d.v4f32" => S { argc: 9, want: TexKind::Tex2D, coord: 2, layer: None, dref: None, grad: None, min: 7, off: Some(3), explicit: Some(5) },
            "air.sample_texture_2d_array.v4f32" => S { argc: 10, want: TexKind::Tex2DArray, coord: 2, layer: Some(3), dref: None, grad: None, min: 8, off: Some(4), explicit: Some(6) },
            "air.sample_texture_2d_grad.v4f32" => S { argc: 9, want: TexKind::Tex2D, coord: 2, layer: None, dref: None, grad: Some((3, 4)), min: 5, off: Some(6), explicit: None },
            "air.sample_texture_cube.v4f32" => S { argc: 7, want: TexKind::Cube, coord: 2, layer: None, dref: None, grad: None, min: 5, off: None, explicit: Some(3) },
            "air.sample_compare_depth_2d.f32" => S { argc: 11, want: TexKind::Depth2D, coord: 3, layer: None, dref: Some(4), grad: None, min: 9, off: Some(5), explicit: Some(7) },
            _ => return Err(unsupported()),
        };
        if args.len() != s.argc || kind != s.want || access == TexAccess::Write {
            return Err(unsupported());
        }
        let samp = self.sampler_for(arg(1)?)?;
        // the smallest level (a clamp) is not translated unless it does nothing
        if !self.is_zero(arg(s.min)?) {
            return bail("a minimum LOD clamp in a sample call is not supported yet");
        }
        let mut coord = self.val(arg(s.coord)?)?;
        if let Some(l) = s.layer {
            let x = self.emit(OP_COMPOSITE_EXTRACT, f32t, &[coord, 0]);
            let y = self.emit(OP_COMPOSITE_EXTRACT, f32t, &[coord, 1]);
            let layer = self.val(arg(l)?)?;
            let lf = self.emit(OP_CONVERT_U_TO_F, f32t, &[layer]);
            let v3 = self.b.type_decl(OP_TYPE_VECTOR, &[f32t, 3]);
            coord = self.emit(OP_COMPOSITE_CONSTRUCT, v3, &[x, y, lf]);
        }
        // image operands, in the order of their bits
        let (mut mask, mut ops) = (0u32, Vec::new());
        let mut explicit = false;
        if let Some((dx, dy)) = s.grad {
            mask |= 0x4;
            ops.push(self.val(arg(dx)?)?);
            ops.push(self.val(arg(dy)?)?);
            explicit = true;
        } else if let Some(e) = s.explicit {
            explicit = self.flag(arg(e)?)?;
            let level = arg(e + 1)?;
            if explicit {
                mask |= 0x2;
                ops.push(self.val(level)?);
            } else if !self.is_zero(level) {
                mask |= 0x1; // bias
                ops.push(self.val(level)?);
            }
        }
        if let Some(o) = s.off {
            // Apple passes the flag set with a zero offset when the call has no offset
            if self.flag(arg(o)?)? && !self.is_zero(arg(o + 1)?) {
                let off = arg(o + 1)?;
                if self.m.value(self.f, off).map(|v| matches!(v.kind, ValueKind::Const(_))) != Some(true) {
                    return bail("a texture offset must be a constant");
                }
                mask |= 0x8;
                ops.push(self.lower_const(off)?);
            }
        }
        // bias goes before lod/grad, then const offset: the loops above already push in that order
        // except bias, which is exclusive with lod and grad
        let image = self.emit(OP_LOAD, img, &[var]);
        let st = self.b.type_decl(OP_TYPE_SAMPLER, &[]);
        let sampler = self.emit(OP_LOAD, st, &[samp]);
        let sit = self.b.type_decl(OP_TYPE_SAMPLED_IMAGE, &[img]);
        let sampled = self.emit(OP_SAMPLED_IMAGE, sit, &[image, sampler]);
        let (opcode, rty, mut w) = match s.dref {
            Some(d) => {
                let reference = self.val(arg(d)?)?;
                (if explicit { OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD } else { OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD }, f32t, vec![sampled, coord, reference])
            }
            None => (if explicit { OP_IMAGE_SAMPLE_EXPLICIT_LOD } else { OP_IMAGE_SAMPLE_IMPLICIT_LOD }, v4, vec![sampled, coord]),
        };
        if mask != 0 {
            w.push(mask);
            w.extend(ops);
        }
        let color = self.emit(opcode, rty, &w);
        if let Some(res) = result {
            self.vals.insert(res, L::Sampled { color });
        }
        Ok(())
    }

    /// `threadgroup T *p [[threadgroup(n)]]`: Metal sets its size when the work is
    /// dispatched. Vulkan needs it when the pipeline is made, so the length (in
    /// elements) is a specialization constant: id 16 + n, default 1024.
    fn threadgroup_input(&mut self, item: &IoItem, llty: TypeId, arg: ValueId) -> Res<()> {
        let Type::Ptr { elem, .. } = self.m.ty(llty).clone() else { return bail("a threadgroup argument is not a pointer") };
        let n = item.int_after("air.location_index").unwrap_or(0) as u32;
        let e = self.lower_type(elem)?;
        let u = self.b.type_decl(OP_TYPE_INT, &[32, 0]);
        let len = self.b.constant_unique(OP_SPEC_CONSTANT, u, &[1024]);
        self.b.decorate(len, DEC_SPEC_ID, &[16 + n]);
        let arr = self.b.type_decl(OP_TYPE_ARRAY, &[e, len]);
        let ptr = self.b.type_decl(OP_TYPE_POINTER, &[SC_WORKGROUP, arr]);
        let var = self.b.global_variable(ptr, SC_WORKGROUP);
        if let Some(name) = item.after("air.arg_name") {
            self.b.name(var, name);
        }
        self.warn(&format!("threadgroup memory {n}: set specialization constant {} to its length in elements (default 1024)", 16 + n));
        self.vals.insert(arg, L::TgBase { var, elem });
        Ok(())
    }

    fn buffer_ptr_type(&mut self, elem: TypeId) -> Res<u32> {
        let e = self.lower_laid(elem)?;
        Ok(self.b.type_decl(OP_TYPE_POINTER, &[SC_STORAGE_BUFFER, e]))
    }

    // --------------------------------------------------------- compute

    /// The threadgroup size as three specialization constants (ids 0, 1, 2).
    fn workgroup_size(&mut self) -> u32 {
        if let Some(w) = self.wg_size {
            return w;
        }
        let u = self.b.type_decl(OP_TYPE_INT, &[32, 0]);
        let v3 = self.b.type_decl(OP_TYPE_VECTOR, &[u, 3]);
        let mut parts = Vec::new();
        for i in 0..3 {
            let c = self.b.constant_unique(OP_SPEC_CONSTANT, u, &[1]);
            self.b.decorate(c, DEC_SPEC_ID, &[i]);
            parts.push(c);
        }
        let c = self.b.constant_unique(OP_SPEC_CONSTANT_COMPOSITE, v3, &parts);
        self.b.decorate(c, DEC_BUILTIN, &[BI_WORKGROUP_SIZE]);
        self.wg_size = Some(c);
        c
    }

    fn compute_input(&mut self, kind: &str, llty: TypeId, arg: ValueId) -> Res<InputLoad> {
        let m = self.m;
        let u = self.b.type_decl(OP_TYPE_INT, &[32, 0]);
        let v3 = self.b.type_decl(OP_TYPE_VECTOR, &[u, 3]);
        let (builtin, scalar_source) = match kind {
            "air.thread_position_in_grid" => (Some(BI_GLOBAL_INVOCATION_ID), false),
            "air.thread_position_in_threadgroup" => (Some(BI_LOCAL_INVOCATION_ID), false),
            "air.threadgroup_position_in_grid" => (Some(BI_WORKGROUP_ID), false),
            "air.threadgroups_per_grid" => (Some(BI_NUM_WORKGROUPS), false),
            "air.thread_index_in_threadgroup" => (Some(BI_LOCAL_INVOCATION_INDEX), true),
            "air.threads_per_threadgroup" => (None, false),
            "air.thread_index_in_simdgroup" => (Some(BI_SUBGROUP_LOCAL_INVOCATION_ID), true),
            "air.threads_per_simdgroup" => (Some(BI_SUBGROUP_SIZE), true),
            "air.simdgroup_index_in_threadgroup" => (Some(BI_SUBGROUP_ID), true),
            "air.simdgroups_per_threadgroup" => (Some(BI_NUM_SUBGROUPS), true),
            k => return bail(format!("unsupported compute input '{k}' (not implemented yet)")),
        };
        if kind.contains("simd") {
            self.use_subgroups(&[]);
        }
        // how to get the argument's type out of the 3-component source
        let (adapt, arg_spv) = if scalar_source {
            if !matches!(m.ty(llty), Type::Int(32)) {
                return bail(format!("{kind} must be a 32-bit integer"));
            }
            (Adapt::None, u)
        } else {
            match m.ty(llty) {
                Type::Int(32) => (Adapt::Extract0, u),
                Type::Vector { n: 2, elem } if matches!(m.ty(*elem), Type::Int(32)) => {
                    (Adapt::Shuffle2, self.lower_type(llty)?)
                }
                Type::Vector { n: 3, elem } if matches!(m.ty(*elem), Type::Int(32)) => (Adapt::None, v3),
                _ => return bail(format!("{kind} must be uint, uint2 or uint3")),
            }
        };
        match builtin {
            Some(b) => {
                let (var_ty, source_ty) = if scalar_source { (u, u) } else { (v3, v3) };
                let _ = source_ty;
                let ptr = self.b.type_decl(OP_TYPE_POINTER, &[SC_INPUT, var_ty]);
                let var = self.b.global_variable(ptr, SC_INPUT);
                self.b.decorate(var, DEC_BUILTIN, &[b]);
                Ok(InputLoad { arg, var: Some(var), var_ty, value: 0, adapt, arg_ty: arg_spv })
            }
            None => {
                let c = self.workgroup_size();
                Ok(InputLoad { arg, var: None, var_ty: v3, value: c, adapt, arg_ty: arg_spv })
            }
        }
    }

    fn scalar_const(&mut self, ty: TypeId, raw: u64) -> Res<u32> {
        let spv = self.lower_type(ty)?;
        let lo = raw as u32;
        let hi = (raw >> 32) as u32;
        Ok(match self.m.ty(ty) {
            Type::Int(1) => self.b.constant(if raw & 1 != 0 { OP_CONSTANT_TRUE } else { OP_CONSTANT_FALSE }, spv, &[]),
            Type::Int(w) if *w <= 32 => {
                let mask = if *w == 32 { u32::MAX } else { (1u32 << *w) - 1 };
                self.b.constant(OP_CONSTANT, spv, &[lo & mask])
            }
            Type::Int(64) | Type::Double => self.b.constant(OP_CONSTANT, spv, &[lo, hi]),
            Type::Half => self.b.constant(OP_CONSTANT, spv, &[lo & 0xffff]),
            Type::Float => self.b.constant(OP_CONSTANT, spv, &[lo]),
            other => return bail(format!("not a scalar constant type: {other:?}")),
        })
    }

    fn lower_const(&mut self, vid: ValueId) -> Res<u32> {
        // a damaged shader can have a constant that contains itself
        if self.const_depth > 64 {
            return bail("constants are nested too deeply (or contain themselves)");
        }
        self.const_depth += 1;
        let r = self.lower_const_inner(vid);
        self.const_depth -= 1;
        r
    }

    fn lower_const_inner(&mut self, vid: ValueId) -> Res<u32> {
        if let Some(&c) = self.consts.get(&vid) {
            return Ok(c);
        }
        let (m, f) = (self.m, self.f);
        let v = m.value(f, vid).ok_or_else(|| TranslateError(format!("unknown value {vid}")))?;
        let ty = v.ty;
        if matches!(v.kind, ValueKind::GlobalVar(_)) {
            return bail("global variables (such as threadgroup memory) are not supported yet");
        }
        let ValueKind::Const(c) = &v.kind else {
            return bail(format!("value {vid} is used before it is defined or is not a constant"));
        };
        let spv = self.lower_type(ty)?;
        let id = match c {
            Const::Null => match m.ty(ty) {
                Type::Int(1) => self.b.constant(OP_CONSTANT_FALSE, spv, &[]),
                _ => self.b.constant(OP_CONSTANT_NULL, spv, &[]),
            },
            Const::Undef | Const::Poison => self.b.constant(OP_UNDEF, spv, &[]),
            Const::Int(i) => self.scalar_const(ty, *i as u64)?,
            Const::Float(bits) => self.scalar_const(ty, *bits)?,
            Const::Aggregate(items) => {
                let mut ids = Vec::new();
                for &it in items {
                    ids.push(self.lower_const(it)?);
                }
                self.b.constant(OP_CONSTANT_COMPOSITE, spv, &ids)
            }
            Const::Data(raw) => {
                let elem = match m.ty(ty) {
                    Type::Vector { elem, .. } | Type::Array { elem, .. } => *elem,
                    _ => return bail("constant data of a non-vector, non-array type"),
                };
                let mut ids = Vec::new();
                for &r in raw {
                    ids.push(self.scalar_const(elem, r)?);
                }
                self.b.constant(OP_CONSTANT_COMPOSITE, spv, &ids)
            }
            Const::Gep { .. } => return bail("constant address expressions (for example of threadgroup variables) are not supported yet"),
            Const::Cast(_) => return bail("constant casts are not supported yet"),
            Const::Other(code) => return bail(format!("unsupported constant expression (record {code})")),
        };
        self.consts.insert(vid, id);
        Ok(id)
    }

    fn val(&mut self, vid: ValueId) -> Res<u32> {
        match self.vals.get(&vid) {
            Some(L::Id(i)) => return Ok(*i),
            Some(L::Widened { src, signed, ty }) => {
                let (src, signed, ty) = (*src, *signed, *ty);
                self.b.capability(CAP_INT64);
                let t = self.lower_type(ty)?;
                let r = self.emit(if signed { OP_S_CONVERT } else { OP_U_CONVERT }, t, &[src]);
                self.vals.insert(vid, L::Id(r));
                self.warn("a 64-bit integer is used for more than indexing; this needs the Vulkan shaderInt64 feature");
                return Ok(r);
            }
            Some(L::Tex { .. }) | Some(L::Samp { .. }) | Some(L::Sampled { .. }) | Some(L::ReadSampler) => {
                return bail("a texture, sampler or sample result is used by something other than a texture function");
            }
            Some(L::PtrCast) => return bail("a pointer cast is used by something other than lifetime markers"),
            Some(L::BufferBase { var, elem }) => {
                // used as a plain pointer: element 0 of the buffer
                let (var, elem) = (*var, *elem);
                let pty = self.buffer_ptr_type(elem)?;
                let z = self.const_u32(0);
                return Ok(self.emit(OP_ACCESS_CHAIN, pty, &[var, z, z]));
            }
            Some(L::TgBase { var, elem }) => {
                let (var, elem) = (*var, *elem);
                let e = self.lower_type(elem)?;
                let pty = self.b.type_decl(OP_TYPE_POINTER, &[SC_WORKGROUP, e]);
                let z = self.const_u32(0);
                return Ok(self.emit(OP_ACCESS_CHAIN, pty, &[var, z]));
            }
            None => {}
        }
        // a `threadgroup` variable declared in the shader
        if let Some(v) = self.m.value(self.f, vid) {
            if matches!(v.kind, ValueKind::GlobalVar(_)) {
                if !matches!(self.m.ty(v.ty), Type::Ptr { addrspace: 3, .. }) {
                    return bail("global variables other than threadgroup memory are not supported yet");
                }
                let name = match &v.kind {
                    ValueKind::GlobalVar(n) => n.clone(),
                    _ => String::new(),
                };
                let pty = self.lower_type(v.ty)?;
                let var = self.b.global_variable(pty, SC_WORKGROUP);
                if !name.is_empty() {
                    self.b.name(var, &name);
                }
                self.vals.insert(vid, L::Id(var));
                return Ok(var);
            }
        }
        // `getelementptr (@threadgroup_var, 0, ...)`: made where it is used, never reused, because
        // an instruction made in one block is not valid in another
        if let Some(v) = self.m.value(self.f, vid) {
            if let ValueKind::Const(Const::Gep { ops, .. }) = &v.kind {
                if !matches!(self.m.ty(v.ty), Type::Ptr { addrspace: 3, .. }) {
                    return bail("constant address expressions are only supported for threadgroup variables");
                }
                let (ty, ops) = (v.ty, ops.clone());
                if ops.len() < 2 || self.m.int_const(self.f, ops[1].1) != Some(0) {
                    return bail("pointer arithmetic (a non-zero first GEP index) is not supported");
                }
                let base = self.val(ops[0].1)?;
                if ops.len() == 2 {
                    return Ok(base);
                }
                let mut w = vec![base];
                for (_, ix) in &ops[2..] {
                    w.push(self.index(*ix)?);
                }
                let pty = self.lower_type(ty)?;
                return Ok(self.emit(OP_ACCESS_CHAIN, pty, &w));
            }
        }
        self.lower_const(vid)
    }

    /// Value to use as an index in an access chain (32-bit).
    fn index(&mut self, vid: ValueId) -> Res<u32> {
        if let Some(L::Widened { src, .. }) = self.vals.get(&vid) {
            return Ok(*src);
        }
        if let Some(c) = self.m.int_const(self.f, vid) {
            return Ok(self.const_u32(c as u32));
        }
        self.val(vid)
    }

    fn is_bool(&self, ty: TypeId) -> bool {
        match self.m.ty(ty) {
            Type::Int(1) => true,
            Type::Vector { elem, .. } => matches!(self.m.ty(*elem), Type::Int(1)),
            _ => false,
        }
    }

    fn is_float(&self, ty: TypeId) -> bool {
        match self.m.ty(ty) {
            Type::Half | Type::Float | Type::Double => true,
            Type::Vector { elem, .. } => matches!(self.m.ty(*elem), Type::Half | Type::Float | Type::Double),
            _ => false,
        }
    }

    fn glsl_set(&mut self) -> u32 {
        if let Some(g) = self.glsl {
            return g;
        }
        let g = self.b.ext_import("GLSL.std.450");
        self.glsl = Some(g);
        g
    }

    // ---------------------------------------------------- instructions

    /// Returns true when the instruction was the function's `ret`.
    fn inst(&mut self, inst: &Inst, outs: &[OutVar]) -> Res<bool> {
        let m = self.m;
        let res = inst.result;
        let put = |t: &mut Self, id: u32| {
            if let Some(r) = res {
                t.vals.insert(r, L::Id(id));
            }
        };
        match &inst.op {
            Op::Alloca { .. } => {
                let pty = self.lower_type(inst.ty)?;
                let id = self.b.id();
                self.vars.push(enc(OP_VARIABLE, &[pty, id, SC_FUNCTION]));
                put(self, id);
            }
            Op::Load { ptr } => {
                self.check_buffer_access(*ptr, inst.ty)?;
                let p = self.val(*ptr)?;
                let ty = self.lower_type(inst.ty)?;
                let r = self.emit(OP_LOAD, ty, &[p]);
                put(self, r);
            }
            Op::Store { ptr, val } => {
                if let Some(vt) = m.type_of(Some(self.f), *val) {
                    self.check_buffer_access(*ptr, vt)?;
                }
                let p = self.val(*ptr)?;
                let v = self.val(*val)?;
                self.code.push(enc(OP_STORE, &[p, v]));
            }
            Op::Gep { base, indices } => {
                if indices.is_empty() {
                    return bail("empty address calculation");
                }
                // an address inside a buffer argument: the first index picks the element
                if let Some(L::BufferBase { var, .. }) = self.vals.get(base) {
                    let var = *var;
                    let mut w = vec![var, self.const_u32(0)];
                    for ix in indices {
                        w.push(self.index(*ix)?);
                    }
                    let ty = self.lower_type(inst.ty)?;
                    let r = self.emit(OP_ACCESS_CHAIN, ty, &w);
                    put(self, r);
                    return Ok(false);
                }
                if let Some(L::TgBase { var, .. }) = self.vals.get(base) {
                    let var = *var;
                    let mut w = vec![var];
                    for ix in indices {
                        w.push(self.index(*ix)?);
                    }
                    let ty = self.lower_type(inst.ty)?;
                    let r = self.emit(OP_ACCESS_CHAIN, ty, &w);
                    put(self, r);
                    return Ok(false);
                }
                if self.m.int_const(self.f, indices[0]) != Some(0) {
                    return bail("pointer arithmetic (a non-zero first GEP index) is not supported");
                }
                let b = self.val(*base)?;
                if indices.len() == 1 {
                    put(self, b);
                } else {
                    let mut w = vec![b];
                    for ix in &indices[1..] {
                        w.push(self.index(*ix)?);
                    }
                    let ty = self.lower_type(inst.ty)?;
                    let r = self.emit(OP_ACCESS_CHAIN, ty, &w);
                    put(self, r);
                }
            }
            Op::Binop { op, a, b } => {
                let bool_ty = self.is_bool(inst.ty);
                let opc = match (op, bool_ty) {
                    (BinOp::And, true) => OP_LOGICAL_AND,
                    (BinOp::Or, true) => OP_LOGICAL_OR,
                    (BinOp::Xor, true) => OP_LOGICAL_NOT_EQUAL,
                    (BinOp::Add, _) => OP_I_ADD,
                    (BinOp::Sub, _) => OP_I_SUB,
                    (BinOp::Mul, _) => OP_I_MUL,
                    (BinOp::UDiv, _) => OP_U_DIV,
                    (BinOp::SDiv, _) => OP_S_DIV,
                    (BinOp::URem, _) => OP_U_MOD,
                    (BinOp::SRem, _) => OP_S_REM,
                    (BinOp::Shl, _) => OP_SHIFT_LEFT_LOGICAL,
                    (BinOp::LShr, _) => OP_SHIFT_RIGHT_LOGICAL,
                    (BinOp::AShr, _) => OP_SHIFT_RIGHT_ARITHMETIC,
                    (BinOp::And, _) => OP_BITWISE_AND,
                    (BinOp::Or, _) => OP_BITWISE_OR,
                    (BinOp::Xor, _) => OP_BITWISE_XOR,
                    (BinOp::FAdd, _) => OP_F_ADD,
                    (BinOp::FSub, _) => OP_F_SUB,
                    (BinOp::FMul, _) => OP_F_MUL,
                    (BinOp::FDiv, _) => OP_F_DIV,
                    (BinOp::FRem, _) => OP_F_REM,
                };
                let (x, y) = (self.val(*a)?, self.val(*b)?);
                let ty = self.lower_type(inst.ty)?;
                let r = self.emit(opc, ty, &[x, y]);
                put(self, r);
            }
            Op::FNeg(a) => {
                let x = self.val(*a)?;
                let ty = self.lower_type(inst.ty)?;
                let r = self.emit(OP_F_NEGATE, ty, &[x]);
                put(self, r);
            }
            Op::Cast { op, a } => self.cast(inst, *op, *a)?,
            Op::Cmp { pred, a, b, float } => {
                let opc = if *float {
                    match pred {
                        1 => OP_F_ORD_EQUAL, 2 => OP_F_ORD_GREATER_THAN, 3 => OP_F_ORD_GREATER_THAN_EQUAL,
                        4 => OP_F_ORD_LESS_THAN, 5 => OP_F_ORD_LESS_THAN_EQUAL, 6 => OP_F_ORD_NOT_EQUAL,
                        7 => OP_ORDERED, 8 => OP_UNORDERED, 9 => OP_F_UNORD_EQUAL, 10 => OP_F_UNORD_GREATER_THAN,
                        11 => OP_F_UNORD_GREATER_THAN_EQUAL, 12 => OP_F_UNORD_LESS_THAN,
                        13 => OP_F_UNORD_LESS_THAN_EQUAL, 14 => OP_F_UNORD_NOT_EQUAL,
                        p => return bail(format!("unsupported float comparison {p}")),
                    }
                } else {
                    match pred {
                        32 => OP_I_EQUAL, 33 => OP_I_NOT_EQUAL, 34 => OP_U_GREATER_THAN, 35 => OP_U_GREATER_THAN_EQUAL,
                        36 => OP_U_LESS_THAN, 37 => OP_U_LESS_THAN_EQUAL, 38 => OP_S_GREATER_THAN,
                        39 => OP_S_GREATER_THAN_EQUAL, 40 => OP_S_LESS_THAN, 41 => OP_S_LESS_THAN_EQUAL,
                        p => return bail(format!("unsupported integer comparison {p}")),
                    }
                };
                let (x, y) = (self.val(*a)?, self.val(*b)?);
                let ty = self.lower_type(inst.ty)?;
                let r = self.emit(opc, ty, &[x, y]);
                put(self, r);
            }
            Op::Select { cond, a, b } => {
                let mut c = self.val(*cond)?;
                // SPIR-V 1.0 wants one condition per component: spread a single one
                if let Type::Vector { n, .. } = m.ty(inst.ty) {
                    let scalar = !m.type_of(Some(self.f), *cond).map(|t| matches!(m.ty(t), Type::Vector { .. })).unwrap_or(false);
                    if scalar {
                        let bool_ty = self.b.type_decl(OP_TYPE_BOOL, &[]);
                        let bvec = self.b.type_decl(OP_TYPE_VECTOR, &[bool_ty, *n as u32]);
                        c = self.emit(OP_COMPOSITE_CONSTRUCT, bvec, &vec![c; *n as usize]);
                    }
                }
                let (x, y) = (self.val(*a)?, self.val(*b)?);
                let ty = self.lower_type(inst.ty)?;
                let r = self.emit(OP_SELECT, ty, &[c, x, y]);
                put(self, r);
            }
            Op::ExtractElt { vec, idx } => {
                let v = self.val(*vec)?;
                let ty = self.lower_type(inst.ty)?;
                let r = if let Some(c) = m.int_const(self.f, *idx) {
                    self.emit(OP_COMPOSITE_EXTRACT, ty, &[v, c as u32])
                } else {
                    let i = self.val(*idx)?;
                    self.emit(OP_VECTOR_EXTRACT_DYNAMIC, ty, &[v, i])
                };
                put(self, r);
            }
            Op::InsertElt { vec, elt, idx } => {
                let v = self.val(*vec)?;
                let e = self.val(*elt)?;
                let ty = self.lower_type(inst.ty)?;
                let r = if let Some(c) = m.int_const(self.f, *idx) {
                    self.emit(OP_COMPOSITE_INSERT, ty, &[e, v, c as u32])
                } else {
                    let i = self.val(*idx)?;
                    self.emit(OP_VECTOR_INSERT_DYNAMIC, ty, &[v, e, i])
                };
                put(self, r);
            }
            Op::Shuffle { a, b, mask } => {
                let comps = self.mask_components(*mask)?;
                let (x, y) = (self.val(*a)?, self.val(*b)?);
                let ty = self.lower_type(inst.ty)?;
                let mut w = vec![x, y];
                w.extend(comps);
                let r = self.emit(OP_VECTOR_SHUFFLE, ty, &w);
                put(self, r);
            }
            Op::ExtractVal { agg, idx } if matches!(self.vals.get(agg), Some(L::Sampled { .. })) => {
                let Some(L::Sampled { color }) = self.vals.get(agg).copied() else { unreachable!() };
                if idx.as_slice() != [0] {
                    return bail("the residency flag of a texture read is not supported");
                }
                put(self, color);
            }
            Op::ExtractVal { agg, idx } => {
                let v = self.val(*agg)?;
                let ty = self.lower_type(inst.ty)?;
                let mut w = vec![v];
                w.extend(idx.iter().copied());
                let r = self.emit(OP_COMPOSITE_EXTRACT, ty, &w);
                put(self, r);
            }
            Op::InsertVal { agg, val, idx } => {
                let a = self.val(*agg)?;
                let v = self.val(*val)?;
                let ty = self.lower_type(inst.ty)?;
                let mut w = vec![v, a];
                w.extend(idx.iter().copied());
                let r = self.emit(OP_COMPOSITE_INSERT, ty, &w);
                put(self, r);
            }
            Op::Call { callee, args } => {
                let name = match m.value(self.f, *callee).map(|v| &v.kind) {
                    Some(ValueKind::Function(fi)) => m.functions[*fi].name.clone(),
                    _ => return bail("calls through function pointers are not supported"),
                };
                if name.starts_with("llvm.lifetime.") || name.starts_with("llvm.assume") || name.starts_with("llvm.dbg.") {
                    return Ok(false);
                }
                if name == "air.discard_fragment" {
                    self.code.push(enc(OP_KILL, &[]));
                    return Ok(true);
                }
                if name == "air.get_read_sampler"
                    || name.starts_with("air.sample_")
                    || name.starts_with("air.gather_")
                    || name.starts_with("air.read_texture")
                    || name.starts_with("air.write_texture")
                    || name.starts_with("air.get_width_texture")
                    || name.starts_with("air.get_height_texture")
                {
                    self.texture_call(&name, args, inst)?;
                    return Ok(false);
                }
                if name.starts_with("air.simd_") {
                    self.simd_call(&name, args, inst)?;
                    return Ok(false);
                }
                if name.starts_with("air.dfdx.") || name.starts_with("air.dfdy.") {
                    let x = self.val(*args.first().ok_or_else(|| TranslateError("a derivative needs a value".into()))?)?;
                    let ty = self.lower_type(inst.ty)?;
                    let r = self.emit(if name.starts_with("air.dfdx.") { OP_DPDX } else { OP_DPDY }, ty, &[x]);
                    put(self, r);
                    return Ok(false);
                }
                if name.starts_with("air.wg.barrier") {
                    self.barrier(args)?;
                    return Ok(false);
                }
                if let Some(rest) = name.strip_prefix("air.atomic.") {
                    if let Some(r) = self.atomic_call(rest, args, inst)? {
                        put(self, r);
                    }
                    return Ok(false);
                }
                let r = self.math_call(&name, args, inst)?;
                put(self, r);
            }
            Op::Ret(v) => {
                if let Some(v) = v {
                    let value = self.val(*v)?;
                    let ret_ty = match m.ty(self.f.fn_type) {
                        Type::Func { ret, .. } => *ret,
                        _ => return bail("entry point has no function type"),
                    };
                    match m.ty(ret_ty).clone() {
                        Type::Struct { elems, .. } if elems.len() == outs.len() => {
                            for (k, o) in outs.iter().enumerate() {
                                let et = self.lower_type(elems[k])?;
                                let part = self.emit(OP_COMPOSITE_EXTRACT, et, &[value, k as u32]);
                                self.code.push(enc(OP_STORE, &[o.var, part]));
                            }
                        }
                        Type::Struct { .. } => return bail("returned struct does not match the shader outputs"),
                        _ if outs.len() == 1 => self.code.push(enc(OP_STORE, &[outs[0].var, value])),
                        _ => return bail("returned value does not match the shader outputs"),
                    }
                }
                self.code.push(enc(OP_RETURN, &[]));
                return Ok(true);
            }
            // branches and phi nodes come from the control flow plan
            Op::Br(_) | Op::CondBr { .. } | Op::Phi(_) => {}
            Op::Unreachable => {
                self.code.push(enc(OP_UNREACHABLE, &[]));
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Whole structs and arrays cannot be copied to or from a buffer yet.
    fn check_buffer_access(&self, ptr: ValueId, value_ty: TypeId) -> Res<()> {
        let in_buffer = match self.m.type_of(Some(self.f), ptr).map(|t| self.m.ty(t)) {
            Some(Type::Ptr { addrspace, .. }) => *addrspace != 0,
            _ => false,
        };
        if in_buffer && matches!(self.m.ty(value_ty), Type::Struct { .. } | Type::Array { .. }) {
            return bail("copying a whole struct or array to or from a buffer is not supported yet");
        }
        Ok(())
    }

    fn mask_components(&self, mask: ValueId) -> Res<Vec<u32>> {
        let v = self.m.value(self.f, mask).ok_or_else(|| TranslateError("shuffle mask is unknown".into()))?;
        let n = match self.m.ty(v.ty) {
            Type::Vector { n, .. } => *n as usize,
            _ => return bail("shuffle mask is not a vector"),
        };
        let ValueKind::Const(c) = &v.kind else {
            return bail("shuffle mask is not a constant");
        };
        match c {
            Const::Null => Ok(vec![0; n]),
            Const::Undef | Const::Poison => Ok(vec![0xFFFF_FFFF; n]),
            Const::Data(raw) => Ok(raw.iter().map(|&r| r as u32).collect()),
            Const::Aggregate(items) => items
                .iter()
                .map(|&it| match self.m.value(self.f, it).map(|v| &v.kind) {
                    Some(ValueKind::Const(Const::Int(i))) => Ok(*i as u32),
                    Some(ValueKind::Const(Const::Null)) => Ok(0),
                    Some(ValueKind::Const(Const::Undef)) | Some(ValueKind::Const(Const::Poison)) => Ok(0xFFFF_FFFF),
                    _ => bail("shuffle mask element is not a constant"),
                })
                .collect(),
            _ => bail("unsupported shuffle mask"),
        }
    }

    fn cast(&mut self, inst: &Inst, op: CastOp, a: ValueId) -> Res<()> {
        let m = self.m;
        let src_ty = m.type_of(Some(self.f), a).ok_or_else(|| TranslateError("cast operand has no type".into()))?;
        let res = inst.result;
        let set = |t: &mut Self, l: L| {
            if let Some(r) = res {
                t.vals.insert(r, l);
            }
        };
        if matches!(m.ty(src_ty), Type::Ptr { .. }) || matches!(m.ty(inst.ty), Type::Ptr { .. }) {
            if op == CastOp::Bitcast && matches!(m.ty(src_ty), Type::Ptr { .. }) && matches!(m.ty(inst.ty), Type::Ptr { .. }) {
                set(self, L::PtrCast);
                return Ok(());
            }
            return bail("pointer/integer casts are not supported");
        }
        // 32 -> 64 bit widening is delayed: it is normally just an array index
        if matches!(op, CastOp::ZExt | CastOp::SExt) && matches!(m.ty(src_ty), Type::Int(32)) && matches!(m.ty(inst.ty), Type::Int(64)) {
            let src = self.val(a)?;
            set(self, L::Widened { src, signed: op == CastOp::SExt, ty: inst.ty });
            return Ok(());
        }
        let x = self.val(a)?;
        let ty = self.lower_type(inst.ty)?;
        // bool -> integer
        if matches!(op, CastOp::ZExt | CastOp::SExt) && self.is_bool(src_ty) {
            let scalar = match m.ty(inst.ty) {
                Type::Int(_) => inst.ty,
                _ => return bail("casting boolean vectors to integers is not supported yet"),
            };
            let one = if op == CastOp::SExt { u64::MAX } else { 1 };
            let (c1, c0) = (self.scalar_const(scalar, one)?, self.scalar_const(scalar, 0)?);
            let r = self.emit(OP_SELECT, ty, &[x, c1, c0]);
            set(self, L::Id(r));
            return Ok(());
        }
        let opc = match op {
            CastOp::Trunc | CastOp::ZExt => OP_U_CONVERT,
            CastOp::SExt => OP_S_CONVERT,
            CastOp::FpToUi => OP_CONVERT_F_TO_U,
            CastOp::FpToSi => OP_CONVERT_F_TO_S,
            CastOp::UiToFp => OP_CONVERT_U_TO_F,
            CastOp::SiToFp => OP_CONVERT_S_TO_F,
            CastOp::FpTrunc | CastOp::FpExt => OP_F_CONVERT,
            CastOp::Bitcast => OP_BITCAST,
            CastOp::PtrToInt | CastOp::IntToPtr | CastOp::AddrSpaceCast => return bail("pointer casts are not supported"),
        };
        let r = self.emit(opc, ty, &[x]);
        set(self, L::Id(r));
        Ok(())
    }

    fn float_const_like(&mut self, ty: TypeId, value: f32) -> Res<u32> {
        let (scalar, n) = match self.m.ty(ty).clone() {
            Type::Vector { n, elem } => (elem, Some(n)),
            _ => (ty, None),
        };
        let bits = match self.m.ty(scalar) {
            Type::Float => value.to_bits() as u64,
            Type::Double => (value as f64).to_bits(),
            _ => return bail("expected a float type"),
        };
        let c = self.scalar_const(scalar, bits)?;
        match n {
            None => Ok(c),
            Some(n) => {
                let vt = self.lower_type(ty)?;
                Ok(self.b.constant(OP_CONSTANT_COMPOSITE, vt, &vec![c; n as usize]))
            }
        }
    }

    /// `air.convert.<dst kind>.<dst type>.<src kind>.<src type>`, kinds: f, s, u.
    fn convert_call(&mut self, name: &str, args: &[ValueId], inst: &Inst) -> Res<u32> {
        let rest = &name["air.convert.".len()..];
        let parts: Vec<&str> = rest.split('.').collect();
        if parts.len() != 4 || args.len() != 1 {
            return bail(format!("unsupported function call '{name}'"));
        }
        let (dk, sk) = (parts[0], parts[2]);
        let src_ty = self
            .m
            .type_of(Some(self.f), args[0])
            .ok_or_else(|| TranslateError("conversion operand has no type".into()))?;
        let x = self.val(args[0])?;
        let ty = self.lower_type(inst.ty)?;
        // boolean source: pick 1 or 0 (all ones for signed integers)
        if self.is_bool(src_ty) {
            let (one, zero) = match (dk, self.m.ty(inst.ty).clone()) {
                ("f", _) => (self.float_const_like(inst.ty, 1.0)?, self.float_const_like(inst.ty, 0.0)?),
                (_, Type::Int(_)) => {
                    let ones = if dk == "s" { u64::MAX } else { 1 };
                    (self.scalar_const(inst.ty, ones)?, self.scalar_const(inst.ty, 0)?)
                }
                _ => return bail("converting boolean vectors to integers is not supported yet"),
            };
            return Ok(self.emit(OP_SELECT, ty, &[x, one, zero]));
        }
        let opc = match (dk, sk) {
            ("f", "s") => OP_CONVERT_S_TO_F,
            ("f", "u") => OP_CONVERT_U_TO_F,
            ("s", "f") => OP_CONVERT_F_TO_S,
            ("u", "f") => OP_CONVERT_F_TO_U,
            ("f", "f") => OP_F_CONVERT,
            ("s" | "u", "s" | "u") => {
                if self.lower_type(src_ty)? == ty {
                    return Ok(x);
                }
                if sk == "s" { OP_S_CONVERT } else { OP_U_CONVERT }
            }
            _ => return bail(format!("unsupported function call '{name}'")),
        };
        if opc == OP_F_CONVERT && self.lower_type(src_ty)? == ty {
            return Ok(x);
        }
        Ok(self.emit(opc, ty, &[x]))
    }

    fn math_call(&mut self, name: &str, args: &[ValueId], inst: &Inst) -> Res<u32> {
        if name.starts_with("air.convert.") {
            return self.convert_call(name, args, inst);
        }
        let base = name.strip_prefix("llvm.").or_else(|| name.strip_prefix("air.")).unwrap_or(name);
        let base = base.strip_prefix("fast_").unwrap_or(base);
        let base = base.split('.').next().unwrap_or(base);
        let float = self.is_float(inst.ty);
        let ty = self.lower_type(inst.ty)?;
        let mut ids = Vec::new();
        for a in args {
            ids.push(self.val(*a)?);
        }
        if base == "dot" && args.len() == 2 {
            return Ok(self.emit(OP_DOT, ty, &ids));
        }
        if base == "saturate" && args.len() == 1 {
            let (z, o) = (self.float_const_like(inst.ty, 0.0)?, self.float_const_like(inst.ty, 1.0)?);
            ids.push(z);
            ids.push(o);
            return self.ext_inst(ty, 43, &ids);
        }
        let op = match base {
            "round" => 1, // ties are implementation defined in GLSL.std.450
            "trunc" => 3,
            "fabs" => 4,
            "sign" => 6,
            "floor" => 8,
            "ceil" => 9,
            "fract" => 10,
            "sin" => 13,
            "cos" => 14,
            "tan" => 15,
            "asin" => 16,
            "acos" => 17,
            "atan" => 18,
            "sinh" => 19,
            "cosh" => 20,
            "tanh" => 21,
            "atan2" => 25,
            "pow" => 26,
            "exp" => 27,
            "log" => 28,
            "exp2" => 29,
            "log2" => 30,
            "sqrt" => 31,
            "rsqrt" => 32,
            "fmin" | "minnum" => 37,
            "fmax" | "maxnum" => 40,
            "min" if float => 37,
            "max" if float => 40,
            "clamp" | "fclamp" if float => 43,
            "mix" => 46,
            "step" => 48,
            "smoothstep" => 49,
            "fma" | "fmuladd" => 50,
            "length" => 66,
            "distance" => 67,
            "cross" => 68,
            "normalize" => 69,
            _ => return bail(format!("unsupported function call '{name}' (not implemented yet)")),
        };
        self.ext_inst(ty, op, &ids)
    }

    fn ext_inst(&mut self, ty: u32, op: u32, args: &[u32]) -> Res<u32> {
        let set = self.glsl_set();
        let mut w = vec![set, op];
        w.extend_from_slice(args);
        Ok(self.emit(OP_EXT_INST, ty, &w))
    }
}
