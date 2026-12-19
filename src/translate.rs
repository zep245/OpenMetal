//! AIR (LLVM IR from Apple's Metal compiler) to SPIR-V for Vulkan.
//!
//! Step 2 handles one entry point (vertex or fragment) with straight-line
//! code: arithmetic, vectors, local arrays, math calls and the shader
//! inputs/outputs. Branches, loops, buffers, textures and compute come in
//! later steps. Anything not supported gives a clear error.

use crate::ir::*;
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

pub struct Translation {
    pub words: Vec<u32>,
    pub warnings: Vec<String>,
}

enum L {
    Id(u32),
    /// zext/sext of a 32-bit integer to 64 bits, made only if really needed
    Widened { src: u32, signed: bool, ty: TypeId },
    /// pointer-to-pointer bitcast (only lifetime markers use these)
    PtrCast,
}

struct Tr<'a> {
    m: &'a Module,
    f: &'a Function,
    b: Builder,
    types: HashMap<TypeId, u32>,
    vals: HashMap<ValueId, L>,
    consts: HashMap<ValueId, u32>,
    glsl: Option<u32>,
    vars: Vec<Vec<u32>>,
    code: Vec<Vec<u32>>,
    warnings: Vec<String>,
    lowering: Vec<TypeId>,
}

struct OutVar {
    var: u32,
}

pub fn translate(m: &Module, entry: &EntryPoint) -> Res<Translation> {
    let model = match entry.stage {
        Stage::Vertex => EXEC_VERTEX,
        Stage::Fragment => EXEC_FRAGMENT,
        Stage::Kernel => return bail("compute kernels are not supported yet (planned for a later step)"),
    };
    let f = &m.functions[entry.function];
    if f.is_decl || f.blocks.is_empty() {
        return bail("entry point has no body");
    }
    if f.blocks.len() != 1 {
        return bail("this shader has branches or loops; control flow is not supported yet (planned for a later step)");
    }
    let mut t = Tr {
        m,
        f,
        b: Builder::new(),
        types: HashMap::new(),
        vals: HashMap::new(),
        consts: HashMap::new(),
        glsl: None,
        vars: Vec::new(),
        code: Vec::new(),
        warnings: Vec::new(),
        lowering: Vec::new(),
    };
    t.b.capability(CAP_SHADER);

    let void = t.b.type_decl(OP_TYPE_VOID, &[]);
    let fn_ty = t.b.type_decl(OP_TYPE_FUNCTION, &[void]);
    let fn_id = t.b.id();
    let mut interface: Vec<u32> = Vec::new();

    // ---- inputs
    let mut in_loc = 0u32;
    let mut input_loads: Vec<(ValueId, u32, u32)> = Vec::new(); // (arg value, variable, type)
    let mut covered = vec![false; f.args.len()];
    for item in &entry.inputs {
        let idx = item.first_int().ok_or_else(|| TranslateError("input without an argument index".into()))? as usize;
        let arg = *f.args.get(idx).ok_or_else(|| TranslateError(format!("input refers to missing argument {idx}")))?;
        covered[idx] = true;
        let llty = f.values[idx].ty;
        let kind = item.kind().unwrap_or("").to_string();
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
                // ints are [argument index, location, ...]; not yet checked against a real sample
                let loc = item.ints().get(1).copied().unwrap_or(0) as u32;
                t.b.decorate(var, DEC_LOCATION, &[loc]);
                t.warn("vertex attributes (air.vertex_input) are untested: no sample shader has been checked yet");
            }
            (Stage::Fragment, "air.position") => {
                t.b.decorate(var, DEC_BUILTIN, &[BI_FRAG_COORD]);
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
        input_loads.push((arg, var, ty));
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
            (_, k) => return bail(format!("unsupported shader output '{k}' (not implemented yet)")),
        }
        interface.push(var);
        outs.push(OutVar { var });
    }

    // ---- body
    let label = t.b.id();
    let mut loads = Vec::new();
    for (arg, var, ty) in &input_loads {
        let r = t.b.id();
        loads.push(enc(OP_LOAD, &[*ty, r, *var]));
        t.vals.insert(*arg, L::Id(r));
    }
    let mut returned = false;
    for inst in &f.blocks[0] {
        if returned {
            return bail("code after return");
        }
        if t.inst(inst, &outs)? {
            returned = true;
        }
    }
    if !returned {
        return bail("function does not return");
    }

    let mut words = Vec::new();
    words.extend(enc(OP_FUNCTION, &[void, fn_id, 0, fn_ty]));
    words.extend(enc(OP_LABEL, &[label]));
    for v in &t.vars {
        words.extend(v);
    }
    for l in &loads {
        words.extend(l);
    }
    for c in &t.code {
        words.extend(c);
    }
    words.extend(enc(OP_FUNCTION_END, &[]));
    t.b.function_words(words);
    t.b.name(fn_id, "main");
    t.b.entry_point(model, fn_id, &entry.name, &interface);
    if entry.stage == Stage::Fragment {
        t.b.execution_mode(fn_id, MODE_ORIGIN_UPPER_LEFT, &[]);
    }
    let warnings = std::mem::take(&mut t.warnings);
    Ok(Translation { words: t.b.finish(), warnings })
}

impl<'a> Tr<'a> {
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
            Type::Ptr { elem, addrspace } => {
                if addrspace != 0 {
                    return bail(format!("address space {addrspace} (buffers, threadgroup memory) is not supported yet"));
                }
                let e = self.lower_type(elem)?;
                self.b.type_decl(OP_TYPE_POINTER, &[SC_FUNCTION, e])
            }
            other => return bail(format!("unsupported type {other:?}")),
        };
        Ok(id)
    }

    fn const_u32(&mut self, v: u32) -> u32 {
        let t = self.b.type_decl(OP_TYPE_INT, &[32, 0]);
        self.b.constant(OP_CONSTANT, t, &[v])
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
        if let Some(&c) = self.consts.get(&vid) {
            return Ok(c);
        }
        let (m, f) = (self.m, self.f);
        let v = m.value(f, vid).ok_or_else(|| TranslateError(format!("unknown value {vid}")))?;
        let ty = v.ty;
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
            Some(L::PtrCast) => return bail("a pointer cast is used by something other than lifetime markers"),
            None => {}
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
                let p = self.val(*ptr)?;
                let ty = self.lower_type(inst.ty)?;
                let r = self.emit(OP_LOAD, ty, &[p]);
                put(self, r);
            }
            Op::Store { ptr, val } => {
                let p = self.val(*ptr)?;
                let v = self.val(*val)?;
                self.code.push(enc(OP_STORE, &[p, v]));
            }
            Op::Gep { base, indices } => {
                if indices.is_empty() || self.m.int_const(self.f, indices[0]) != Some(0) {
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
                if matches!(m.ty(inst.ty), Type::Vector { .. }) {
                    let ct = m.type_of(Some(self.f), *cond);
                    if !ct.map(|t| matches!(m.ty(t), Type::Vector { .. })).unwrap_or(false) {
                        return bail("select with a single condition on vectors is not supported yet");
                    }
                }
                let (c, x, y) = (self.val(*cond)?, self.val(*a)?, self.val(*b)?);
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
            Op::Br(_) | Op::CondBr { .. } | Op::Phi(_) | Op::Unreachable => {
                return bail("branches, loops and phi nodes are not supported yet");
            }
        }
        Ok(false)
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

    fn math_call(&mut self, name: &str, args: &[ValueId], inst: &Inst) -> Res<u32> {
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
