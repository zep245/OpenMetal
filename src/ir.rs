//! LLVM IR reader for Apple AIR modules (LLVM bitcode, typed pointers).
//!
//! This turns the block/record tree from `bitstream.rs` into types,
//! constants, functions with instructions, and metadata. Only what the
//! SPIR-V translator needs is decoded. An instruction we do not know is
//! an error, because the value numbering would go wrong after it.

use crate::bitstream::{self, Block, Record};
use std::fmt;

#[derive(Debug)]
pub struct IrError(pub String);

impl fmt::Display for IrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ir: {}", self.0)
    }
}
impl std::error::Error for IrError {}
impl From<bitstream::BitError> for IrError {
    fn from(e: bitstream::BitError) -> Self {
        IrError(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, IrError>;

fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(IrError(msg.into()))
}

pub type TypeId = u32;
pub type ValueId = u32;

#[derive(Debug, Clone, PartialEq)]
pub enum Type {
    Void,
    Half,
    Float,
    Double,
    Int(u32),
    Ptr { elem: TypeId, addrspace: u32 },
    Vector { n: u32, elem: TypeId },
    Array { n: u64, elem: TypeId },
    Struct { packed: bool, elems: Vec<TypeId>, name: Option<String> },
    Func { ret: TypeId, params: Vec<TypeId>, vararg: bool },
    Label,
    Metadata,
    Other(u32),
}

#[derive(Debug, Clone, PartialEq)]
pub enum Const {
    Null,
    Undef,
    Poison,
    Int(i64),
    /// Raw bits of a half/float/double.
    Float(u64),
    Aggregate(Vec<ValueId>),
    /// Elements of a constant vector/array of numbers (raw ints or float bits).
    Data(Vec<u64>),
    /// A constant address calculation, e.g. `getelementptr inbounds (@var, 0, 0)`:
    /// the source element type and (type, value id) of the base and of each index.
    Gep { src_ty: TypeId, ops: Vec<(TypeId, ValueId)> },
    /// A constant cast of another constant (for example a bitcast of a global's address).
    Cast(ValueId),
    /// A constant expression or string we do not decode.
    Other(u32),
}

#[derive(Debug, Clone)]
pub enum ValueKind {
    Function(usize),
    GlobalVar(String),
    Const(Const),
    Arg(u32),
    Inst,
}

#[derive(Debug, Clone)]
pub struct Value {
    pub ty: TypeId,
    pub kind: ValueKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add, Sub, Mul, UDiv, SDiv, URem, SRem, Shl, LShr, AShr, And, Or, Xor,
    FAdd, FSub, FMul, FDiv, FRem,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CastOp {
    Trunc, ZExt, SExt, FpToUi, FpToSi, UiToFp, SiToFp, FpTrunc, FpExt,
    PtrToInt, IntToPtr, Bitcast, AddrSpaceCast,
}

#[derive(Debug, Clone)]
pub enum Op {
    Binop { op: BinOp, a: ValueId, b: ValueId },
    FNeg(ValueId),
    Cast { op: CastOp, a: ValueId },
    Gep { base: ValueId, indices: Vec<ValueId> },
    Load { ptr: ValueId },
    Store { ptr: ValueId, val: ValueId },
    Alloca { elem: TypeId },
    Cmp { pred: u32, a: ValueId, b: ValueId, float: bool },
    Select { cond: ValueId, a: ValueId, b: ValueId },
    ExtractElt { vec: ValueId, idx: ValueId },
    InsertElt { vec: ValueId, elt: ValueId, idx: ValueId },
    Shuffle { a: ValueId, b: ValueId, mask: ValueId },
    ExtractVal { agg: ValueId, idx: Vec<u32> },
    InsertVal { agg: ValueId, val: ValueId, idx: Vec<u32> },
    Call { callee: ValueId, args: Vec<ValueId> },
    Ret(Option<ValueId>),
    Br(u32),
    CondBr { cond: ValueId, t: u32, f: u32 },
    Phi(Vec<(ValueId, u32)>),
    Unreachable,
}

#[derive(Debug, Clone)]
pub struct Inst {
    /// The value this instruction defines, if any.
    pub result: Option<ValueId>,
    /// Result type (void type id if none).
    pub ty: TypeId,
    pub op: Op,
}

#[derive(Debug, Clone)]
pub struct Function {
    pub name: String,
    pub fn_type: TypeId,
    pub is_decl: bool,
    /// Function-local values; value id = module.values.len() + index.
    pub values: Vec<Value>,
    pub args: Vec<ValueId>,
    pub blocks: Vec<Vec<Inst>>,
}

#[derive(Debug, Clone)]
pub enum Md {
    Str(String),
    Value { ty: TypeId, val: ValueId },
    Node(Vec<Option<usize>>),
    Other,
}

#[derive(Debug, Clone)]
pub struct Module {
    pub triple: String,
    pub data_layout: String,
    pub types: Vec<Type>,
    pub values: Vec<Value>,
    pub functions: Vec<Function>,
    pub metadata: Vec<Md>,
    pub named_md: Vec<(String, Vec<usize>)>,
    /// global variable value id -> value id of its initializer
    pub global_inits: std::collections::HashMap<ValueId, ValueId>,
}

// ------------------------------------------------------------------ util

fn text(ops: &[u64]) -> String {
    ops.iter().map(|&c| (c as u8) as char).collect()
}

fn signed_vbr(v: u64) -> i64 {
    if v & 1 == 0 {
        (v >> 1) as i64
    } else if v == 1 {
        i64::MIN
    } else {
        -((v >> 1) as i64)
    }
}

fn read_vbr6(data: &[u8], bit: &mut usize) -> Option<u64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        let mut chunk = 0u32;
        for i in 0..6 {
            let p = *bit + i;
            let byte = *data.get(p >> 3)?;
            chunk |= (((byte >> (p & 7)) & 1) as u32) << i;
        }
        *bit += 6;
        if shift >= 60 {
            return None;
        }
        val |= ((chunk & 31) as u64) << shift;
        shift += 5;
        if chunk & 32 == 0 {
            return Some(val);
        }
    }
}

// ---------------------------------------------------------------- Module

impl Module {
    pub fn from_bitcode(data: &[u8]) -> Result<Module> {
        // accept both plain bitcode and bitcode with the 0x0B17C0DE wrapper
        let data = crate::metallib::unwrap_bitcode(data).map_err(|e| IrError(e.to_string()))?;
        let top = bitstream::parse(data)?;
        let module_block = top
            .iter()
            .find(|b| b.id == 8)
            .ok_or_else(|| IrError("no MODULE block".into()))?;
        let strtab: Option<Vec<u8>> = top
            .iter()
            .find(|b| b.id == 23)
            .and_then(|b| b.records().find_map(|r| r.blob.clone()));
        let mut m = Module {
            triple: String::new(),
            data_layout: String::new(),
            types: Vec::new(),
            values: Vec::new(),
            functions: Vec::new(),
            metadata: Vec::new(),
            named_md: Vec::new(),
            global_inits: Default::default(),
        };
        m.read_module(module_block, strtab.as_deref())?;
        Ok(m)
    }

    pub fn ty(&self, id: TypeId) -> &Type {
        static UNKNOWN: Type = Type::Other(u32::MAX);
        self.types.get(id as usize).unwrap_or(&UNKNOWN)
    }

    /// Find or create `elem*` in address space `addrspace`.
    pub fn ptr_to(&mut self, elem: TypeId, addrspace: u32) -> TypeId {
        let t = Type::Ptr { elem, addrspace };
        self.intern(t)
    }

    pub fn intern(&mut self, t: Type) -> TypeId {
        if let Some(i) = self.types.iter().position(|x| *x == t) {
            return i as TypeId;
        }
        self.types.push(t);
        (self.types.len() - 1) as TypeId
    }

    pub fn type_of(&self, f: Option<&Function>, id: ValueId) -> Option<TypeId> {
        let g = self.values.len() as u32;
        if id < g {
            Some(self.values[id as usize].ty)
        } else {
            f.and_then(|f| f.values.get((id - g) as usize)).map(|v| v.ty)
        }
    }

    pub fn value<'a>(&'a self, f: &'a Function, id: ValueId) -> Option<&'a Value> {
        let g = self.values.len() as u32;
        if id < g {
            self.values.get(id as usize)
        } else {
            f.values.get((id - g) as usize)
        }
    }

    pub fn find_function(&self, name: &str) -> Option<usize> {
        self.functions.iter().position(|f| f.name == name)
    }

    fn read_module(&mut self, b: &Block, strtab: Option<&[u8]>) -> Result<()> {
        let mut version = 0u64;
        let mut fn_records: Vec<(usize, bool)> = Vec::new(); // (function index, is_decl)
        let mut pending_bodies: Vec<&Block> = Vec::new();
        let mut vst_names: Vec<(u32, String)> = Vec::new();

        for item in &b.items {
            match item {
                bitstream::Item::Record(r) => match r.code {
                    1 => version = r.ops.first().copied().unwrap_or(0),
                    2 => self.triple = text(&r.ops),
                    3 => self.data_layout = text(&r.ops),
                    7 => {
                        let (name, rest) = self.record_name(r, version, strtab)?;
                        let explicit = rest.get(1).map(|v| v & 2 != 0).unwrap_or(false);
                        let aspace = if explicit { (rest.get(1).copied().unwrap_or(0) >> 2) as u32 } else { 0 };
                        let vt = rest.first().copied().unwrap_or(0) as TypeId;
                        let ty = if explicit { self.ptr_to(vt, aspace) } else { vt };
                        if let Some(&init) = rest.get(2) {
                            if init != 0 {
                                self.global_inits.insert(self.values.len() as ValueId, (init - 1) as ValueId);
                            }
                        }
                        self.values.push(Value { ty, kind: ValueKind::GlobalVar(name) });
                    }
                    8 => {
                        let (name, rest) = self.record_name(r, version, strtab)?;
                        let fn_type = rest.first().copied().ok_or_else(|| IrError("short FUNCTION record".into()))? as TypeId;
                        let is_decl = rest.get(2).copied().unwrap_or(0) != 0;
                        let fidx = self.functions.len();
                        let ty = self.ptr_to(fn_type, 0);
                        self.functions.push(Function {
                            name,
                            fn_type,
                            is_decl,
                            values: Vec::new(),
                            args: Vec::new(),
                            blocks: Vec::new(),
                        });
                        self.values.push(Value { ty, kind: ValueKind::Function(fidx) });
                        fn_records.push((fidx, is_decl));
                    }
                    9 | 14 | 18 => {
                        // aliases / ifuncs: they take a value id, we do not model them
                        self.values.push(Value { ty: 0, kind: ValueKind::GlobalVar(String::new()) });
                    }
                    _ => {}
                },
                bitstream::Item::Block(c) => match c.id {
                    17 => self.read_types(c)?,
                    11 => {
                        let mut vals = std::mem::take(&mut self.values);
                        self.read_constants(c, &mut vals)?;
                        self.values = vals;
                    }
                    15 => self.read_metadata(c)?,
                    12 => pending_bodies.push(c),
                    14 => {
                        for r in c.records() {
                            if r.code == 1 && !r.ops.is_empty() {
                                vst_names.push((r.ops[0] as u32, text(&r.ops[1..])));
                            }
                        }
                    }
                    _ => {}
                },
            }
        }

        // names from an old-style symbol table
        for (vid, name) in vst_names {
            if let Some(Value { kind: ValueKind::Function(fi), .. }) = self.values.get(vid as usize) {
                let fi = *fi;
                self.functions[fi].name = name;
            }
        }

        let mut bodies = pending_bodies.into_iter();
        for (fidx, is_decl) in fn_records {
            if is_decl {
                continue;
            }
            let body = bodies.next().ok_or_else(|| IrError("missing function body".into()))?;
            self.read_function_body(fidx, body)?;
        }
        Ok(())
    }

    /// Split a GLOBALVAR/FUNCTION record into its name and the remaining fields.
    fn record_name<'r>(&self, r: &'r Record, version: u64, strtab: Option<&[u8]>) -> Result<(String, &'r [u64])> {
        if version >= 2 {
            if r.ops.len() < 2 {
                return err("short global record");
            }
            let off = r.ops[0] as usize;
            let len = r.ops[1] as usize;
            let name = strtab
                .and_then(|s| s.get(off..off.checked_add(len)?))
                .map(|b| String::from_utf8_lossy(b).into_owned())
                .unwrap_or_default();
            Ok((name, &r.ops[2..]))
        } else {
            Ok((String::new(), &r.ops[..]))
        }
    }

    fn read_types(&mut self, b: &Block) -> Result<()> {
        let mut pending_name: Option<String> = None;
        for r in b.records() {
            let o = &r.ops;
            let get = |i: usize| -> Result<u64> {
                o.get(i).copied().ok_or_else(|| IrError(format!("short type record {}", r.code)))
            };
            let t = match r.code {
                1 => continue,
                2 => Type::Void,
                3 => Type::Float,
                4 => Type::Double,
                5 => Type::Label,
                6 => Type::Struct { packed: false, elems: Vec::new(), name: pending_name.take() },
                7 => Type::Int(get(0)? as u32),
                8 => Type::Ptr { elem: get(0)? as TypeId, addrspace: o.get(1).copied().unwrap_or(0) as u32 },
                10 => Type::Half,
                11 => Type::Array { n: get(0)?, elem: get(1)? as TypeId },
                12 => Type::Vector { n: get(0)? as u32, elem: get(1)? as TypeId },
                16 => Type::Metadata,
                18 => Type::Struct { packed: get(0)? != 0, elems: o[1..].iter().map(|&v| v as TypeId).collect(), name: None },
                19 => {
                    pending_name = Some(text(o));
                    continue;
                }
                20 => Type::Struct { packed: get(0)? != 0, elems: o[1..].iter().map(|&v| v as TypeId).collect(), name: pending_name.take() },
                21 => Type::Func { vararg: get(0)? != 0, ret: get(1)? as TypeId, params: o[2..].iter().map(|&v| v as TypeId).collect() },
                c => Type::Other(c),
            };
            self.types.push(t);
        }
        Ok(())
    }

    fn read_constants(&mut self, b: &Block, vals: &mut Vec<Value>) -> Result<()> {
        let mut cur: TypeId = 0;
        for r in b.records() {
            let o = &r.ops;
            let c = match r.code {
                1 => {
                    cur = o.first().copied().unwrap_or(0) as TypeId;
                    continue;
                }
                2 => Const::Null,
                3 => Const::Undef,
                26 => Const::Poison,
                4 => Const::Int(signed_vbr(o.first().copied().unwrap_or(0))),
                6 => Const::Float(o.first().copied().unwrap_or(0)),
                7 => Const::Aggregate(o.iter().map(|&v| v as ValueId).collect()),
                22 => Const::Data(o.clone()),
                // CE_GEP and CE_INBOUNDS_GEP: [source type, (type, value)...]
                12 | 20 if o.len() >= 3 && o.len() % 2 == 1 => Const::Gep {
                    src_ty: o[0] as TypeId,
                    ops: o[1..].chunks(2).map(|p| (p[0] as TypeId, p[1] as ValueId)).collect(),
                },
                // CE_CAST: [opcode, source type, value]
                11 if o.len() == 3 => Const::Cast(o[2] as ValueId),
                c => Const::Other(c),
            };
            vals.push(Value { ty: cur, kind: ValueKind::Const(c) });
        }
        Ok(())
    }

    fn read_metadata(&mut self, b: &Block) -> Result<()> {
        let mut pending_name: Option<String> = None;
        for r in b.records() {
            let o = &r.ops;
            match r.code {
                35 => {
                    // STRINGS: [count, offset to chars] + blob(lengths, chars)
                    let count = o.first().copied().unwrap_or(0) as usize;
                    let off = o.get(1).copied().unwrap_or(0) as usize;
                    let blob = r.blob.as_deref().unwrap_or(&[]);
                    let mut bit = 0usize;
                    let mut pos = off;
                    for _ in 0..count {
                        let len = read_vbr6(blob, &mut bit).ok_or_else(|| IrError("bad metadata string table".into()))? as usize;
                        let s = blob.get(pos..pos + len).ok_or_else(|| IrError("metadata string out of range".into()))?;
                        self.metadata.push(Md::Str(String::from_utf8_lossy(s).into_owned()));
                        pos += len;
                    }
                }
                2 => self.metadata.push(Md::Value {
                    ty: o.first().copied().unwrap_or(0) as TypeId,
                    val: o.get(1).copied().unwrap_or(0) as ValueId,
                }),
                3 => self.metadata.push(Md::Node(
                    o.iter().map(|&v| if v == 0 { None } else { Some((v - 1) as usize) }).collect(),
                )),
                4 => pending_name = Some(text(o)),
                10 => {
                    if let Some(n) = pending_name.take() {
                        self.named_md.push((n, o.iter().map(|&v| v as usize).collect()));
                    }
                }
                // index offset / index / kinds etc. do not define ids we use
                38 | 39 | 6 => {}
                // every other node-like record defines one metadata id
                1 | 5 | 7 | 8 | 9 | 12..=34 | 37 | 40..=47 => self.metadata.push(Md::Other),
                _ => {}
            }
        }
        Ok(())
    }

    fn read_function_body(&mut self, fidx: usize, b: &Block) -> Result<()> {
        let fn_type = self.functions[fidx].fn_type;
        let (params, ret_ty) = match self.ty(fn_type) {
            Type::Func { params, ret, .. } => (params.clone(), *ret),
            _ => return err("function without a function type"),
        };
        let _ = ret_ty;
        let g = self.values.len() as u32;
        let mut local: Vec<Value> = Vec::new();
        let mut args = Vec::new();
        for (i, p) in params.iter().enumerate() {
            local.push(Value { ty: *p, kind: ValueKind::Arg(i as u32) });
            args.push(g + i as u32);
        }
        let mut blocks: Vec<Vec<Inst>> = Vec::new();
        let mut cur: Vec<Inst> = Vec::new();
        let mut declared_blocks = 0usize;

        for item in &b.items {
            match item {
                bitstream::Item::Block(c) => {
                    if c.id == 11 {
                        // function-level constants
                        let mut all = std::mem::take(&mut local);
                        // read_constants only appends, so it works on the local table
                        self.read_constants(c, &mut all)?;
                        local = all;
                    }
                }
                bitstream::Item::Record(r) => {
                    if r.code == 1 {
                        declared_blocks = r.ops.first().copied().unwrap_or(0) as usize;
                        continue;
                    }
                    if r.code == 33 || r.code == 35 {
                        continue; // debug locations
                    }
                    let inst_num = g + local.len() as u32;
                    let inst = self.read_inst(r, inst_num, &local)?;
                    let terminator = matches!(inst.op, Op::Ret(_) | Op::Br(_) | Op::CondBr { .. } | Op::Unreachable);
                    if let Some(res) = inst.result {
                        debug_assert_eq!(res, inst_num);
                        local.push(Value { ty: inst.ty, kind: ValueKind::Inst });
                    }
                    cur.push(inst);
                    if terminator {
                        blocks.push(std::mem::take(&mut cur));
                    }
                }
            }
        }
        if !cur.is_empty() {
            return err("function body does not end with a terminator");
        }
        if blocks.len() != declared_blocks {
            return err(format!("function has {} blocks, header says {}", blocks.len(), declared_blocks));
        }
        let f = &mut self.functions[fidx];
        f.values = local;
        f.args = args;
        f.blocks = blocks;
        Ok(())
    }

    fn void_ty(&mut self) -> TypeId {
        self.intern(Type::Void)
    }

    fn val_ty(&self, local: &[Value], id: ValueId) -> Option<TypeId> {
        let g = self.values.len() as u32;
        if id < g {
            Some(self.values[id as usize].ty)
        } else {
            local.get((id - g) as usize).map(|v| v.ty)
        }
    }

    /// Read "value, and its type if it is a forward reference".
    fn pair(&self, o: &[u64], i: &mut usize, n: u32, local: &[Value]) -> Result<(ValueId, TypeId)> {
        let rel = *o.get(*i).ok_or_else(|| IrError("short instruction record".into()))? as u32;
        *i += 1;
        let id = n.wrapping_sub(rel);
        if id < n {
            let ty = self.val_ty(local, id).ok_or_else(|| IrError("operand has no type".into()))?;
            Ok((id, ty))
        } else {
            let ty = *o.get(*i).ok_or_else(|| IrError("missing forward-reference type".into()))? as TypeId;
            *i += 1;
            Ok((id, ty))
        }
    }

    fn rel(&self, o: &[u64], i: &mut usize, n: u32) -> Result<ValueId> {
        let rel = *o.get(*i).ok_or_else(|| IrError("short instruction record".into()))? as u32;
        *i += 1;
        Ok(n.wrapping_sub(rel))
    }

    fn num(o: &[u64], i: &mut usize) -> Result<u64> {
        let v = *o.get(*i).ok_or_else(|| IrError("short instruction record".into()))?;
        *i += 1;
        Ok(v)
    }

    fn read_inst(&mut self, r: &Record, n: u32, local: &[Value]) -> Result<Inst> {
        let o = &r.ops[..];
        let mut i = 0usize;
        let void = self.void_ty();
        let mk = |op: Op, ty: TypeId, has_result: bool| Inst {
            result: if has_result { Some(n) } else { None },
            ty,
            op,
        };
        let is_fp = |m: &Module, ty: TypeId| -> bool {
            match m.ty(ty) {
                Type::Half | Type::Float | Type::Double => true,
                Type::Vector { elem, .. } => matches!(m.ty(*elem), Type::Half | Type::Float | Type::Double),
                _ => false,
            }
        };
        Ok(match r.code {
            2 => {
                let (a, ty) = self.pair(o, &mut i, n, local)?;
                let b = self.rel(o, &mut i, n)?;
                let code = Self::num(o, &mut i)?;
                let fp = is_fp(self, ty);
                let op = match (code, fp) {
                    (0, false) => BinOp::Add, (0, true) => BinOp::FAdd,
                    (1, false) => BinOp::Sub, (1, true) => BinOp::FSub,
                    (2, false) => BinOp::Mul, (2, true) => BinOp::FMul,
                    (3, _) => BinOp::UDiv,
                    (4, false) => BinOp::SDiv, (4, true) => BinOp::FDiv,
                    (5, _) => BinOp::URem,
                    (6, false) => BinOp::SRem, (6, true) => BinOp::FRem,
                    (7, _) => BinOp::Shl, (8, _) => BinOp::LShr, (9, _) => BinOp::AShr,
                    (10, _) => BinOp::And, (11, _) => BinOp::Or, (12, _) => BinOp::Xor,
                    (c, _) => return err(format!("unknown binary opcode {c}")),
                };
                mk(Op::Binop { op, a, b }, ty, true)
            }
            56 => {
                let (a, ty) = self.pair(o, &mut i, n, local)?;
                let code = Self::num(o, &mut i)?;
                if code != 0 {
                    return err(format!("unknown unary opcode {code}"));
                }
                mk(Op::FNeg(a), ty, true)
            }
            3 => {
                let (a, _) = self.pair(o, &mut i, n, local)?;
                let to = Self::num(o, &mut i)? as TypeId;
                let code = Self::num(o, &mut i)?;
                let op = match code {
                    0 => CastOp::Trunc, 1 => CastOp::ZExt, 2 => CastOp::SExt,
                    3 => CastOp::FpToUi, 4 => CastOp::FpToSi, 5 => CastOp::UiToFp, 6 => CastOp::SiToFp,
                    7 => CastOp::FpTrunc, 8 => CastOp::FpExt, 9 => CastOp::PtrToInt, 10 => CastOp::IntToPtr,
                    11 => CastOp::Bitcast, 12 => CastOp::AddrSpaceCast,
                    c => return err(format!("unknown cast opcode {c}")),
                };
                mk(Op::Cast { op, a }, to, true)
            }
            43 => {
                let _inbounds = Self::num(o, &mut i)?;
                let src_ty = Self::num(o, &mut i)? as TypeId;
                let (base, base_ty) = self.pair(o, &mut i, n, local)?;
                let mut indices = Vec::new();
                let mut idx_consts: Vec<ValueId> = Vec::new();
                while i < o.len() {
                    let (v, _) = self.pair(o, &mut i, n, local)?;
                    indices.push(v);
                    idx_consts.push(v);
                }
                // result type: walk src_ty with indices[1..]
                let addrspace = match self.ty(base_ty) {
                    Type::Ptr { addrspace, .. } => *addrspace,
                    _ => 0,
                };
                let mut cur = src_ty;
                for &ix in indices.iter().skip(1) {
                    cur = match self.ty(cur).clone() {
                        Type::Array { elem, .. } | Type::Vector { elem, .. } => elem,
                        Type::Struct { elems, .. } => {
                            let k = self.const_int(local, ix).ok_or_else(|| IrError("struct index is not a constant".into()))?;
                            *elems.get(k as usize).ok_or_else(|| IrError("struct index out of range".into()))?
                        }
                        _ => return err("GEP into a non-aggregate type"),
                    };
                }
                let res = self.ptr_to(cur, addrspace);
                mk(Op::Gep { base, indices }, res, true)
            }
            20 => {
                let (ptr, _) = self.pair(o, &mut i, n, local)?;
                let ty = Self::num(o, &mut i)? as TypeId;
                mk(Op::Load { ptr }, ty, true)
            }
            44 => {
                let (ptr, _) = self.pair(o, &mut i, n, local)?;
                let (val, _) = self.pair(o, &mut i, n, local)?;
                mk(Op::Store { ptr, val }, void, false)
            }
            19 => {
                let t = Self::num(o, &mut i)? as TypeId;
                let _opty = Self::num(o, &mut i)?;
                let _size = Self::num(o, &mut i)?;
                let flags = Self::num(o, &mut i)?;
                let elem = if flags & 0x40 != 0 {
                    t
                } else {
                    match self.ty(t) {
                        Type::Ptr { elem, .. } => *elem,
                        _ => return err("alloca type is not a pointer"),
                    }
                };
                let res = self.ptr_to(elem, 0);
                mk(Op::Alloca { elem }, res, true)
            }
            28 => {
                let (a, ty) = self.pair(o, &mut i, n, local)?;
                let b = self.rel(o, &mut i, n)?;
                let pred = Self::num(o, &mut i)? as u32;
                let fp = is_fp(self, ty);
                let i1 = self.intern(Type::Int(1));
                let res = match self.ty(ty).clone() {
                    Type::Vector { n, .. } => self.intern(Type::Vector { n, elem: i1 }),
                    _ => i1,
                };
                mk(Op::Cmp { pred, a, b, float: fp }, res, true)
            }
            29 => {
                let (a, ty) = self.pair(o, &mut i, n, local)?;
                let b = self.rel(o, &mut i, n)?;
                let (cond, _) = self.pair(o, &mut i, n, local)?;
                mk(Op::Select { cond, a, b }, ty, true)
            }
            6 => {
                let (vec, vty) = self.pair(o, &mut i, n, local)?;
                let (idx, _) = self.pair(o, &mut i, n, local)?;
                let elem = match self.ty(vty) {
                    Type::Vector { elem, .. } => *elem,
                    _ => return err("extractelement on a non-vector"),
                };
                mk(Op::ExtractElt { vec, idx }, elem, true)
            }
            7 => {
                let (vec, vty) = self.pair(o, &mut i, n, local)?;
                let elt = self.rel(o, &mut i, n)?;
                let (idx, _) = self.pair(o, &mut i, n, local)?;
                mk(Op::InsertElt { vec, elt, idx }, vty, true)
            }
            8 => {
                let (a, aty) = self.pair(o, &mut i, n, local)?;
                let b = self.rel(o, &mut i, n)?;
                let (mask, mty) = self.pair(o, &mut i, n, local)?;
                let elem = match self.ty(aty) {
                    Type::Vector { elem, .. } => *elem,
                    _ => return err("shufflevector on a non-vector"),
                };
                let len = match self.ty(mty) {
                    Type::Vector { n, .. } => *n,
                    _ => return err("shufflevector mask is not a vector"),
                };
                let res = self.intern(Type::Vector { n: len, elem });
                mk(Op::Shuffle { a, b, mask }, res, true)
            }
            26 => {
                let (agg, aty) = self.pair(o, &mut i, n, local)?;
                let idx: Vec<u32> = o[i..].iter().map(|&v| v as u32).collect();
                let mut cur = aty;
                for &k in &idx {
                    cur = self.aggregate_elem(cur, k)?;
                }
                mk(Op::ExtractVal { agg, idx }, cur, true)
            }
            27 => {
                let (agg, aty) = self.pair(o, &mut i, n, local)?;
                let (val, _) = self.pair(o, &mut i, n, local)?;
                let idx: Vec<u32> = o[i..].iter().map(|&v| v as u32).collect();
                mk(Op::InsertVal { agg, val, idx }, aty, true)
            }
            34 => {
                let _attrs = Self::num(o, &mut i)?;
                let cc = Self::num(o, &mut i)?;
                if cc & (1 << 17) != 0 {
                    let _fmf = Self::num(o, &mut i)?;
                }
                let explicit = cc & (1 << 15) != 0;
                let fnty = if explicit { Some(Self::num(o, &mut i)? as TypeId) } else { None };
                let (callee, cty) = self.pair(o, &mut i, n, local)?;
                let fnty = match fnty {
                    Some(t) => t,
                    None => match self.ty(cty) {
                        Type::Ptr { elem, .. } => *elem,
                        _ => return err("call target is not a function pointer"),
                    },
                };
                let (params, ret, vararg) = match self.ty(fnty) {
                    Type::Func { params, ret, vararg } => (params.clone(), *ret, *vararg),
                    _ => return err("call without a function type"),
                };
                let mut args = Vec::new();
                for _ in &params {
                    args.push(self.rel(o, &mut i, n)?);
                }
                if vararg {
                    while i < o.len() {
                        let (v, _) = self.pair(o, &mut i, n, local)?;
                        args.push(v);
                    }
                }
                let has = !matches!(self.ty(ret), Type::Void);
                mk(Op::Call { callee, args }, ret, has)
            }
            10 => {
                if o.is_empty() {
                    mk(Op::Ret(None), void, false)
                } else {
                    let (v, _) = self.pair(o, &mut i, n, local)?;
                    mk(Op::Ret(Some(v)), void, false)
                }
            }
            11 => {
                if o.len() == 1 {
                    mk(Op::Br(o[0] as u32), void, false)
                } else {
                    let t = Self::num(o, &mut i)? as u32;
                    let f = Self::num(o, &mut i)? as u32;
                    let cond = self.rel(o, &mut i, n)?;
                    mk(Op::CondBr { cond, t, f }, void, false)
                }
            }
            15 => mk(Op::Unreachable, void, false),
            16 => {
                let ty = Self::num(o, &mut i)? as TypeId;
                let mut incoming = Vec::new();
                while i + 1 < o.len() {
                    let v = signed_vbr(o[i]);
                    let bb = o[i + 1] as u32;
                    i += 2;
                    incoming.push(((n as i64 - v) as ValueId, bb));
                }
                mk(Op::Phi(incoming), ty, true)
            }
            c => return err(format!("unsupported instruction record {c}")),
        })
    }

    fn aggregate_elem(&self, ty: TypeId, k: u32) -> Result<TypeId> {
        match self.ty(ty) {
            Type::Struct { elems, .. } => elems.get(k as usize).copied().ok_or_else(|| IrError("struct index out of range".into())),
            Type::Array { elem, .. } | Type::Vector { elem, .. } => Ok(*elem),
            _ => err("extractvalue on a non-aggregate"),
        }
    }

    /// Value of a constant integer (or zero constant) operand, if it is one.
    pub fn int_const(&self, f: &Function, id: ValueId) -> Option<i64> {
        self.const_int(&f.values, id)
    }

    fn const_int(&self, local: &[Value], id: ValueId) -> Option<i64> {
        let g = self.values.len() as u32;
        let v = if id < g { self.values.get(id as usize) } else { local.get((id - g) as usize) }?;
        match &v.kind {
            ValueKind::Const(Const::Int(i)) => Some(*i),
            ValueKind::Const(Const::Null) => Some(0),
            _ => None,
        }
    }

    // ------------------------------------------------------ metadata views

    fn md_atoms(&self, id: usize, out: &mut Vec<Atom>) {
        match self.metadata.get(id) {
            Some(Md::Str(s)) => out.push(Atom::Str(s.clone())),
            Some(Md::Value { val, .. }) => match self.values.get(*val as usize).map(|v| &v.kind) {
                Some(ValueKind::Const(Const::Int(i))) => out.push(Atom::Int(*i)),
                Some(ValueKind::Const(Const::Null)) => out.push(Atom::Int(0)),
                Some(ValueKind::Function(f)) => out.push(Atom::Func(*f)),
                _ => out.push(Atom::Other),
            },
            Some(Md::Node(_)) => out.push(Atom::Node(id)),
            _ => out.push(Atom::Other),
        }
    }

    fn node_ops(&self, id: usize) -> Vec<usize> {
        match self.metadata.get(id) {
            Some(Md::Node(ops)) => ops.iter().flatten().copied().collect(),
            _ => Vec::new(),
        }
    }

    /// Entry points described by the `air.vertex`, `air.fragment` and
    /// `air.kernel` metadata.
    pub fn entry_points(&self) -> Vec<EntryPoint> {
        let mut out = Vec::new();
        for (name, nodes) in &self.named_md {
            let stage = match name.as_str() {
                "air.vertex" => Stage::Vertex,
                "air.fragment" => Stage::Fragment,
                "air.kernel" => Stage::Kernel,
                _ => continue,
            };
            for &n in nodes {
                let ops = self.node_ops(n);
                if ops.len() < 3 {
                    continue;
                }
                let mut head = Vec::new();
                self.md_atoms(ops[0], &mut head);
                let Some(Atom::Func(fidx)) = head.first().cloned() else { continue };
                let items = |list: usize| -> Vec<IoItem> {
                    self.node_ops(list)
                        .into_iter()
                        .map(|it| {
                            let mut atoms = Vec::new();
                            for op in self.node_ops(it) {
                                self.md_atoms(op, &mut atoms);
                            }
                            IoItem { atoms }
                        })
                        .collect()
                };
                out.push(EntryPoint {
                    stage,
                    function: fidx,
                    name: self.functions[fidx].name.clone(),
                    outputs: items(ops[1]),
                    inputs: items(ops[2]),
                });
            }
        }
        out
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Atom {
    Str(String),
    Int(i64),
    Func(usize),
    Node(usize),
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    Vertex,
    Fragment,
    Kernel,
}

/// One line of the entry point's interface metadata.
#[derive(Debug, Clone)]
pub struct IoItem {
    pub atoms: Vec<Atom>,
}

impl IoItem {
    pub fn strings(&self) -> impl Iterator<Item = &str> {
        self.atoms.iter().filter_map(|a| if let Atom::Str(s) = a { Some(s.as_str()) } else { None })
    }
    /// The "air.xxx" word that says what this item is.
    pub fn kind(&self) -> Option<&str> {
        self.strings().find(|s| s.starts_with("air.") && !matches!(*s, "air.arg_type_name" | "air.arg_name"))
    }
    pub fn has(&self, key: &str) -> bool {
        self.strings().any(|s| s == key)
    }
    /// The string that follows `key`, e.g. the value after "air.arg_name".
    pub fn after(&self, key: &str) -> Option<&str> {
        let mut it = self.atoms.iter();
        while let Some(a) = it.next() {
            if matches!(a, Atom::Str(s) if s == key) {
                if let Some(Atom::Str(v)) = it.next() {
                    return Some(v.as_str());
                }
            }
        }
        None
    }
    /// The number that directly follows `key`, e.g. the slot after "air.location_index".
    pub fn int_after(&self, key: &str) -> Option<i64> {
        let mut it = self.atoms.iter();
        while let Some(a) = it.next() {
            if matches!(a, Atom::Str(s) if s == key) {
                if let Some(Atom::Int(v)) = it.next() {
                    return Some(*v);
                }
            }
        }
        None
    }
    /// The first plain number (the argument index for inputs).
    pub fn first_int(&self) -> Option<i64> {
        self.atoms.iter().find_map(|a| if let Atom::Int(i) = a { Some(*i) } else { None })
    }
    pub fn ints(&self) -> Vec<i64> {
        self.atoms.iter().filter_map(|a| if let Atom::Int(i) = a { Some(*i) } else { None }).collect()
    }
}

#[derive(Debug, Clone)]
pub struct EntryPoint {
    pub stage: Stage,
    pub function: usize,
    pub name: String,
    pub outputs: Vec<IoItem>,
    pub inputs: Vec<IoItem>,
}
