//! A small SPIR-V module builder (binary output, no dependencies).

use std::collections::HashMap;

// Opcodes
pub const OP_UNDEF: u16 = 1;
pub const OP_NAME: u16 = 5;
pub const OP_EXTENSION: u16 = 10;
pub const OP_EXT_INST: u16 = 12;
pub const OP_EXT_INST_IMPORT: u16 = 11;
pub const OP_MEMORY_MODEL: u16 = 14;
pub const OP_ENTRY_POINT: u16 = 15;
pub const OP_EXECUTION_MODE: u16 = 16;
pub const OP_CAPABILITY: u16 = 17;
pub const OP_TYPE_VOID: u16 = 19;
pub const OP_TYPE_BOOL: u16 = 20;
pub const OP_TYPE_INT: u16 = 21;
pub const OP_TYPE_FLOAT: u16 = 22;
pub const OP_TYPE_VECTOR: u16 = 23;
pub const OP_TYPE_ARRAY: u16 = 28;
pub const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
pub const OP_TYPE_STRUCT: u16 = 30;
pub const OP_TYPE_POINTER: u16 = 32;
pub const OP_TYPE_FUNCTION: u16 = 33;
pub const OP_CONSTANT_TRUE: u16 = 41;
pub const OP_CONSTANT_FALSE: u16 = 42;
pub const OP_CONSTANT: u16 = 43;
pub const OP_CONSTANT_COMPOSITE: u16 = 44;
pub const OP_CONSTANT_NULL: u16 = 46;
pub const OP_FUNCTION: u16 = 54;
pub const OP_FUNCTION_END: u16 = 56;
pub const OP_VARIABLE: u16 = 59;
pub const OP_LOAD: u16 = 61;
pub const OP_STORE: u16 = 62;
pub const OP_ACCESS_CHAIN: u16 = 65;
pub const OP_DECORATE: u16 = 71;
pub const OP_MEMBER_DECORATE: u16 = 72;
pub const OP_SPEC_CONSTANT: u16 = 50;
pub const OP_SPEC_CONSTANT_COMPOSITE: u16 = 51;
pub const OP_VECTOR_EXTRACT_DYNAMIC: u16 = 77;
pub const OP_VECTOR_INSERT_DYNAMIC: u16 = 78;
pub const OP_VECTOR_SHUFFLE: u16 = 79;
pub const OP_COMPOSITE_EXTRACT: u16 = 81;
pub const OP_COMPOSITE_INSERT: u16 = 82;
pub const OP_CONVERT_F_TO_U: u16 = 109;
pub const OP_CONVERT_F_TO_S: u16 = 110;
pub const OP_CONVERT_S_TO_F: u16 = 111;
pub const OP_CONVERT_U_TO_F: u16 = 112;
pub const OP_U_CONVERT: u16 = 113;
pub const OP_S_CONVERT: u16 = 114;
pub const OP_F_CONVERT: u16 = 115;
pub const OP_BITCAST: u16 = 124;
pub const OP_F_NEGATE: u16 = 127;
pub const OP_I_ADD: u16 = 128;
pub const OP_F_ADD: u16 = 129;
pub const OP_I_SUB: u16 = 130;
pub const OP_F_SUB: u16 = 131;
pub const OP_I_MUL: u16 = 132;
pub const OP_F_MUL: u16 = 133;
pub const OP_U_DIV: u16 = 134;
pub const OP_S_DIV: u16 = 135;
pub const OP_F_DIV: u16 = 136;
pub const OP_U_MOD: u16 = 137;
pub const OP_S_REM: u16 = 138;
pub const OP_F_REM: u16 = 140;
pub const OP_DOT: u16 = 148;
pub const OP_ORDERED: u16 = 162;
pub const OP_UNORDERED: u16 = 163;
pub const OP_LOGICAL_NOT_EQUAL: u16 = 165;
pub const OP_LOGICAL_OR: u16 = 166;
pub const OP_LOGICAL_AND: u16 = 167;
pub const OP_SELECT: u16 = 169;
pub const OP_I_EQUAL: u16 = 170;
pub const OP_I_NOT_EQUAL: u16 = 171;
pub const OP_U_GREATER_THAN: u16 = 172;
pub const OP_S_GREATER_THAN: u16 = 173;
pub const OP_U_GREATER_THAN_EQUAL: u16 = 174;
pub const OP_S_GREATER_THAN_EQUAL: u16 = 175;
pub const OP_U_LESS_THAN: u16 = 176;
pub const OP_S_LESS_THAN: u16 = 177;
pub const OP_U_LESS_THAN_EQUAL: u16 = 178;
pub const OP_S_LESS_THAN_EQUAL: u16 = 179;
pub const OP_F_ORD_EQUAL: u16 = 180;
pub const OP_F_UNORD_EQUAL: u16 = 181;
pub const OP_F_ORD_NOT_EQUAL: u16 = 182;
pub const OP_F_UNORD_NOT_EQUAL: u16 = 183;
pub const OP_F_ORD_LESS_THAN: u16 = 184;
pub const OP_F_UNORD_LESS_THAN: u16 = 185;
pub const OP_F_ORD_GREATER_THAN: u16 = 186;
pub const OP_F_UNORD_GREATER_THAN: u16 = 187;
pub const OP_F_ORD_LESS_THAN_EQUAL: u16 = 188;
pub const OP_F_UNORD_LESS_THAN_EQUAL: u16 = 189;
pub const OP_F_ORD_GREATER_THAN_EQUAL: u16 = 190;
pub const OP_F_UNORD_GREATER_THAN_EQUAL: u16 = 191;
pub const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
pub const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
pub const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
pub const OP_BITWISE_OR: u16 = 197;
pub const OP_BITWISE_XOR: u16 = 198;
pub const OP_BITWISE_AND: u16 = 199;
pub const OP_TYPE_IMAGE: u16 = 25;
pub const OP_TYPE_SAMPLER: u16 = 26;
pub const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
pub const OP_COMPOSITE_CONSTRUCT: u16 = 80;
pub const OP_SAMPLED_IMAGE: u16 = 86;
pub const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
pub const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
pub const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
pub const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
pub const OP_IMAGE_FETCH: u16 = 95;
pub const OP_IMAGE_GATHER: u16 = 96;
pub const OP_IMAGE_DREF_GATHER: u16 = 97;
pub const OP_IMAGE_WRITE: u16 = 99;
pub const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
pub const OP_IMAGE_QUERY_SIZE: u16 = 104;
pub const OP_DPDX: u16 = 207;
pub const OP_DPDY: u16 = 208;
pub const SC_UNIFORM_CONSTANT: u32 = 0;
pub const CAP_IMAGE_QUERY: u32 = 50;
pub const CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT: u32 = 56;
pub const BI_NUM_SUBGROUPS: u32 = 38;
pub const BI_SUBGROUP_ID: u32 = 40;
pub const BI_SUBGROUP_SIZE: u32 = 36;
pub const BI_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
pub const CAP_GROUP_NON_UNIFORM: u32 = 61;
pub const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
pub const CAP_GROUP_NON_UNIFORM_ARITHMETIC: u32 = 63;
pub const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
pub const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
pub const CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE: u32 = 66;
pub const OP_GROUP_NON_UNIFORM_ALL: u16 = 334;
pub const OP_GROUP_NON_UNIFORM_ANY: u16 = 335;
pub const OP_GROUP_NON_UNIFORM_BROADCAST_FIRST: u16 = 338;
pub const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
pub const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
pub const OP_GROUP_NON_UNIFORM_SHUFFLE_UP: u16 = 347;
pub const OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN: u16 = 348;
pub const OP_GROUP_NON_UNIFORM_I_ADD: u16 = 349;
pub const OP_GROUP_NON_UNIFORM_F_ADD: u16 = 350;
pub const OP_GROUP_NON_UNIFORM_S_MIN: u16 = 353;
pub const OP_GROUP_NON_UNIFORM_U_MIN: u16 = 354;
pub const OP_GROUP_NON_UNIFORM_F_MIN: u16 = 355;
pub const OP_GROUP_NON_UNIFORM_S_MAX: u16 = 356;
pub const OP_GROUP_NON_UNIFORM_U_MAX: u16 = 357;
pub const OP_GROUP_NON_UNIFORM_F_MAX: u16 = 358;
pub const BI_PRIMITIVE_ID: u32 = 7;
pub const BI_FRAG_DEPTH: u32 = 22;
pub const MODE_DEPTH_REPLACING: u32 = 12;
pub const MODE_DEPTH_GREATER: u32 = 14;
pub const MODE_DEPTH_LESS: u32 = 15;
pub const CAP_GEOMETRY: u32 = 2;
pub const OP_KILL: u16 = 252;
pub const OP_CONTROL_BARRIER: u16 = 224;
pub const OP_ATOMIC_LOAD: u16 = 227;
pub const OP_ATOMIC_STORE: u16 = 228;
pub const OP_ATOMIC_EXCHANGE: u16 = 229;
pub const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
pub const OP_ATOMIC_I_ADD: u16 = 234;
pub const OP_ATOMIC_I_SUB: u16 = 235;
pub const OP_ATOMIC_S_MIN: u16 = 236;
pub const OP_ATOMIC_U_MIN: u16 = 237;
pub const OP_ATOMIC_S_MAX: u16 = 238;
pub const OP_ATOMIC_U_MAX: u16 = 239;
pub const OP_ATOMIC_AND: u16 = 240;
pub const OP_ATOMIC_OR: u16 = 241;
pub const OP_ATOMIC_XOR: u16 = 242;
pub const OP_PHI: u16 = 245;
pub const OP_LOOP_MERGE: u16 = 246;
pub const OP_SELECTION_MERGE: u16 = 247;
pub const OP_LABEL: u16 = 248;
pub const OP_BRANCH: u16 = 249;
pub const OP_BRANCH_CONDITIONAL: u16 = 250;
pub const OP_UNREACHABLE: u16 = 255;
pub const OP_RETURN: u16 = 253;

// Capabilities
pub const CAP_SHADER: u32 = 1;
pub const CAP_FLOAT16: u32 = 9;
pub const CAP_FLOAT64: u32 = 10;
pub const CAP_INT64: u32 = 11;
pub const CAP_INT16: u32 = 22;
pub const CAP_INT8: u32 = 39;

// Storage classes
pub const SC_INPUT: u32 = 1;
pub const SC_OUTPUT: u32 = 3;
pub const SC_STORAGE_BUFFER: u32 = 12;
pub const SC_WORKGROUP: u32 = 4;
pub const SC_FUNCTION: u32 = 7;

// Decorations
pub const DEC_SPEC_ID: u32 = 1;
pub const DEC_BLOCK: u32 = 2;
pub const DEC_ARRAY_STRIDE: u32 = 6;
pub const DEC_BUILTIN: u32 = 11;
pub const DEC_NO_PERSPECTIVE: u32 = 13;
pub const DEC_FLAT: u32 = 14;
pub const DEC_CENTROID: u32 = 16;
pub const DEC_SAMPLE: u32 = 17;
pub const DEC_LOCATION: u32 = 30;
pub const DEC_BINDING: u32 = 33;
pub const DEC_DESCRIPTOR_SET: u32 = 34;
pub const DEC_OFFSET: u32 = 35;
pub const DEC_NON_WRITABLE: u32 = 24;
pub const DEC_NON_READABLE: u32 = 25;

// Built-ins
pub const BI_POSITION: u32 = 0;
pub const BI_POINT_SIZE: u32 = 1;
pub const BI_FRAG_COORD: u32 = 15;
pub const BI_POINT_COORD: u32 = 16;
pub const BI_FRONT_FACING: u32 = 17;
pub const BI_NUM_WORKGROUPS: u32 = 24;
pub const BI_WORKGROUP_SIZE: u32 = 25;
pub const BI_WORKGROUP_ID: u32 = 26;
pub const BI_LOCAL_INVOCATION_ID: u32 = 27;
pub const BI_GLOBAL_INVOCATION_ID: u32 = 28;
pub const BI_LOCAL_INVOCATION_INDEX: u32 = 29;
pub const BI_VERTEX_INDEX: u32 = 42;
pub const BI_INSTANCE_INDEX: u32 = 43;

pub const EXEC_VERTEX: u32 = 0;
pub const EXEC_FRAGMENT: u32 = 4;
pub const EXEC_GLCOMPUTE: u32 = 5;
pub const MODE_ORIGIN_UPPER_LEFT: u32 = 7;

pub fn enc(op: u16, words: &[u32]) -> Vec<u32> {
    let mut v = Vec::with_capacity(words.len() + 1);
    v.push(((words.len() as u32 + 1) << 16) | op as u32);
    v.extend_from_slice(words);
    v
}

pub fn string_words(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    bytes.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

#[derive(Default)]
pub struct Builder {
    /// SPIR-V version word to write (0 means 1.0); subgroup operations need 1.3
    pub version: u32,
    next: u32,
    caps: Vec<u32>,
    exts: Vec<String>,
    ext_imports: Vec<Vec<u32>>,
    entry_points: Vec<Vec<u32>>,
    exec_modes: Vec<Vec<u32>>,
    names: Vec<Vec<u32>>,
    annotations: Vec<Vec<u32>>,
    globals: Vec<Vec<u32>>,
    dedup: HashMap<Vec<u32>, u32>,
    functions: Vec<Vec<u32>>,
}

impl Builder {
    pub fn new() -> Self {
        Builder { next: 1, ..Default::default() }
    }

    pub fn id(&mut self) -> u32 {
        let i = self.next;
        self.next += 1;
        i
    }

    pub fn capability(&mut self, c: u32) {
        if !self.caps.contains(&c) {
            self.caps.push(c);
        }
    }

    pub fn extension(&mut self, name: &str) {
        if !self.exts.iter().any(|e| e == name) {
            self.exts.push(name.to_string());
        }
    }

    /// A type declaration that never shares its id (for types we decorate).
    pub fn type_decl_unique(&mut self, op: u16, operands: &[u32]) -> u32 {
        let id = self.id();
        let mut w = vec![id];
        w.extend_from_slice(operands);
        self.globals.push(enc(op, &w));
        id
    }

    /// A constant that never shares its id (for specialization constants).
    pub fn constant_unique(&mut self, op: u16, ty: u32, operands: &[u32]) -> u32 {
        let id = self.id();
        let mut w = vec![ty, id];
        w.extend_from_slice(operands);
        self.globals.push(enc(op, &w));
        id
    }

    pub fn member_decorate(&mut self, st: u32, member: u32, decoration: u32, extra: &[u32]) {
        let mut w = vec![st, member, decoration];
        w.extend_from_slice(extra);
        self.annotations.push(enc(OP_MEMBER_DECORATE, &w));
    }

    pub fn ext_import(&mut self, name: &str) -> u32 {
        let id = self.id();
        let mut w = vec![id];
        w.extend(string_words(name));
        self.ext_imports.push(enc(OP_EXT_INST_IMPORT, &w));
        id
    }

    /// A type declaration (no result type). Equal declarations share an id.
    pub fn type_decl(&mut self, op: u16, operands: &[u32]) -> u32 {
        let mut key = vec![op as u32, 0];
        key.extend_from_slice(operands);
        if let Some(&id) = self.dedup.get(&key) {
            return id;
        }
        let id = self.id();
        let mut w = vec![id];
        w.extend_from_slice(operands);
        self.globals.push(enc(op, &w));
        self.dedup.insert(key, id);
        id
    }

    /// A constant or undef with a result type. Equal ones share an id.
    pub fn constant(&mut self, op: u16, ty: u32, operands: &[u32]) -> u32 {
        let mut key = vec![op as u32, 1, ty];
        key.extend_from_slice(operands);
        if let Some(&id) = self.dedup.get(&key) {
            return id;
        }
        let id = self.id();
        let mut w = vec![ty, id];
        w.extend_from_slice(operands);
        self.globals.push(enc(op, &w));
        self.dedup.insert(key, id);
        id
    }

    pub fn global_variable(&mut self, ptr_ty: u32, storage: u32) -> u32 {
        let id = self.id();
        self.globals.push(enc(OP_VARIABLE, &[ptr_ty, id, storage]));
        id
    }

    pub fn decorate(&mut self, target: u32, decoration: u32, extra: &[u32]) {
        let mut w = vec![target, decoration];
        w.extend_from_slice(extra);
        self.annotations.push(enc(OP_DECORATE, &w));
    }

    pub fn name(&mut self, target: u32, name: &str) {
        let mut w = vec![target];
        w.extend(string_words(name));
        self.names.push(enc(OP_NAME, &w));
    }

    pub fn entry_point(&mut self, model: u32, func: u32, name: &str, interface: &[u32]) {
        let mut w = vec![model, func];
        w.extend(string_words(name));
        w.extend_from_slice(interface);
        self.entry_points.push(enc(OP_ENTRY_POINT, &w));
    }

    pub fn execution_mode(&mut self, func: u32, mode: u32, extra: &[u32]) {
        let mut w = vec![func, mode];
        w.extend_from_slice(extra);
        self.exec_modes.push(enc(OP_EXECUTION_MODE, &w));
    }

    pub fn function_words(&mut self, words: Vec<u32>) {
        self.functions.push(words);
    }

    pub fn finish(self) -> Vec<u32> {
        let mut out = vec![0x0723_0203, if self.version == 0 { 0x0001_0000 } else { self.version }, 0, self.next, 0];
        for c in &self.caps {
            out.extend(enc(OP_CAPABILITY, &[*c]));
        }
        for e in &self.exts {
            out.extend(enc(OP_EXTENSION, &string_words(e)));
        }
        for e in &self.ext_imports {
            out.extend(e);
        }
        out.extend(enc(OP_MEMORY_MODEL, &[0, 1])); // Logical, GLSL450
        for s in [&self.entry_points, &self.exec_modes, &self.names, &self.annotations, &self.globals, &self.functions] {
            for i in s.iter() {
                out.extend(i);
            }
        }
        out
    }
}

pub fn to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}
