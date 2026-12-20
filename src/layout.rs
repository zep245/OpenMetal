//! Memory layout of LLVM types, the way Metal lays out buffer data.
//!
//! Rules (checked against the sizes Apple's compiler reports in the shader
//! metadata): scalars are aligned to their size, a vector is aligned to its
//! size rounded up to a power of two (so a 3-element float vector takes 16
//! bytes), arrays pack their elements, and structs place each member at the
//! next multiple of its alignment.

use crate::ir::{Module, Type, TypeId};

fn round_up(x: u64, a: u64) -> Option<u64> {
    if a == 0 {
        return None;
    }
    x.checked_add(a - 1).map(|v| v / a * a)
}

/// (size, alignment) in bytes. `size` includes the padding at the end.
pub fn layout_of(m: &Module, ty: TypeId) -> Option<(u64, u64)> {
    layout_depth(m, ty, 0)
}

pub fn size_of(m: &Module, ty: TypeId) -> Option<u64> {
    layout_of(m, ty).map(|l| l.0)
}

pub fn align_of(m: &Module, ty: TypeId) -> Option<u64> {
    layout_of(m, ty).map(|l| l.1)
}

pub fn scalar_size(m: &Module, ty: TypeId) -> Option<u64> {
    match m.ty(ty) {
        Type::Int(w) if (1..=64).contains(w) => Some(((*w as u64) + 7) / 8),
        Type::Half => Some(2),
        Type::Float => Some(4),
        Type::Double => Some(8),
        _ => None,
    }
}

fn layout_depth(m: &Module, ty: TypeId, depth: u32) -> Option<(u64, u64)> {
    if depth > 16 {
        return None;
    }
    match m.ty(ty) {
        Type::Vector { n, elem } => {
            let store = (*n as u64).checked_mul(scalar_size(m, *elem)?)?;
            let align = store.checked_next_power_of_two()?;
            Some((round_up(store, align)?, align))
        }
        Type::Array { n, elem } => {
            let (s, a) = layout_depth(m, *elem, depth + 1)?;
            Some((n.checked_mul(s)?, a))
        }
        Type::Struct { elems, packed, .. } => {
            let offsets = offsets_depth(m, elems, *packed, depth)?;
            let mut align = 1;
            let mut end = 0;
            for (e, off) in elems.iter().zip(&offsets) {
                let (s, a) = layout_depth(m, *e, depth + 1)?;
                if !*packed {
                    align = align.max(a);
                }
                end = off.checked_add(s)?;
            }
            Some((round_up(end, align)?, align))
        }
        Type::Ptr { .. } => Some((8, 8)),
        _ => {
            let s = scalar_size(m, ty)?;
            Some((s, s))
        }
    }
}

fn offsets_depth(m: &Module, elems: &[TypeId], packed: bool, depth: u32) -> Option<Vec<u64>> {
    let mut out = Vec::with_capacity(elems.len());
    let mut cur = 0u64;
    for e in elems {
        let (s, a) = layout_depth(m, *e, depth + 1)?;
        let off = if packed { cur } else { round_up(cur, a)? };
        out.push(off);
        cur = off.checked_add(s)?;
    }
    Some(out)
}

/// Byte offset of every member of a struct.
pub fn struct_offsets(m: &Module, elems: &[TypeId], packed: bool) -> Option<Vec<u64>> {
    offsets_depth(m, elems, packed, 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metallib::Library;

    #[test]
    fn matches_what_apple_reports() {
        // 05_buffers: struct Uniforms { float4x4 mvp; float4 tint; }
        // Apple says: size 80, alignment 16, members at 0 and 64.
        let data = include_bytes!("../tests/data/samples/05_buffers.metallib");
        let lib = Library::parse(data).unwrap();
        let m = Module::from_bitcode(lib.bitcode(&lib.functions[0]).unwrap()).unwrap();
        let (_, _, uniforms) = m
            .types
            .iter()
            .enumerate()
            .find_map(|(i, t)| match t {
                Type::Struct { name: Some(n), elems, packed } if n == "struct.Uniforms" => Some((i, elems.clone(), (i as TypeId, elems.clone(), *packed))),
                _ => None,
            })
            .map(|(i, e, u)| (i, e, u))
            .unwrap();
        let (id, elems, packed) = uniforms;
        assert_eq!(layout_of(&m, id), Some((80, 16)));
        assert_eq!(struct_offsets(&m, &elems, packed), Some(vec![0, 64]));
    }

    #[test]
    fn vector_rules() {
        let data = include_bytes!("../tests/data/samples/02_stage_in.metallib");
        let lib = Library::parse(data).unwrap();
        let mut m = Module::from_bitcode(lib.bitcode(&lib.functions[0]).unwrap()).unwrap();
        let f = m.intern(Type::Float);
        let v2 = m.intern(Type::Vector { n: 2, elem: f });
        let v3 = m.intern(Type::Vector { n: 3, elem: f });
        let v4 = m.intern(Type::Vector { n: 4, elem: f });
        assert_eq!(layout_of(&m, f), Some((4, 4)));
        assert_eq!(layout_of(&m, v2), Some((8, 8)));
        assert_eq!(layout_of(&m, v3), Some((16, 16)));
        assert_eq!(layout_of(&m, v4), Some((16, 16)));
    }
}
