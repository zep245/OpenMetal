//! Parser for the `.metallib` container.
//!
//! Layout (all numbers little endian), as seen in real files:
//!
//! ```text
//! 0x00  "MTLB"
//! 0x04  u16 platform (0x8001 on macOS files we saw)
//! 0x06  u16, 0x08 u16  version numbers (2, 9 in our file)
//! 0x0A  6 bytes        not understood yet, kept raw
//! 0x10  u64 file size
//! 0x18  4 x (u64 offset, u64 size): function list, public metadata,
//!                                   private metadata, bitcode
//! at function list offset:
//!       u32 count, then per function:
//!       u32 entry size (counts itself), then tags until "ENDT".
//!       Tag = 4 letters + u16 length + data.
//!       NAME text, TYPE u8, HASH 32 bytes, MDSZ u64 (module size),
//!       OFFT 3 x u64 (public, private, bitcode offsets), VERS 4 x u16.
//! ```
//! Each function's code is an LLVM bitcode module ("AIR") inside the
//! bitcode section, usually wrapped with the 0x0B17C0DE wrapper header.

use std::fmt;

#[derive(Debug)]
pub enum Error {
    BadMagic,
    OutOfRange(&'static str),
    Invalid(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::BadMagic => write!(f, "not a metallib file (missing MTLB magic)"),
            Error::OutOfRange(what) => write!(f, "file is truncated or damaged ({what})"),
            Error::Invalid(msg) => write!(f, "invalid metallib: {msg}"),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FunctionType {
    Vertex,
    Fragment,
    Kernel,
    Other(u8),
}

impl FunctionType {
    fn from_u8(v: u8) -> Self {
        match v {
            0 => FunctionType::Vertex,
            1 => FunctionType::Fragment,
            2 => FunctionType::Kernel,
            n => FunctionType::Other(n),
        }
    }
}

impl fmt::Display for FunctionType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FunctionType::Vertex => write!(f, "vertex"),
            FunctionType::Fragment => write!(f, "fragment"),
            FunctionType::Kernel => write!(f, "kernel"),
            FunctionType::Other(n) => write!(f, "type-{n}"),
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Section {
    pub offset: u64,
    pub size: u64,
}

#[derive(Debug, Clone)]
pub struct Header {
    pub platform: u16,
    pub version: (u16, u16),
    pub unknown_0a: [u8; 6],
    pub file_size: u64,
    pub functions: Section,
    pub public_metadata: Section,
    pub private_metadata: Section,
    pub bitcode: Section,
}

#[derive(Debug, Clone)]
pub struct Function {
    pub name: String,
    pub kind: FunctionType,
    pub hash: Option<[u8; 32]>,
    /// Size of this function's module inside the bitcode section.
    pub module_size: u64,
    /// Offsets (public metadata, private metadata, bitcode).
    pub offsets: [u64; 3],
    pub air_version: (u16, u16),
    pub language_version: (u16, u16),
    /// Tags we do not understand yet: (tag, data).
    pub other_tags: Vec<([u8; 4], Vec<u8>)>,
}

pub struct Library<'a> {
    data: &'a [u8],
    pub header: Header,
    pub functions: Vec<Function>,
}

fn rd<'b>(d: &'b [u8], off: u64, len: u64, what: &'static str) -> Result<&'b [u8]> {
    let end = off.checked_add(len).ok_or(Error::OutOfRange(what))?;
    let (o, e) = (usize::try_from(off), usize::try_from(end));
    match (o, e) {
        (Ok(o), Ok(e)) => d.get(o..e).ok_or(Error::OutOfRange(what)),
        _ => Err(Error::OutOfRange(what)),
    }
}

fn u16le(d: &[u8], off: u64, what: &'static str) -> Result<u16> {
    Ok(u16::from_le_bytes(rd(d, off, 2, what)?.try_into().unwrap()))
}
fn u32le(d: &[u8], off: u64, what: &'static str) -> Result<u32> {
    Ok(u32::from_le_bytes(rd(d, off, 4, what)?.try_into().unwrap()))
}
fn u64le(d: &[u8], off: u64, what: &'static str) -> Result<u64> {
    Ok(u64::from_le_bytes(rd(d, off, 8, what)?.try_into().unwrap()))
}
fn section(d: &[u8], off: u64, what: &'static str) -> Result<Section> {
    Ok(Section { offset: u64le(d, off, what)?, size: u64le(d, off + 8, what)? })
}

const HEADER_SIZE: u64 = 0x58;

impl<'a> Library<'a> {
    pub fn parse(data: &'a [u8]) -> Result<Self> {
        if data.len() < 4 || &data[0..4] != b"MTLB" {
            return Err(Error::BadMagic);
        }
        let h = rd(data, 0, HEADER_SIZE, "header")?;
        let header = Header {
            platform: u16le(h, 4, "header")?,
            version: (u16le(h, 6, "header")?, u16le(h, 8, "header")?),
            unknown_0a: h[0x0a..0x10].try_into().unwrap(),
            file_size: u64le(h, 0x10, "header")?,
            functions: section(h, 0x18, "header")?,
            public_metadata: section(h, 0x28, "header")?,
            private_metadata: section(h, 0x38, "header")?,
            bitcode: section(h, 0x48, "header")?,
        };
        if header.file_size > data.len() as u64 {
            return Err(Error::OutOfRange("file is shorter than its header says"));
        }
        // The bitcode section must be inside the file.
        rd(data, header.bitcode.offset, header.bitcode.size, "bitcode section")?;

        let list = header.functions.offset;
        let count = u32le(data, list, "function count")?;
        if count > 65_536 {
            return Err(Error::Invalid(format!("too many functions ({count})")));
        }
        let mut functions = Vec::with_capacity(count as usize);
        let mut pos = list + 4;
        for _ in 0..count {
            let (f, next) = parse_function(data, pos)?;
            functions.push(f);
            pos = next;
        }
        Ok(Library { data, header, functions })
    }

    /// The function's module bytes exactly as stored (usually wrapped).
    pub fn module_bytes(&self, f: &Function) -> Result<&'a [u8]> {
        let b = self.header.bitcode;
        let rel_end = f.offsets[2]
            .checked_add(f.module_size)
            .ok_or(Error::OutOfRange("module range"))?;
        if rel_end > b.size {
            return Err(Error::OutOfRange("module is outside the bitcode section"));
        }
        let off = b.offset.checked_add(f.offsets[2]).ok_or(Error::OutOfRange("module range"))?;
        rd(self.data, off, f.module_size, "module")
    }

    /// Plain LLVM bitcode ("BC" C0 DE), wrapper removed.
    pub fn bitcode(&self, f: &Function) -> Result<&'a [u8]> {
        unwrap_bitcode(self.module_bytes(f)?)
    }
}

fn parse_function(d: &[u8], start: u64) -> Result<(Function, u64)> {
    let entry_size = u32le(d, start, "function entry")? as u64;
    if entry_size < 8 {
        return Err(Error::Invalid("function entry too small".into()));
    }
    let end = start + entry_size;
    if end > d.len() as u64 {
        return Err(Error::OutOfRange("function entry"));
    }
    let mut f = Function {
        name: String::new(),
        kind: FunctionType::Other(255),
        hash: None,
        module_size: 0,
        offsets: [0; 3],
        air_version: (0, 0),
        language_version: (0, 0),
        other_tags: Vec::new(),
    };
    let mut have_name = false;
    let mut pos = start + 4;
    loop {
        let tag: [u8; 4] = rd(d, pos, 4, "tag")?.try_into().unwrap();
        pos += 4;
        if &tag == b"ENDT" {
            break;
        }
        let len = u16le(d, pos, "tag length")? as u64;
        pos += 2;
        let body = rd(d, pos, len, "tag data")?;
        pos += len;
        if pos > end {
            return Err(Error::Invalid("tag runs past the function entry".into()));
        }
        match &tag {
            b"NAME" => {
                let n = body.split(|&c| c == 0).next().unwrap_or(&[]);
                f.name = String::from_utf8_lossy(n).into_owned();
                have_name = true;
            }
            b"TYPE" if len == 1 => f.kind = FunctionType::from_u8(body[0]),
            b"HASH" if len == 32 => f.hash = Some(body.try_into().unwrap()),
            b"MDSZ" if len == 8 => f.module_size = u64le(body, 0, "MDSZ")?,
            b"OFFT" if len == 24 => {
                for i in 0..3 {
                    f.offsets[i] = u64le(body, 8 * i as u64, "OFFT")?;
                }
            }
            b"VERS" if len == 8 => {
                f.air_version = (u16le(body, 0, "VERS")?, u16le(body, 2, "VERS")?);
                f.language_version = (u16le(body, 4, "VERS")?, u16le(body, 6, "VERS")?);
            }
            _ => f.other_tags.push((tag, body.to_vec())),
        }
    }
    if !have_name {
        return Err(Error::Invalid("function without a NAME tag".into()));
    }
    Ok((f, end))
}

const WRAPPER_MAGIC: [u8; 4] = [0xDE, 0xC0, 0x17, 0x0B];
const BC_MAGIC: [u8; 4] = [0x42, 0x43, 0xC0, 0xDE];

/// Remove the 0x0B17C0DE wrapper if present and check the "BC" magic.
pub fn unwrap_bitcode(m: &[u8]) -> Result<&[u8]> {
    let inner = if m.len() >= 20 && m[0..4] == WRAPPER_MAGIC {
        let off = u32le(m, 8, "wrapper")? as u64;
        let size = u32le(m, 12, "wrapper")? as u64;
        rd(m, off, size, "wrapped bitcode")?
    } else {
        m
    };
    if inner.len() < 4 || inner[0..4] != BC_MAGIC {
        return Err(Error::Invalid("module is not LLVM bitcode".into()));
    }
    Ok(inner)
}

// ---------------------------------------------------------------------
// Metadata strings. LLVM stores all metadata strings in one blob: first
// the lengths (bit packed, 6-bit groups), then the characters, joined.
// ---------------------------------------------------------------------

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

fn printable(b: u8) -> bool {
    (0x20..0x7f).contains(&b)
}

/// LLVM writes (count, offset to characters, blob size) as three 6-bit
/// variable numbers just before the blob, then pads to 32 bits. A real
/// table must be preceded by exactly these numbers.
fn header_matches(d: &[u8], s: usize, count: usize, offset: usize, blob: usize) -> bool {
    let blob_bit = s * 8;
    let from = blob_bit.saturating_sub(96);
    let to = blob_bit.saturating_sub(18);
    for q in from..=to {
        let mut bit = q;
        let (Some(a), Some(b), Some(c)) =
            (read_vbr6(d, &mut bit), read_vbr6(d, &mut bit), read_vbr6(d, &mut bit))
        else {
            continue;
        };
        if bit <= blob_bit
            && blob_bit - bit < 32
            && a as usize == count
            && b as usize == offset
            && c as usize == blob
        {
            return true;
        }
    }
    false
}

/// Try to read a lengths table that ends exactly where the characters
/// start (`cs`). Returns the strings if everything fits.
fn try_decode(d: &[u8], s: usize, cs: usize) -> Option<Vec<String>> {
    let end_bit = cs * 8;
    let mut bit = s * 8;
    let mut lens: Vec<usize> = Vec::new();
    let mut ends: Vec<usize> = Vec::new();
    while bit + 6 <= end_bit {
        let v = read_vbr6(d, &mut bit)? as usize;
        if bit > end_bit || v > d.len() {
            return None;
        }
        if lens.is_empty() {
            // quick reject: the first string must be printable text
            if v == 0 || cs + v > d.len() || !d[cs..cs + v].iter().all(|&b| printable(b)) {
                return None;
            }
        }
        lens.push(v);
        ends.push(bit);
    }
    while lens.last() == Some(&0) {
        lens.pop();
        ends.pop();
    }
    let last_end = *ends.last()?;
    if lens.len() < 3 || s + ((last_end - s * 8 + 31) / 32) * 4 != cs || lens.contains(&0) {
        return None;
    }
    let total: usize = lens.iter().sum();
    if !header_matches(d, s, lens.len(), cs - s, cs - s + total) {
        return None;
    }
    let chars = d.get(cs..cs.checked_add(total)?)?;
    if !chars.iter().all(|&b| printable(b)) {
        return None;
    }
    let mut out = Vec::with_capacity(lens.len());
    let mut p = 0;
    for l in lens {
        out.push(String::from_utf8_lossy(&chars[p..p + l]).into_owned());
        p += l;
    }
    Some(out)
}

/// Index where the run of printable bytes containing `i` begins.
fn run_start(d: &[u8], mut i: usize) -> usize {
    let stop = i.saturating_sub(9);
    while i > stop && i > 0 && printable(d[i - 1]) {
        i -= 1;
    }
    i
}

/// Find the metadata strings of an LLVM bitcode module (best effort).
pub fn metadata_strings(bitcode: &[u8]) -> Vec<String> {
    let n = bitcode.len();
    // run[i] = how many printable bytes in a row start at i
    let mut run = vec![0u32; n + 1];
    for i in (0..n).rev() {
        run[i] = if printable(bitcode[i]) { run[i + 1] + 1 } else { 0 };
    }
    let mut best: Vec<String> = Vec::new();
    let mut cs = 8;
    while cs + 4 <= n {
        // real string blobs start with a long run of text
        // ...and sit at (or just after) the start of that run of text
        if run[cs] >= 32 && cs - run_start(bitcode, cs) <= 8 {
            let lowest = cs.saturating_sub(8192);
            let mut s = cs - 4;
            loop {
                if let Some(v) = try_decode(bitcode, s, cs) {
                    if v.len() > best.len() {
                        best = v;
                    }
                    break;
                }
                if s < lowest + 4 {
                    break;
                }
                s -= 4;
            }
        }
        cs += 4;
    }
    best
}

/// Settings every module carries, as opposed to the shader's interface.
pub fn is_module_setting(s: &str) -> bool {
    matches!(s, "SDK Version" | "wchar_size" | "frame-pointer" | "Metal")
        || s.starts_with("air.max_")
        || s.starts_with("air.compile.")
        || s.starts_with("Apple metal version")
}
