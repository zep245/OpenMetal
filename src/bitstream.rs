//! Reader for the LLVM bitstream container (the outer format of `.bc`
//! files). It turns the stream into a tree of blocks and records.
//! Nothing here knows what the records mean; see `ir.rs` for that.

use std::collections::HashMap;
use std::fmt;

#[derive(Debug)]
pub struct BitError(pub String);

impl fmt::Display for BitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "bitstream: {}", self.0)
    }
}
impl std::error::Error for BitError {}

type Result<T> = std::result::Result<T, BitError>;

fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(BitError(msg.into()))
}

#[derive(Debug, Clone)]
pub struct Record {
    pub code: u32,
    pub ops: Vec<u64>,
    pub blob: Option<Vec<u8>>,
}

#[derive(Debug, Clone)]
pub struct Block {
    pub id: u32,
    pub items: Vec<Item>,
}

#[derive(Debug, Clone)]
pub enum Item {
    Record(Record),
    Block(Block),
}

impl Block {
    pub fn records(&self) -> impl Iterator<Item = &Record> {
        self.items.iter().filter_map(|i| match i {
            Item::Record(r) => Some(r),
            _ => None,
        })
    }
    pub fn blocks(&self) -> impl Iterator<Item = &Block> {
        self.items.iter().filter_map(|i| match i {
            Item::Block(b) => Some(b),
            _ => None,
        })
    }
}

#[derive(Clone, Copy, Debug)]
enum Op {
    Literal(u64),
    Fixed(u32),
    Vbr(u32),
    Array,
    Char6,
    Blob,
}

type Abbrev = Vec<Op>;

struct Reader<'a> {
    data: &'a [u8],
    pos: usize, // in bits
}

impl<'a> Reader<'a> {
    fn bits_left(&self) -> usize {
        self.data.len() * 8 - self.pos
    }

    fn read(&mut self, n: u32) -> Result<u64> {
        if n > 64 {
            return err("fixed field wider than 64 bits");
        }
        if (n as usize) > self.bits_left() {
            return err("unexpected end of data");
        }
        let mut v = 0u64;
        let mut got = 0u32;
        while got < n {
            let byte = self.data[self.pos >> 3];
            let off = (self.pos & 7) as u32;
            let take = (8 - off).min(n - got);
            let bits = ((byte >> off) as u64) & ((1u64 << take) - 1);
            v |= bits << got;
            got += take;
            self.pos += take as usize;
        }
        Ok(v)
    }

    fn vbr(&mut self, n: u32) -> Result<u64> {
        if n == 0 {
            return Ok(0);
        }
        if n < 2 || n > 32 {
            return err("bad VBR width");
        }
        let hi = 1u64 << (n - 1);
        let mut result = 0u64;
        let mut shift = 0u32;
        loop {
            let piece = self.read(n)?;
            if shift < 64 {
                result |= (piece & (hi - 1)) << shift;
            } else if piece & (hi - 1) != 0 {
                return err("VBR value too large");
            }
            if piece & hi == 0 {
                return Ok(result);
            }
            shift += n - 1;
            if shift > 70 {
                return err("VBR value too long");
            }
        }
    }

    fn align32(&mut self) {
        self.pos = (self.pos + 31) & !31;
        if self.pos > self.data.len() * 8 {
            self.pos = self.data.len() * 8;
        }
    }
}

const CHAR6: &[u8; 64] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._";

struct Parser<'a> {
    r: Reader<'a>,
    blockinfo: HashMap<u32, Vec<Abbrev>>,
}

/// Parse a bitcode file (starting with the 'BC' 0xC0DE magic) into its
/// top-level blocks.
pub fn parse(data: &[u8]) -> Result<Vec<Block>> {
    if data.len() < 4 || data[0..4] != [0x42, 0x43, 0xC0, 0xDE] {
        return err("missing BC magic");
    }
    let mut p = Parser { r: Reader { data, pos: 32 }, blockinfo: HashMap::new() };
    let mut out = Vec::new();
    while p.r.bits_left() >= 32 {
        let id = p.r.read(2)?;
        if id != 1 {
            return err(format!("expected a block at top level, found abbrev id {id}"));
        }
        out.push(p.block(0)?);
    }
    Ok(out)
}

impl<'a> Parser<'a> {
    /// Called just after an ENTER_SUBBLOCK abbrev id was read.
    fn block(&mut self, depth: u32) -> Result<Block> {
        if depth > 32 {
            return err("blocks nested too deep");
        }
        let id = self.r.vbr(8)? as u32;
        let width = self.r.vbr(4)? as u32;
        self.r.align32();
        let len_words = self.r.read(32)? as usize;
        let body_start = self.r.pos;
        if width < 2 || width > 32 {
            return err("bad abbrev id width");
        }
        if len_words.saturating_mul(32) > self.r.bits_left() {
            return err("block is longer than the data");
        }

        let mut abbrevs: Vec<Abbrev> = self.blockinfo.get(&id).cloned().unwrap_or_default();
        let mut block = Block { id, items: Vec::new() };
        let mut cur_bid: Option<u32> = None; // used inside BLOCKINFO

        loop {
            let abbrev_id = self.r.read(width)?;
            match abbrev_id {
                0 => {
                    self.r.align32();
                    break;
                }
                1 => {
                    let b = self.block(depth + 1)?;
                    block.items.push(Item::Block(b));
                }
                2 => {
                    let a = self.define_abbrev()?;
                    if id == 0 {
                        match cur_bid {
                            Some(b) => self.blockinfo.entry(b).or_default().push(a),
                            None => return err("DEFINE_ABBREV in BLOCKINFO before SETBID"),
                        }
                    } else {
                        abbrevs.push(a);
                    }
                }
                3 => {
                    let code = self.r.vbr(6)? as u32;
                    let n = self.r.vbr(6)? as usize;
                    if n > self.r.bits_left() {
                        return err("record longer than the data");
                    }
                    let mut ops = Vec::with_capacity(n);
                    for _ in 0..n {
                        ops.push(self.r.vbr(6)?);
                    }
                    if id == 0 && code == 1 {
                        cur_bid = ops.first().map(|&v| v as u32);
                    }
                    block.items.push(Item::Record(Record { code, ops, blob: None }));
                }
                n => {
                    let idx = (n - 4) as usize;
                    let a = match abbrevs.get(idx) {
                        Some(a) => a.clone(),
                        None => return err(format!("unknown abbrev id {n} in block {id}")),
                    };
                    let rec = self.abbreviated(&a)?;
                    block.items.push(Item::Record(rec));
                }
            }
        }

        if self.r.pos != body_start + len_words.saturating_mul(32) {
            return err(format!("block {id} ended at the wrong place"));
        }
        Ok(block)
    }

    fn define_abbrev(&mut self) -> Result<Abbrev> {
        let n = self.r.vbr(5)? as usize;
        if n > self.r.bits_left() {
            return err("abbrev longer than the data");
        }
        let mut ops = Vec::with_capacity(n);
        let mut i = 0;
        while i < n {
            let literal = self.r.read(1)? == 1;
            if literal {
                ops.push(Op::Literal(self.r.vbr(8)?));
            } else {
                let enc = self.r.read(3)?;
                match enc {
                    1 => ops.push(Op::Fixed(self.r.vbr(5)? as u32)),
                    2 => ops.push(Op::Vbr(self.r.vbr(5)? as u32)),
                    3 => ops.push(Op::Array),
                    4 => ops.push(Op::Char6),
                    5 => ops.push(Op::Blob),
                    e => return err(format!("unknown abbrev encoding {e}")),
                }
            }
            i += 1;
        }
        Ok(ops)
    }

    fn scalar(&mut self, op: Op) -> Result<u64> {
        match op {
            Op::Literal(v) => Ok(v),
            Op::Fixed(w) => self.r.read(w),
            Op::Vbr(w) => self.r.vbr(w),
            Op::Char6 => Ok(CHAR6[self.r.read(6)? as usize] as u64),
            Op::Array | Op::Blob => err("array or blob used as a single value"),
        }
    }

    fn abbreviated(&mut self, a: &Abbrev) -> Result<Record> {
        if a.is_empty() {
            return err("empty abbreviation");
        }
        let code = self.scalar(a[0])? as u32;
        let mut ops = Vec::new();
        let mut blob = None;
        let mut i = 1;
        while i < a.len() {
            match a[i] {
                Op::Array => {
                    if i + 2 != a.len() {
                        return err("array must be the second to last abbrev op");
                    }
                    let n = self.r.vbr(6)? as usize;
                    if n > self.r.bits_left() {
                        return err("array longer than the data");
                    }
                    let elem = a[i + 1];
                    for _ in 0..n {
                        ops.push(self.scalar(elem)?);
                    }
                    i += 2;
                }
                Op::Blob => {
                    let n = self.r.vbr(6)? as usize;
                    self.r.align32();
                    if n.saturating_mul(8) > self.r.bits_left() {
                        return err("blob longer than the data");
                    }
                    let start = self.r.pos / 8;
                    blob = Some(self.r.data[start..start + n].to_vec());
                    self.r.pos += n * 8;
                    self.r.align32();
                    i += 1;
                }
                op => {
                    ops.push(self.scalar(op)?);
                    i += 1;
                }
            }
        }
        Ok(Record { code, ops, blob })
    }
}
