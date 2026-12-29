//! Not in Metal: find missing barriers. The GPU thread runs commands in order, so a program without
//! a barrier still gives the right answer here, and may not on a real GPU. This looks at what was
//! encoded and reports commands that touch the same bytes, at least one of them writing, with no
//! barrier or fence that puts one before the other.
//!
//! What it covers: buffers and textures of the Metal 4 compute and render encoders, within one
//! command buffer or several given together. A draw counts once for its vertex stage and once for
//! its fragment stage; the attachments of a pass count once, after its draws. A texture is taken as
//! a whole. A shader's buffer is taken to reach from the bound offset to the end, so two commands
//! that write separate parts of one buffer through different offsets can be reported although they
//! are safe. Two passes writing one attachment are assumed to be ordered. Not covered: separate
//! commits.

use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::ops::Range;

use super::Stages;

/// One buffer or texture as one command uses it.
pub(super) struct Use {
    pub buffer: usize,
    pub bytes: Range<usize>,
    pub reads: bool,
    pub writes: bool,
    /// used as a render pass attachment: two such uses are ordered by rasterization
    pub attachment: bool,
    /// the shader's name for it, or what a copy calls it
    pub name: String,
}

/// What the encoders recorded, in order.
pub(super) enum Entry {
    Encoder,
    Work { stage: Stages, label: String, uses: Vec<Use> },
    EncoderBarrier { after: Stages, before: Stages },
    QueueBarrier { after_queue: Stages, before: Stages },
    StageBarrier { after: Stages },
    StageBarrierTarget { before_queue: Stages },
    UpdateFence { fence: usize, after: Stages },
    WaitFence { fence: usize, before: Stages },
}

/// Two commands that nothing orders.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hazard {
    /// commands are numbered from 1 in the order they were encoded
    pub first: usize,
    pub second: usize,
    /// the name of the buffer or texture in the second command
    pub buffer: String,
    message: String,
}

impl fmt::Display for Hazard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

struct Done<'a> {
    stage: Stages,
    label: &'a str,
    uses: &'a [Use],
    encoder: usize,
    /// every command known to finish before this one starts
    before_me: BTreeSet<usize>,
}

/// Commands matching `keep`, and everything already ordered before them.
fn closure(done: &[Done<'_>], keep: impl Fn(&Done<'_>) -> bool) -> BTreeSet<usize> {
    let mut set = BTreeSet::new();
    for (i, d) in done.iter().enumerate().filter(|(_, d)| keep(d)) {
        set.insert(i);
        set.extend(&d.before_me);
    }
    set
}

pub(super) fn find<'a>(log: impl IntoIterator<Item = &'a Entry>) -> Vec<Hazard> {
    let mut done: Vec<Done<'_>> = Vec::new();
    let mut found = Vec::new();
    let mut encoder = 0;
    // (commands that come first, stages of later commands that wait for them)
    let mut in_encoder: Vec<(BTreeSet<usize>, Stages)> = Vec::new();
    let mut for_later: Vec<(BTreeSet<usize>, Stages)> = Vec::new();
    let mut from_here: Vec<(BTreeSet<usize>, Stages)> = Vec::new();
    let mut producer = BTreeSet::new();
    let mut fences: HashMap<usize, BTreeSet<usize>> = HashMap::new();
    for entry in log {
        match entry {
            Entry::Encoder => {
                encoder += 1;
                in_encoder.clear();
                for_later.append(&mut from_here);
            }
            Entry::EncoderBarrier { after, before } => {
                in_encoder.push((closure(&done, |d| d.encoder == encoder && after.has(d.stage)), *before));
            }
            Entry::QueueBarrier { after_queue, before } => {
                in_encoder.push((closure(&done, |d| d.encoder < encoder && after_queue.has(d.stage)), *before));
            }
            Entry::StageBarrier { after } => producer = closure(&done, |d| d.encoder == encoder && after.has(d.stage)),
            Entry::StageBarrierTarget { before_queue } => from_here.push((std::mem::take(&mut producer), *before_queue)),
            Entry::UpdateFence { fence, after } => {
                let set = closure(&done, |d| d.encoder == encoder && after.has(d.stage));
                fences.insert(*fence, set);
            }
            Entry::WaitFence { fence, before } => {
                if let Some(set) = fences.get(fence) {
                    in_encoder.push((set.clone(), *before));
                }
            }
            Entry::Work { stage, label, uses } => {
                let mut before_me = BTreeSet::new();
                for (set, stages) in in_encoder.iter().chain(&for_later) {
                    if stages.has(*stage) {
                        before_me.extend(set);
                    }
                }
                let number = done.len() + 1;
                for (i, old) in done.iter().enumerate().filter(|(i, _)| !before_me.contains(i)) {
                    let clash = uses.iter().find_map(|new| {
                        let other = old.uses.iter().find(|o| {
                            o.buffer == new.buffer && o.bytes.start < new.bytes.end && new.bytes.start < o.bytes.end && (o.writes || new.writes) && !(o.attachment && new.attachment)
                        })?;
                        Some((new, other))
                    });
                    if let Some((new, other)) = clash {
                        let verb = |u: &Use| match (u.reads, u.writes) {
                            (true, true) => "can read and write",
                            (_, true) => "writes",
                            _ => "reads",
                        };
                        let message = format!(
                            "command {number} ({label}) {} \"{}\", which command {} ({}) {} as \"{}\". No barrier or fence orders them.",
                            verb(new), new.name, i + 1, old.label, verb(other), other.name
                        );
                        found.push(Hazard { first: i + 1, second: number, buffer: new.name.clone(), message });
                    }
                }
                done.push(Done { stage: *stage, label, uses, encoder, before_me });
            }
        }
    }
    found
}
