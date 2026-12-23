//! Structured control flow for the SPIR-V translator.
//!
//! LLVM code (AIR) is a free graph of blocks. SPIR-V wants every `if` and
//! loop declared up front: a *header* block names its *merge* block (where the
//! paths join again) and, for loops, its *continue* block (the one that jumps
//! back). This module takes the blocks of a function and returns a [`Plan`]:
//! the same blocks plus a few small blocks it had to add, with the merge and
//! continue targets filled in.
//!
//! What it handles: `if` and `if`/`else`, nested ifs, `for`/`while`/`do`
//! loops (also nested), `break`, `continue` and early `return`.
//! What it refuses, with a message: irreducible graphs (jumping into the
//! middle of a loop) and loops that can be left to more than one place.
//!
//! The added blocks are empty (they only branch) and are placed on edges, so
//! the values and phi nodes of the original code stay valid. Phi nodes are
//! rewritten when an edge moves.

use crate::ir::{Function, Op, TypeId, ValueId};
use std::collections::HashSet;

type Res<T> = Result<T, String>;

const NONE: usize = usize::MAX;

/// A phi input: an LLVM value, or a phi node this pass made.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Src {
    Val(ValueId),
    Syn(usize),
}

#[derive(Clone, Debug)]
pub struct Phi {
    /// The LLVM value this phi defines (None for phis made by this pass).
    pub result: Option<ValueId>,
    /// Number of the phi made by this pass (None for LLVM's own).
    pub syn: Option<usize>,
    pub ty: TypeId,
    /// (value, block it comes from)
    pub inc: Vec<(Src, usize)>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Term {
    Br(usize),
    Cond { cond: ValueId, t: usize, f: usize },
    /// `ret` or `unreachable`, which stay as instructions; or a block made by
    /// this pass that is never reached.
    End,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Merge {
    None,
    Selection(usize),
    Loop { merge: usize, cont: usize },
}

#[derive(Clone, Debug)]
pub struct PBlock {
    /// The LLVM block whose instructions run here (None for added blocks).
    pub src: Option<usize>,
    pub phis: Vec<Phi>,
    pub term: Term,
    pub merge: Merge,
    /// Not reachable from the entry in the original code: left out.
    pub dead: bool,
}

#[derive(Debug)]
pub struct Plan {
    pub blocks: Vec<PBlock>,
    /// Emission order: dominators first. Block 0 is the entry.
    pub order: Vec<usize>,
    /// Number of phi nodes this pass made, and their types.
    pub syn_types: Vec<TypeId>,
}

pub fn structure(f: &Function, kills: &HashSet<usize>) -> Res<Plan> {
    let mut c = Cfg { blocks: Vec::new(), claimed: HashSet::new(), syn_types: Vec::new() };
    for insts in &f.blocks {
        let mut phis = Vec::new();
        for inst in insts {
            let Op::Phi(inc) = &inst.op else { break };
            let mut seen: Vec<usize> = Vec::new();
            let mut v = Vec::new();
            for (val, b) in inc {
                if *b as usize >= f.blocks.len() {
                    return Err("a phi node names a block that does not exist".into());
                }
                if !seen.contains(&(*b as usize)) {
                    seen.push(*b as usize);
                    v.push((Src::Val(*val), *b as usize));
                }
            }
            phis.push(Phi { result: inst.result, syn: None, ty: inst.ty, inc: v });
        }
        let term = match insts.last().map(|i| &i.op) {
            // the block discards the fragment: it has no successor
            Some(Op::Br(_)) if kills.contains(&c.blocks.len()) => Term::End,
            Some(Op::Br(t)) => Term::Br(*t as usize),
            Some(Op::CondBr { cond, t, f }) if t == f => {
                let _ = cond;
                Term::Br(*t as usize)
            }
            Some(Op::CondBr { cond, t, f }) => Term::Cond { cond: *cond, t: *t as usize, f: *f as usize },
            Some(Op::Ret(_)) | Some(Op::Unreachable) => Term::End,
            _ => return Err("a block does not end in a branch or a return".into()),
        };
        for t in c.targets(term) {
            if t >= f.blocks.len() {
                return Err("a branch goes to a block that does not exist".into());
            }
        }
        c.blocks.push(PBlock { src: Some(c.blocks.len()), phis, term, merge: Merge::None, dead: false });
    }
    if c.blocks.is_empty() {
        return Err("function has no blocks".into());
    }
    c.drop_unreachable();
    c.drop_dead_phi_inputs();

    // every fix changes the graph, so look again after each one
    let limit = 64 + 16 * c.blocks.len();
    for _ in 0..limit {
        let an = c.analyze()?;
        if c.fix_loops(&an)? {
            continue;
        }
        if c.fix_selections(&an)? {
            continue;
        }
        let mut order = an.rpo.clone();
        for (i, b) in c.blocks.iter().enumerate() {
            // merge blocks that nothing reaches (both sides return) still have to exist
            if !b.dead && an.idx[i] == NONE {
                order.push(i);
            }
        }
        return Ok(Plan { blocks: c.blocks, order, syn_types: c.syn_types });
    }
    Err("could not make the control flow structured".into())
}

// --------------------------------------------------------------- the graph

struct Cfg {
    blocks: Vec<PBlock>,
    /// blocks already used as the merge block of some header
    claimed: HashSet<usize>,
    syn_types: Vec<TypeId>,
}

struct Lp {
    header: usize,
    latches: Vec<usize>,
    body: HashSet<usize>,
}

struct An {
    rpo: Vec<usize>,
    /// position in `rpo`, or NONE when unreachable
    idx: Vec<usize>,
    preds: Vec<Vec<usize>>,
    idom: Vec<usize>,
    loops: Vec<Lp>,
}

impl An {
    fn dominates(&self, a: usize, mut b: usize) -> bool {
        if self.idx[b] == NONE || self.idx[a] == NONE {
            return false;
        }
        loop {
            if a == b {
                return true;
            }
            if self.idom[b] == b || self.idom[b] == NONE {
                return false;
            }
            b = self.idom[b];
        }
    }
}

/// Cooper, Harvey and Kennedy's dominator algorithm. `preds[v]` are the
/// predecessors of `v` in the graph being solved.
fn compute_idom(total: usize, root: usize, rpo: &[usize], preds: &[Vec<usize>]) -> Vec<usize> {
    let mut idx = vec![NONE; total];
    for (i, &b) in rpo.iter().enumerate() {
        idx[b] = i;
    }
    let mut idom = vec![NONE; total];
    idom[root] = root;
    let mut changed = true;
    while changed {
        changed = false;
        for &b in rpo.iter().skip(1) {
            let mut new = NONE;
            for &p in &preds[b] {
                if idx[p] == NONE || idom[p] == NONE {
                    continue;
                }
                new = if new == NONE {
                    p
                } else {
                    let (mut a, mut c) = (p, new);
                    while a != c {
                        while idx[a] > idx[c] {
                            a = idom[a];
                        }
                        while idx[c] > idx[a] {
                            c = idom[c];
                        }
                    }
                    a
                };
            }
            if new != NONE && idom[b] != new {
                idom[b] = new;
                changed = true;
            }
        }
    }
    idom
}

/// Reverse post-order of the nodes reachable from `root`.
fn reverse_postorder(total: usize, root: usize, succ: impl Fn(usize) -> Vec<usize>) -> Vec<usize> {
    let mut seen = vec![false; total];
    let mut post = Vec::new();
    let mut stack: Vec<(usize, Vec<usize>, usize)> = vec![(root, succ(root), 0)];
    seen[root] = true;
    while let Some((node, next, i)) = stack.last_mut() {
        if *i < next.len() {
            let s = next[*i];
            *i += 1;
            if !seen[s] {
                seen[s] = true;
                let ss = succ(s);
                stack.push((s, ss, 0));
            }
        } else {
            post.push(*node);
            stack.pop();
        }
    }
    post.reverse();
    post
}

impl Cfg {
    fn targets(&self, t: Term) -> Vec<usize> {
        match t {
            Term::Br(x) => vec![x],
            Term::Cond { t, f, .. } => vec![t, f],
            Term::End => vec![],
        }
    }

    fn succs(&self, b: usize) -> Vec<usize> {
        if self.blocks[b].dead {
            return vec![];
        }
        self.targets(self.blocks[b].term)
    }

    fn drop_unreachable(&mut self) {
        let n = self.blocks.len();
        let rpo = reverse_postorder(n, 0, |b| self.succs(b));
        let mut alive = vec![false; n];
        for b in rpo {
            alive[b] = true;
        }
        for b in 0..n {
            if !alive[b] {
                self.blocks[b].dead = true;
                self.blocks[b].phis.clear();
            }
        }
        for b in 0..n {
            for p in &mut self.blocks[b].phis {
                p.inc.retain(|(_, from)| alive[*from]);
            }
        }
    }

    /// A phi input from a block that no longer branches here (a block that discards) is gone.
    fn drop_dead_phi_inputs(&mut self) {
        for b in 0..self.blocks.len() {
            let mut phis = std::mem::take(&mut self.blocks[b].phis);
            for p in &mut phis {
                p.inc.retain(|(_, from)| self.succs(*from).contains(&b));
            }
            self.blocks[b].phis = phis;
        }
    }

    fn analyze(&self) -> Res<An> {
        let n = self.blocks.len();
        let rpo = reverse_postorder(n, 0, |b| self.succs(b));
        let mut idx = vec![NONE; n];
        for (i, &b) in rpo.iter().enumerate() {
            idx[b] = i;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &rpo {
            for s in self.succs(b) {
                if !preds[s].contains(&b) {
                    preds[s].push(b);
                }
            }
        }
        let idom = compute_idom(n, 0, &rpo, &preds);
        let mut an = An { rpo, idx, preds, idom, loops: Vec::new() };
        // back edges: the target must dominate the source, or the graph is irreducible
        let mut back: Vec<(usize, usize)> = Vec::new();
        for &u in &an.rpo {
            for v in self.succs(u) {
                if an.idx[v] <= an.idx[u] {
                    if !an.dominates(v, u) {
                        return Err("irreducible control flow (a jump into the middle of a loop) is not supported".into());
                    }
                    back.push((u, v));
                }
            }
        }
        let mut headers: Vec<usize> = back.iter().map(|b| b.1).collect();
        headers.sort_by_key(|h| an.idx[*h]);
        headers.dedup();
        for h in headers {
            let latches: Vec<usize> = back.iter().filter(|b| b.1 == h).map(|b| b.0).collect();
            let mut body: HashSet<usize> = HashSet::new();
            body.insert(h);
            let mut work: Vec<usize> = Vec::new();
            for &l in &latches {
                if body.insert(l) {
                    work.push(l);
                }
            }
            while let Some(x) = work.pop() {
                for &p in &an.preds[x] {
                    if body.insert(p) {
                        work.push(p);
                    }
                }
            }
            an.loops.push(Lp { header: h, latches, body });
        }
        Ok(an)
    }

    // ------------------------------------------------------------ editing

    fn new_block(&mut self, term: Term) -> usize {
        self.blocks.push(PBlock { src: None, phis: Vec::new(), term, merge: Merge::None, dead: false });
        self.blocks.len() - 1
    }

    fn retarget(&mut self, from: usize, old: usize, new: usize) {
        match &mut self.blocks[from].term {
            Term::Br(x) => {
                if *x == old {
                    *x = new;
                }
            }
            Term::Cond { t, f, .. } => {
                if *t == old {
                    *t = new;
                }
                if *f == old {
                    *f = new;
                }
            }
            Term::End => {}
        }
    }

    /// Send the edges `sources -> target` through a new block that then goes
    /// to `target`. The phi nodes of `target` get one input from the new
    /// block; if the moved inputs differ, a phi in the new block joins them.
    fn split_edges(&mut self, sources: &[usize], target: usize) -> usize {
        let s = self.new_block(Term::Br(target));
        for &p in sources {
            self.retarget(p, target, s);
        }
        let mut made: Vec<Phi> = Vec::new();
        let nphis = self.blocks[target].phis.len();
        for k in 0..nphis {
            let (moved, kept): (Vec<_>, Vec<_>) = self.blocks[target].phis[k].inc.iter().cloned().partition(|(_, from)| sources.contains(from));
            if moved.is_empty() {
                continue;
            }
            let ty = self.blocks[target].phis[k].ty;
            let mut kept = kept;
            if moved.iter().all(|m| m.0 == moved[0].0) {
                kept.push((moved[0].0, s));
            } else {
                let id = self.syn_types.len();
                self.syn_types.push(ty);
                made.push(Phi { result: None, syn: Some(id), ty, inc: moved });
                kept.push((Src::Syn(id), s));
            }
            self.blocks[target].phis[k].inc = kept;
        }
        self.blocks[s].phis = made;
        s
    }

    // -------------------------------------------------------------- loops

    /// Gives every loop a merge and a continue block. Returns true when it
    /// changed the graph (the caller then analyses again).
    fn fix_loops(&mut self, an: &An) -> Res<bool> {
        for lp in &an.loops {
            let h = lp.header;
            if matches!(self.blocks[h].merge, Merge::Loop { .. }) {
                continue;
            }
            // one block that jumps back
            if lp.latches.len() > 1 {
                self.split_edges(&lp.latches, h);
                return Ok(true);
            }
            // a header cannot also be an `if`: put the loop header in front of it
            if let Term::Cond { t, f, .. } = self.blocks[h].term {
                if lp.body.contains(&t) && lp.body.contains(&f) {
                    let phis = std::mem::take(&mut self.blocks[h].phis);
                    let l = self.new_block(Term::Br(h));
                    self.blocks[l].phis = phis;
                    let preds = an.preds[h].clone();
                    for p in preds {
                        self.retarget(p, h, l);
                    }
                    return Ok(true);
                }
            }
            let mut exits: Vec<(usize, usize)> = Vec::new();
            let mut order: Vec<usize> = lp.body.iter().copied().collect();
            order.sort();
            for &u in &order {
                for v in self.succs(u) {
                    if !lp.body.contains(&v) {
                        exits.push((u, v));
                    }
                }
            }
            let mut targets: Vec<usize> = exits.iter().map(|e| e.1).collect();
            targets.sort();
            targets.dedup();
            if targets.len() > 1 {
                return Err("a loop that can be left in more than one place (for example a return inside a loop) is not supported yet".into());
            }
            let merge = match targets.first() {
                None => self.new_block(Term::End),
                Some(&e) => {
                    let outside_pred = an.preds[e].iter().any(|p| !lp.body.contains(p));
                    // a merge block may not be the continue block of an enclosing loop
                    let is_cont = an.loops.iter().any(|o| o.latches.contains(&e));
                    if outside_pred || is_cont || self.claimed.contains(&e) {
                        let sources: Vec<usize> = exits.iter().map(|x| x.0).collect();
                        let s = self.split_edges(&sources, e);
                        self.blocks[h].merge = Merge::Loop { merge: s, cont: lp.latches[0] };
                        self.claimed.insert(s);
                        return Ok(true);
                    }
                    e
                }
            };
            self.claimed.insert(merge);
            self.blocks[h].merge = Merge::Loop { merge, cont: lp.latches[0] };
            return Ok(true);
        }
        Ok(false)
    }

    // --------------------------------------------------------- selections

    /// Immediate post-dominators of the graph without the edges in `dropped`.
    /// Index `n` is the virtual exit.
    fn post_dominators(&self, an: &An, dropped: &HashSet<(usize, usize)>) -> Vec<usize> {
        let n = self.blocks.len();
        let x = n;
        // edges of the reduced graph
        let mut rsucc: Vec<Vec<usize>> = vec![Vec::new(); n + 1]; // reverse edges: v -> u for u -> v
        let mut rpreds: Vec<Vec<usize>> = vec![Vec::new(); n + 1]; // preds in the reverse graph = succs
        for &u in &an.rpo {
            let mut s: Vec<usize> = self.succs(u).into_iter().filter(|v| !dropped.contains(&(u, *v))).collect();
            s.dedup();
            if s.is_empty() {
                s.push(x);
            }
            for v in s {
                rsucc[v].push(u);
                rpreds[u].push(v);
            }
        }
        let rpo = reverse_postorder(n + 1, x, |b| rsucc[b].clone());
        compute_idom(n + 1, x, &rpo, &rpreds)
    }

    fn fix_selections(&mut self, an: &An) -> Res<bool> {
        // edges that leave a loop or go back to its header do not count as
        // part of an `if`
        let mut dropped: HashSet<(usize, usize)> = HashSet::new();
        for lp in &an.loops {
            for &u in &lp.body {
                for v in self.succs(u) {
                    if v == lp.header && lp.latches.contains(&u) {
                        dropped.insert((u, v));
                    } else if let Merge::Loop { merge, .. } = self.blocks[lp.header].merge {
                        if v == merge && !lp.body.contains(&v) {
                            dropped.insert((u, v));
                        }
                    }
                }
            }
        }
        let mut ipdom: Option<Vec<usize>> = None;
        let n = self.blocks.len();
        for &h in &an.rpo {
            let Term::Cond { t, f, .. } = self.blocks[h].term else { continue };
            if self.blocks[h].merge != Merge::None {
                continue;
            }
            // the block that ends a loop with `if (c) go back else leave`: no merge of its own
            let ends_loop = an.loops.iter().any(|l| {
                l.latches.contains(&h)
                    && matches!(self.blocks[l.header].merge, Merge::Loop { merge, .. }
                        if (t == l.header && f == merge) || (f == l.header && t == merge))
            });
            if ends_loop {
                continue;
            }
            // the innermost loop around this block
            let inner = an.loops.iter().filter(|l| l.body.contains(&h)).min_by_key(|l| l.body.len());
            let brk = inner.and_then(|l| match self.blocks[l.header].merge {
                Merge::Loop { merge, .. } => Some(merge),
                _ => None,
            });
            let is_break = |x: usize| brk == Some(x);
            let merge = if is_break(t) || is_break(f) {
                // `if (c) break;`: the other side is where the code goes on
                let x = if is_break(t) { f } else { t };
                if is_break(x) {
                    return Err("a branch with both sides leaving the loop is not supported".into());
                }
                let is_cont = an.loops.iter().any(|o| o.latches.contains(&x));
                if an.preds[x].len() != 1 || is_cont || self.claimed.contains(&x) {
                    let s = self.split_edges(&[h], x);
                    self.blocks[h].merge = Merge::Selection(s);
                    self.claimed.insert(s);
                    return Ok(true);
                }
                x
            } else {
                if ipdom.is_none() {
                    ipdom = Some(self.post_dominators(an, &dropped));
                }
                let m = ipdom.as_ref().unwrap()[h];
                if m == NONE {
                    return Err("a branch inside a loop that never ends is not supported".into());
                }
                if m == n {
                    // both sides return: nothing to join, so the merge block is never reached
                    let u = self.new_block(Term::End);
                    self.blocks[h].merge = Merge::Selection(u);
                    self.claimed.insert(u);
                    return Ok(true);
                }
                // edges into `m` from the two sides (back edges to a loop header do not count)
                let inside: Vec<usize> = an.preds[m].iter().copied().filter(|&p| (p == h || an.dominates(h, p)) && !an.dominates(m, p)).collect();
                let forward = an.preds[m].iter().filter(|&&p| !an.dominates(m, p)).count();
                if inside.is_empty() {
                    return Err("a jump into the middle of an if is not supported".into());
                }
                // the continue block is outside the loop body proper, so an `if` cannot join there
                let is_cont = an.loops.iter().any(|o| o.latches.contains(&m));
                if inside.len() != forward || is_cont || self.claimed.contains(&m) {
                    let s = self.split_edges(&inside, m);
                    self.blocks[h].merge = Merge::Selection(s);
                    self.claimed.insert(s);
                    return Ok(true);
                }
                m
            };
            self.blocks[h].merge = Merge::Selection(merge);
            self.claimed.insert(merge);
            return Ok(true);
        }
        Ok(false)
    }
}
