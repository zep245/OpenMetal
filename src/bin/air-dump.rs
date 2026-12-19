//! Debug tool: print the block/record tree of an LLVM bitcode file.
use openmetal::bitstream::{self, Block, Item};
use std::{env, fs, process::ExitCode};

fn show(b: &Block, depth: usize) {
    let pad = "  ".repeat(depth);
    println!("{pad}BLOCK {} ({} items)", b.id, b.items.len());
    for it in &b.items {
        match it {
            Item::Block(c) => show(c, depth + 1),
            Item::Record(r) => {
                let ops: Vec<String> = r.ops.iter().take(14).map(|v| v.to_string()).collect();
                let more = if r.ops.len() > 14 { format!(" ...(+{})", r.ops.len() - 14) } else { String::new() };
                let blob = r.blob.as_ref().map(|b| format!(" blob[{}]", b.len())).unwrap_or_default();
                println!("{pad}  rec {} [{}{}]{}", r.code, ops.join(","), more, blob);
            }
        }
    }
}

fn show_ir(data: &[u8]) -> ExitCode {
    match openmetal::ir::Module::from_bitcode(data) {
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
        Ok(m) => {
            println!("triple: {}", m.triple);
            println!("types: {}, global values: {}, metadata: {}", m.types.len(), m.values.len(), m.metadata.len());
            for f in &m.functions {
                println!("\nfunction {} (decl: {}, blocks: {})", f.name, f.is_decl, f.blocks.len());
                for (bi, b) in f.blocks.iter().enumerate() {
                    println!("  block {bi}:");
                    for inst in b {
                        println!("    {:?} = {:?}  : {:?}", inst.result, inst.op, m.ty(inst.ty));
                    }
                }
            }
            for e in m.entry_points() {
                println!("\nentry {:?} {}", e.stage, e.name);
                for o in &e.outputs {
                    println!("  out {:?}", o.atoms);
                }
                for i in &e.inputs {
                    println!("  in  {:?}", i.atoms);
                }
            }
            ExitCode::SUCCESS
        }
    }
}

fn main() -> ExitCode {
    let mut args: Vec<String> = env::args().skip(1).collect();
    let ir = args.iter().position(|a| a == "--ir").map(|i| args.remove(i)).is_some();
    let Some(path) = args.first().cloned() else {
        eprintln!("usage: air-dump [--ir] <file.bc>");
        return ExitCode::FAILURE;
    };
    let data = match fs::read(&path) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("cannot read {path}: {e}");
            return ExitCode::FAILURE;
        }
    };
    if ir {
        return show_ir(&data);
    }
    match bitstream::parse(&data) {
        Ok(blocks) => {
            for b in &blocks {
                show(b, 0);
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
