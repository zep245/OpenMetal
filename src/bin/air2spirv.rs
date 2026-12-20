//! Translate the shaders of a .metallib (or a plain .bc file) to SPIR-V.
use openmetal::ir::Module;
use openmetal::metallib::Library;
use openmetal::spirv::to_bytes;
use openmetal::translate::translate;
use std::{env, fs, path::Path, process::ExitCode};

fn run() -> Result<bool, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut file = None;
    let mut outdir = String::from(".");
    let mut i = 0;
    while i < args.len() {
        if args[i] == "-o" {
            outdir = args.get(i + 1).ok_or("-o needs a folder")?.clone();
            i += 2;
        } else {
            file = Some(args[i].clone());
            i += 1;
        }
    }
    let file = file.ok_or("usage: air2spirv <file.metallib|file.bc> [-o <folder>]")?;
    let data = fs::read(&file).map_err(|e| format!("cannot read {file}: {e}"))?;
    fs::create_dir_all(&outdir).map_err(|e| format!("cannot create {outdir}: {e}"))?;

    // (name, bitcode bytes)
    let mut modules: Vec<(String, Vec<u8>)> = Vec::new();
    if data.starts_with(b"MTLB") {
        let lib = Library::parse(&data).map_err(|e| e.to_string())?;
        for f in &lib.functions {
            let bc = lib.bitcode(f).map_err(|e| format!("{}: {e}", f.name))?;
            modules.push((f.name.clone(), bc.to_vec()));
        }
    } else {
        modules.push((String::from("module"), data));
    }

    let mut all_ok = true;
    for (name, bc) in modules {
        let m = Module::from_bitcode(&bc).map_err(|e| format!("{name}: {e}"))?;
        let entries = m.entry_points();
        if entries.is_empty() {
            println!("{name}: no shader entry point found");
            all_ok = false;
        }
        for e in entries {
            match translate(&m, &e) {
                Ok(t) => {
                    let path = Path::new(&outdir).join(format!("{}.spv", e.name));
                    fs::write(&path, to_bytes(&t.words)).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
                    println!("{}: {:?} -> {} ({} words)", e.name, e.stage, path.display(), t.words.len());
                    for b in &t.bindings {
                        let access = if b.read_only { "read only" } else { "read/write" };
                        println!("  needs: descriptor set {} binding {} ({}, {}) '{}'", b.set, b.binding, b.kind, access, b.name);
                    }
                    for w in &t.warnings {
                        println!("  note: {w}");
                    }
                }
                Err(err) => {
                    println!("{}: {:?} FAILED: {err}", e.name, e.stage);
                    all_ok = false;
                }
            }
        }
    }
    Ok(all_ok)
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
