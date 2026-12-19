use openmetal::metallib::{is_module_setting, metadata_strings, Library};
use std::{env, fs, path::Path, process::ExitCode};

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn safe_name(s: &str) -> String {
    s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' }).collect()
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut file = None;
    let mut extract = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--extract" {
            extract = Some(args.get(i + 1).ok_or("--extract needs a folder")?.clone());
            i += 2;
        } else {
            file = Some(args[i].clone());
            i += 1;
        }
    }
    let file = file.ok_or("usage: metallib-info <file.metallib> [--extract <folder>]")?;
    let data = fs::read(&file).map_err(|e| format!("cannot read {file}: {e}"))?;
    let lib = Library::parse(&data).map_err(|e| e.to_string())?;
    let h = &lib.header;

    println!("file      : {file} ({} bytes)", data.len());
    println!(
        "header    : platform 0x{:04x}, version {}.{}, unknown bytes {}",
        h.platform, h.version.0, h.version.1, hex(&h.unknown_0a)
    );
    println!("bitcode   : section at 0x{:x}, {} bytes", h.bitcode.offset, h.bitcode.size);
    println!("functions : {}", lib.functions.len());

    if let Some(dir) = &extract {
        fs::create_dir_all(dir).map_err(|e| format!("cannot create {dir}: {e}"))?;
    }

    for (i, f) in lib.functions.iter().enumerate() {
        println!();
        println!("[{i}] {}  ({})", f.name, f.kind);
        println!("    air {}.{}, metal language {}.{}", f.air_version.0, f.air_version.1, f.language_version.0, f.language_version.1);
        if let Some(hash) = &f.hash {
            println!("    hash   : {}", hex(hash));
        }
        println!("    module : {} bytes at bitcode+0x{:x}", f.module_size, f.offsets[2]);
        for (tag, body) in &f.other_tags {
            println!("    unknown tag {} ({} bytes)", String::from_utf8_lossy(tag), body.len());
        }
        match lib.bitcode(f) {
            Err(e) => println!("    bitcode: {e}"),
            Ok(bc) => {
                println!("    llvm   : {} bytes of bitcode", bc.len());
                let strings = metadata_strings(bc);
                let iface: Vec<&str> = strings.iter().map(|s| s.as_str()).filter(|s| !is_module_setting(s)).collect();
                if iface.is_empty() {
                    println!("    interface strings: none found");
                } else {
                    println!("    interface strings (from LLVM metadata, in order):");
                    println!("      {}", iface.join(" | "));
                }
                if let Some(dir) = &extract {
                    let path = Path::new(dir).join(format!("{}.bc", safe_name(&f.name)));
                    fs::write(&path, bc).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
                    println!("    saved  : {}", path.display());
                }
            }
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
