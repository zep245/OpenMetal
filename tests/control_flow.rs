//! Branches and loops in the AIR to SPIR-V translator. Each shader is a small
//! LLVM program in tests/data/cf_*.ll; the output must pass `spirv-val`.

use openmetal::ir::Module;
use openmetal::spirv::to_bytes;
use openmetal::translate::translate;
use std::process::Command;

fn translate_bc(name: &str, bc: &[u8]) -> Result<Vec<u32>, String> {
    let m = Module::from_bitcode(bc).unwrap();
    let e = &m.entry_points()[0];
    let t = translate(&m, e).map_err(|x| x.to_string())?;
    let path = std::env::temp_dir().join(format!("openmetal-cf-{name}.spv"));
    std::fs::write(&path, to_bytes(&t.words)).unwrap();
    match Command::new("spirv-val").arg(&path).output() {
        Ok(o) => assert!(o.status.success(), "{name}: spirv-val: {}", String::from_utf8_lossy(&o.stderr)),
        Err(_) => eprintln!("spirv-val not installed: skipping validation"),
    }
    Ok(t.words)
}

macro_rules! shader {
    ($test:ident, $file:literal) => {
        #[test]
        fn $test() {
            translate_bc($file, include_bytes!(concat!("data/cf_", $file, ".bc"))).unwrap_or_else(|e| panic!("{e}"));
        }
    };
}

shader!(if_else_with_phi, "ifelse");
shader!(if_without_else, "if_only");
shader!(nested_ifs_share_a_join, "nested_if");
shader!(early_return, "early_return");
shader!(both_sides_return, "both_return");
shader!(do_while_loop, "do_while");
shader!(guarded_loop, "guarded_loop");
shader!(break_and_continue, "break_continue");
shader!(nested_loops, "nested_loops");
shader!(if_inside_loop, "if_in_loop");
shader!(loop_with_two_latches, "two_latches");
shader!(if_at_the_top_of_a_loop, "header_if");
