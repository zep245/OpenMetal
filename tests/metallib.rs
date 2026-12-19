use openmetal::metallib::{is_module_setting, metadata_strings, unwrap_bitcode};
use openmetal::{Error, FunctionType, Library};

const DATA: &[u8] = include_bytes!("data/triangle.metallib");

fn interface(lib: &Library, i: usize) -> Vec<String> {
    let bc = lib.bitcode(&lib.functions[i]).unwrap();
    metadata_strings(bc).into_iter().filter(|s| !is_module_setting(s)).collect()
}

#[test]
fn reads_header_and_functions() {
    let lib = Library::parse(DATA).unwrap();
    assert_eq!(lib.header.platform, 0x8001);
    assert_eq!(lib.header.file_size, DATA.len() as u64);
    assert_eq!(lib.functions.len(), 2);
    assert_eq!(lib.functions[0].name, "vs");
    assert_eq!(lib.functions[0].kind, FunctionType::Vertex);
    assert_eq!(lib.functions[1].name, "fs");
    assert_eq!(lib.functions[1].kind, FunctionType::Fragment);
    assert_eq!(lib.functions[0].air_version, (2, 8));
    assert!(lib.functions.iter().all(|f| f.hash.is_some()));
}

#[test]
fn bitcode_has_llvm_magic() {
    let lib = Library::parse(DATA).unwrap();
    for f in &lib.functions {
        let module = lib.module_bytes(f).unwrap();
        assert_eq!(&module[0..4], &[0xDE, 0xC0, 0x17, 0x0B]); // wrapper
        let bc = lib.bitcode(f).unwrap();
        assert_eq!(&bc[0..4], b"BC\xC0\xDE");
    }
}

#[test]
fn reads_shader_interface_names() {
    let lib = Library::parse(DATA).unwrap();
    let vs = interface(&lib, 0);
    assert!(vs.contains(&"air.vertex_id".to_string()));
    assert!(vs.contains(&"air.position".to_string()));
    assert!(vs.contains(&"vid".to_string()));
    let fs = interface(&lib, 1);
    assert!(fs.contains(&"air.fragment_input".to_string()));
    assert!(fs.contains(&"air.render_target".to_string()));
}

#[test]
fn rejects_wrong_files() {
    assert!(matches!(Library::parse(b""), Err(Error::BadMagic)));
    assert!(matches!(Library::parse(b"hello world"), Err(Error::BadMagic)));
    assert!(unwrap_bitcode(b"not bitcode").is_err());
}

#[test]
fn damaged_files_never_panic() {
    // every possible truncation
    for n in 0..DATA.len() {
        if let Ok(lib) = Library::parse(&DATA[..n]) {
            for f in &lib.functions {
                let _ = lib.bitcode(f);
            }
        }
    }
    // one damaged byte at a time (every 23rd position, three patterns)
    for pos in (0..DATA.len()).step_by(23) {
        for pat in [0x00u8, 0xFF, 0x5A] {
            let mut copy = DATA.to_vec();
            copy[pos] = pat;
            if let Ok(lib) = Library::parse(&copy) {
                for f in &lib.functions {
                    if let Ok(bc) = lib.bitcode(f) {
                        let _ = metadata_strings(bc);
                    }
                }
            }
        }
    }
}

