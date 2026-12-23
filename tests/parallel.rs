//! Running threadgroups on several threads gives the same results as one thread.

use openmetal::cpu::*;
use openmetal::ir::{EntryPoint, Module};
use openmetal::metallib::Library;
use std::collections::HashMap;

fn load(data: &[u8], name: &str) -> (Module, EntryPoint) {
    let lib = Library::parse(data).unwrap();
    let f = lib.functions.iter().find(|f| f.name == name).unwrap();
    let m = Module::from_bitcode(lib.bitcode(f).unwrap()).unwrap();
    let e = m.entry_points().into_iter().find(|e| e.name == name).unwrap();
    (m, e)
}

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn floats(b: &[u8]) -> Vec<f32> {
    b.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn add(threads: u32, n: usize, out_len: usize) -> Result<Vec<f32>, String> {
    let (m, e) = load(include_bytes!("data/samples/07_compute.metallib"), "k_add");
    let a: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..n).map(|i| 1000.0 - i as f32 * 0.25).collect();
    let mut bufs = BufferSpace {
        data: vec![bytes(&a), bytes(&b), vec![0u8; out_len * 4]],
        slots: HashMap::from([(0, 0), (1, 1), (2, 2)]),
        threads,
        ..Default::default()
    };
    let d = Dispatch { threadgroups: [n.div_ceil(64) as u32, 1, 1], threads_per_threadgroup: [64, 1, 1], grid_threads: Some([n as u32, 1, 1]) };
    dispatch_compute(&m, &e, &mut bufs, &HashMap::new(), &d).map_err(|e| e.to_string())?;
    Ok(floats(&bufs.data[2]))
}

#[test]
fn many_threadgroups_give_the_same_result() {
    // 50001 is not a multiple of 64: the last threadgroup is smaller
    let n = 50_001;
    let one = add(1, n, n).unwrap();
    let four = add(4, n, n).unwrap();
    assert_eq!(one, four);
    for i in [0, 1, 63, 64, 12345, n - 1] {
        assert_eq!(four[i], i as f32 + 1000.0 - i as f32 * 0.25);
    }
    // more workers than threadgroups is fine too
    assert_eq!(add(64, n, n).unwrap(), one);
}

#[test]
fn an_error_in_a_worker_is_reported() {
    // the output buffer is half as long as it needs to be: the later threadgroups fail
    let n = 50_000;
    assert!(add(1, n, n / 2).is_err());
    let err = add(4, n, n / 2).unwrap_err();
    assert!(err.contains("outside") || err.contains("range") || err.contains("bounds"), "{err}");
}

#[test]
fn threadgroup_memory_and_barriers_in_parallel() {
    let (m, e) = load(include_bytes!("data/samples/12_threadgroup_reduce.metallib"), "k_reduce");
    let groups = 128usize;
    let input: Vec<f32> = (0..groups * 64).map(|i| (i % 17) as f32).collect();
    let run = |threads: u32| {
        let mut bufs = BufferSpace {
            data: vec![bytes(&input), vec![0u8; groups * 4]],
            slots: HashMap::from([(0, 0), (1, 1)]),
            threads,
            ..Default::default()
        };
        bufs.group.arg_sizes.insert(0, 64 * 4);
        let d = Dispatch { threadgroups: [groups as u32, 1, 1], threads_per_threadgroup: [64, 1, 1], grid_threads: None };
        dispatch_compute(&m, &e, &mut bufs, &HashMap::new(), &d).unwrap();
        floats(&bufs.data[1])
    };
    let one = run(1);
    assert_eq!(run(4), one);
    let want: f32 = (0..64).map(|i| (i % 17) as f32).sum();
    assert_eq!(one[0], want);
}

#[test]
fn device_atomics_stay_correct() {
    // atomics need shared memory, so these kernels are not split across threads
    let (m, e) = load(include_bytes!("data/samples/13_atomics.metallib"), "k_atomics");
    let n = 20_000usize;
    let vals: Vec<i32> = (0..n).map(|i| (i % 101) as i32 - 50).collect();
    let mut bufs = BufferSpace {
        data: vec![vec![0u8; 4], [0i32, i32::MIN, i32::MAX].iter().flat_map(|x| x.to_le_bytes()).collect(), vals.iter().flat_map(|x| x.to_le_bytes()).collect()],
        slots: HashMap::from([(0, 0), (1, 1), (2, 2)]),
        threads: 4,
        ..Default::default()
    };
    let d = Dispatch { threadgroups: [n.div_ceil(64) as u32, 1, 1], threads_per_threadgroup: [64, 1, 1], grid_threads: Some([n as u32, 1, 1]) };
    dispatch_compute(&m, &e, &mut bufs, &HashMap::new(), &d).unwrap();
    assert_eq!(u32::from_le_bytes(bufs.data[0][..4].try_into().unwrap()), n as u32);
    let stats: Vec<i32> = bufs.data[1].chunks(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(stats, vec![vals.iter().sum::<i32>(), 50, -50]);
}
