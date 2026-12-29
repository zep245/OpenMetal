//! Encoder status after a failed command buffer, and timestamp counters.

use openmetal::runtime::*;

fn failing(options: CommandBufferErrorOption) -> CommandBuffer {
    let device = Device::system_default();
    let buffer = device.new_buffer(4, StorageMode::Shared).unwrap();
    let never = device.new_fence();
    let cb = device.new_command_queue().new_command_buffer_with_descriptor(&CommandBufferDescriptor { error_options: options });
    for (label, fail) in [("first", false), ("second", true), ("third", false)] {
        let mut enc = cb.new_blit_command_encoder().unwrap();
        enc.set_label(label);
        enc.insert_debug_signpost(label);
        if fail {
            enc.wait_for_fence(&never);
        }
        enc.fill_buffer(&buffer, 0, 4, 1).unwrap();
        enc.end_encoding();
    }
    cb.commit();
    cb.device().wait_until_idle();
    assert_eq!(cb.status(), CommandBufferStatus::Error);
    cb
}

#[test]
fn a_failure_names_the_encoder() {
    let infos = failing(CommandBufferErrorOption::EncoderExecutionStatus).encoder_infos();
    let states: Vec<_> = infos.iter().map(|i| (i.label.as_deref().unwrap(), i.error_state)).collect();
    use CommandEncoderErrorState::*;
    assert_eq!(states, [("first", Completed), ("second", Faulted), ("third", Pending)]);
    assert_eq!(infos[1].debug_signposts, ["second"]);
}

#[test]
fn encoder_status_is_only_kept_when_asked_for() {
    assert!(failing(CommandBufferErrorOption::None).encoder_infos().is_empty());
}

#[test]
fn timestamps_are_sampled_in_order_and_resolved() {
    let device = Device::system_default();
    let samples = device.new_counter_sample_buffer(3).unwrap();
    let out = device.new_buffer(24, StorageMode::Shared).unwrap();
    let cb = device.new_command_queue().new_command_buffer();
    let mut enc = cb.new_blit_command_encoder().unwrap();
    enc.sample_counters_in_buffer(&samples, 0, true).unwrap();
    enc.sample_counters_in_buffer(&samples, 1, true).unwrap();
    enc.resolve_counters(&samples, 0..3, &out, 0).unwrap();
    assert!(enc.sample_counters_in_buffer(&samples, 3, true).is_err());
    assert!(enc.resolve_counters(&samples, 0..3, &out, 8).is_err());
    enc.end_encoding();
    assert_eq!(samples.resolve_counter_range(0..1).unwrap(), [COUNTER_ERROR_VALUE]);
    cb.commit();
    cb.wait_until_completed();

    let values = samples.resolve_counter_range(0..3).unwrap();
    assert!(values[0] <= values[1]);
    assert_eq!(values[2], COUNTER_ERROR_VALUE);
    assert_eq!(out.read::<u64>().unwrap(), values);
}
