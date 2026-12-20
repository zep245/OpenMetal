; A buffer whose metadata says 8 bytes per element but whose type is a 4-byte float.
; Used to check that a layout disagreement is reported. Made with: llvm-as-14 buffer_mismatch.ll -o buffer_mismatch.bc
target triple = "air64_v28-apple-macosx26.0.0"

define void @k_bad(float addrspace(1)* %p, i32 %gid) {
  %i = zext i32 %gid to i64
  %q = getelementptr inbounds float, float addrspace(1)* %p, i64 %i
  store float 1.000000e+00, float addrspace(1)* %q, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{void (float addrspace(1)*, i32)* @k_bad, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"p"}
!4 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
