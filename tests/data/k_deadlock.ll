; Threads wait at different kinds of synchronisation (one at a barrier, one at a SIMD sum),
; which can never complete. Used to check that the scheduler reports it.
; Made into k_deadlock.bc with: llvm-as-14 k_deadlock.ll -o k_deadlock.bc
target triple = "air64_v28-apple-macosx26.0.0"

declare void @air.wg.barrier(i32, i32)
declare float @air.simd_sum.f32(float)

define void @k_deadlock(i32 %gid) {
entry:
  %first = icmp eq i32 %gid, 0
  br i1 %first, label %sum, label %wait
sum:
  %s = call float @air.simd_sum.f32(float 1.000000e+00)
  ret void
wait:
  call void @air.wg.barrier(i32 2, i32 1)
  ret void
}

!air.kernel = !{!0}
!0 = !{void (i32)* @k_deadlock, !1, !2}
!1 = !{}
!2 = !{!3}
!3 = !{i32 0, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
