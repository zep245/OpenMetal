; if/else where both sides return
; Made into cf_both_return.bc with: llvm-as-14 cf_both_return.ll -o cf_both_return.bc
target triple = "air64_v28-apple-macosx26.0.0"

define void @K(i32 addrspace(1)* %out, i32 %gid) {
entry:
  %c = icmp ult i32 %gid, 4
  br i1 %c, label %a, label %b
a:
  %g64 = zext i32 %gid to i64
  %p = getelementptr inbounds i32, i32 addrspace(1)* %out, i64 %g64
  store i32 1, i32 addrspace(1)* %p, align 4
  ret void
b:
  %g64b = zext i32 %gid to i64
  %pb = getelementptr inbounds i32, i32 addrspace(1)* %out, i64 %g64b
  store i32 2, i32 addrspace(1)* %pb, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{void (i32 addrspace(1)*, i32)* @K, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!4 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
