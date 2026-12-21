; if/else with a phi at the join
; Made into cf_ifelse.bc with: llvm-as-14 cf_ifelse.ll -o cf_ifelse.bc
target triple = "air64_v28-apple-macosx26.0.0"

define void @K(i32 addrspace(1)* %out, i32 %gid) {
entry:
  %c = icmp ult i32 %gid, 4
  br i1 %c, label %a, label %b
a:
  %x = add i32 %gid, 100
  br label %end
b:
  %y = mul i32 %gid, 3
  br label %end
end:
  %r = phi i32 [ %x, %a ], [ %y, %b ]
  %g64 = zext i32 %gid to i64
  %p = getelementptr inbounds i32, i32 addrspace(1)* %out, i64 %g64
  store i32 %r, i32 addrspace(1)* %p, align 4
  ret void
}

!air.kernel = !{!0}
!0 = !{void (i32 addrspace(1)*, i32)* @K, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!4 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
