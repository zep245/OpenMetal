; two nested loops
; Made into cf_nested_loops.bc with: llvm-as-14 cf_nested_loops.ll -o cf_nested_loops.bc
target triple = "air64_v28-apple-macosx26.0.0"

define void @K(i32 addrspace(1)* %out, i32 %gid) {
entry:
  br label %outer
outer:
  %i = phi i32 [ 0, %entry ], [ %inext, %outer_latch ]
  %total = phi i32 [ 0, %entry ], [ %t2, %outer_latch ]
  %oc = icmp ult i32 %i, %gid
  br i1 %oc, label %inner, label %done
inner:
  %j = phi i32 [ 0, %outer ], [ %jnext, %inner ]
  %s = phi i32 [ %total, %outer ], [ %snext, %inner ]
  %snext = add i32 %s, %j
  %jnext = add i32 %j, 1
  %ic = icmp ult i32 %jnext, %i
  br i1 %ic, label %inner, label %outer_latch
outer_latch:
  %t2 = phi i32 [ %snext, %inner ]
  %inext = add i32 %i, 1
  br label %outer
done:
  %r = phi i32 [ %total, %outer ]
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
