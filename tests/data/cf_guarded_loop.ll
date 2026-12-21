; guard + rotated loop: the exit block is also reached without the loop
; Made into cf_guarded_loop.bc with: llvm-as-14 cf_guarded_loop.ll -o cf_guarded_loop.bc
target triple = "air64_v28-apple-macosx26.0.0"

define void @K(i32 addrspace(1)* %out, i32 %gid) {
entry:
  %g = icmp ugt i32 %gid, 0
  br i1 %g, label %body, label %done
body:
  %i = phi i32 [ 0, %entry ], [ %inext, %body ]
  %acc = phi i32 [ 0, %entry ], [ %accnext, %body ]
  %accnext = add i32 %acc, %i
  %inext = add i32 %i, 1
  %c = icmp ult i32 %inext, %gid
  br i1 %c, label %body, label %exit
exit:
  br label %done
done:
  %r = phi i32 [ 0, %entry ], [ %accnext, %exit ]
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
