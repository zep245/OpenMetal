; loop with continue and break
; Made into cf_break_continue.bc with: llvm-as-14 cf_break_continue.ll -o cf_break_continue.bc
target triple = "air64_v28-apple-macosx26.0.0"

define void @K(i32 addrspace(1)* %out, i32 %gid) {
entry:
  br label %head
head:
  %i = phi i32 [ 0, %entry ], [ %inext, %latch ]
  %acc = phi i32 [ 0, %entry ], [ %accnext, %latch ]
  %c = icmp ult i32 %i, 100
  br i1 %c, label %body, label %done
body:
  %odd = and i32 %i, 1
  %isodd = icmp ne i32 %odd, 0
  br i1 %isodd, label %skip, label %check
check:
  %big = icmp ugt i32 %acc, %gid
  br i1 %big, label %done, label %add
add:
  %a2 = add i32 %acc, %i
  br label %latch
skip:
  br label %latch
latch:
  %accnext = phi i32 [ %a2, %add ], [ %acc, %skip ]
  %inext = add i32 %i, 1
  br label %head
done:
  %r = phi i32 [ %acc, %head ], [ %acc, %check ]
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
