; a loop with no test in the header: the first thing in it is an if
; Made into cf_header_if.bc with: llvm-as-14 cf_header_if.ll -o cf_header_if.bc
target triple = "air64_v28-apple-macosx26.0.0"

define void @K(i32 addrspace(1)* %out, i32 %gid) {
entry:
  br label %head
head:
  %i = phi i32 [ 0, %entry ], [ %inext, %a ], [ %inext2, %b ]
  %odd = and i32 %i, 1
  %isodd = icmp ne i32 %odd, 0
  br i1 %isodd, label %a, label %b
a:
  %inext = add i32 %i, 2
  %ca = icmp ult i32 %inext, %gid
  br i1 %ca, label %head, label %done
b:
  %inext2 = add i32 %i, 1
  %cb = icmp ult i32 %inext2, %gid
  br i1 %cb, label %head, label %done
done:
  %r = phi i32 [ %inext, %a ], [ %inext2, %b ]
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
