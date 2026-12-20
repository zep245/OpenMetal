; Kernel over an array of structs with 3-component vectors (16-byte aligned, 48-byte elements):
;   struct P { float3 pos; float3 vel; float mass; };   pos += vel * mass
; Made into k_struct.bc with: llvm-as-14 k_struct.ll -o k_struct.bc
target triple = "air64_v28-apple-macosx26.0.0"

%struct.P = type { <3 x float>, <3 x float>, float }

define void @k_struct(%struct.P addrspace(1)* %ps, i32 %gid) {
  %g = zext i32 %gid to i64
  %pos = getelementptr inbounds %struct.P, %struct.P addrspace(1)* %ps, i64 %g, i32 0
  %vel = getelementptr inbounds %struct.P, %struct.P addrspace(1)* %ps, i64 %g, i32 1
  %ms = getelementptr inbounds %struct.P, %struct.P addrspace(1)* %ps, i64 %g, i32 2
  %p = load <3 x float>, <3 x float> addrspace(1)* %pos, align 16
  %v = load <3 x float>, <3 x float> addrspace(1)* %vel, align 16
  %s = load float, float addrspace(1)* %ms, align 4
  %i0 = insertelement <3 x float> undef, float %s, i32 0
  %sp = shufflevector <3 x float> %i0, <3 x float> undef, <3 x i32> zeroinitializer
  %mul = fmul <3 x float> %v, %sp
  %np = fadd <3 x float> %p, %mul
  store <3 x float> %np, <3 x float> addrspace(1)* %pos, align 16
  ret void
}

!air.kernel = !{!0}
!0 = !{void (%struct.P addrspace(1)*, i32)* @k_struct, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 48, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"P", !"air.arg_name", !"ps"}
!4 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"gid"}
