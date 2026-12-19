; Hand written shader in the style of Apple AIR, used to test more instructions.
; Made into ops.bc with: llvm-as-14 ops.ll -o ops.bc
target triple = "air64_v28-apple-macosx26.0.0"

declare float @air.fast_sqrt.f32(float)
declare <4 x float> @llvm.fmuladd.v4f32(<4 x float>, <4 x float>, <4 x float>)
declare float @air.dot.v4f32(<4 x float>, <4 x float>)
declare <4 x float> @air.saturate.v4f32(<4 x float>)

define <4 x float> @fs_ops(<4 x float> %pos, <4 x float> %col, i1 %front) {
  %x = extractelement <4 x float> %col, i32 0
  %s = call float @air.fast_sqrt.f32(float %x)
  %n = fneg float %s
  %c = fcmp olt float %x, 5.000000e-01
  %sel = select i1 %c, float %s, float %n
  %i = fptosi float %sel to i32
  %f = sitofp i32 %i to float
  %ins = insertelement <4 x float> %col, float %f, i32 2
  %m = call <4 x float> @llvm.fmuladd.v4f32(<4 x float> %ins, <4 x float> %pos, <4 x float> %col)
  %sh = shufflevector <4 x float> %m, <4 x float> %col, <4 x i32> <i32 3, i32 2, i32 5, i32 0>
  %b = icmp slt i32 %i, 3
  %b2 = and i1 %b, %front
  %z = zext i1 %b2 to i32
  %zf = uitofp i32 %z to float
  %d = call float @air.dot.v4f32(<4 x float> %sh, <4 x float> %col)
  %sat = call <4 x float> @air.saturate.v4f32(<4 x float> %sh)
  %ins2 = insertelement <4 x float> %sat, float %zf, i32 1
  %ins3 = insertelement <4 x float> %ins2, float %d, i32 3
  ret <4 x float> %ins3
}

!air.fragment = !{!0}
!0 = !{<4 x float> (<4 x float>, <4 x float>, i1)* @fs_ops, !1, !2}
!1 = !{!3}
!3 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!2 = !{!4, !5, !6}
!4 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"pos"}
!5 = !{i32 1, !"air.fragment_input", !"generated(5colorDv4_f)", !"air.center", !"air.flat", !"air.arg_type_name", !"float4", !"air.arg_name", !"col"}
!6 = !{i32 2, !"air.front_facing", !"air.arg_type_name", !"bool", !"air.arg_name", !"front"}
