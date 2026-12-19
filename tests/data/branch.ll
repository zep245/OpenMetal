; Shader with an if/else, used to check the "control flow not supported yet" message.
; Made into branch.bc with: llvm-as-14 branch.ll -o branch.bc
target triple = "air64_v28-apple-macosx26.0.0"

define <4 x float> @fs_branch(<4 x float> %pos) {
entry:
  %y = extractelement <4 x float> %pos, i32 1
  %c = fcmp ogt float %y, 1.000000e+02
  br i1 %c, label %a, label %b
a:
  br label %end
b:
  br label %end
end:
  %r = phi float [ 1.000000e+00, %a ], [ 2.000000e+00, %b ]
  %v = insertelement <4 x float> %pos, float %r, i32 0
  ret <4 x float> %v
}

!air.fragment = !{!0}
!0 = !{<4 x float> (<4 x float>)* @fs_branch, !1, !2}
!1 = !{!3}
!3 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!2 = !{!4}
!4 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"pos"}
