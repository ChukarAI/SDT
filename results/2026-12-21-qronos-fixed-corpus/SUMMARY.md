# Fixed corpus, GPTAQ, Qronos and RoleQ session (2026-12-21)

Fixed calibration corpus snapshot with verifiable hash built and both
anchors reproduced exactly: vocab6 0.40526, large bank 0.39871. An
early 0.38042 reading was a TF32 artifact and is invalid.

All three levers rejected as implemented: one-shot GPTAQ best gamma
0.438, Qronos adaptation 0.457, RoleQ scale placement without the rest
of its pipeline 3.24. Best honest point remains 0.38282 from held-out
scale training. Below 0.3 was not reached without QAT.

Next: true sequential block-by-block GPTAQ, or light QAT with sponsor
compute. One-shot forms are closed.
