# Large Hessian and vocab quantizer session (2026-12-21)

Anchor vocab6 0.40526 exact on repeat, zero eval noise. fp16
activations 0.38396, so activation quantization costs about 0.021 KLD.

Large Hessian calibration (45,325 tokens) vocab6: 0.39871. With
asymmetric clip-searched vocab6: 0.39840, best anchor of the session.
Asymmetric clip vocab4: 0.40469 against 0.43345 absmax, a large win.
Scale training on the large bank worsened canonical KLD to 0.44043
despite better held-out, and drift-Hessian closed at 0.42597.

Honest accounting: vocab scale overhead 0.0226 bpw symmetric, 0.0452
asymmetric; total 3.947 bpw symmetric vocab6, 3.970 asymmetric.

Warning: the streaming calibration corpus is not fixed between runs;
the large-bank anchor moved from 0.39871 to 0.41327 on rerun, so
differences near 0.015 are not yet reliable. Fixing the corpus is the
next step before further claims. Best honest point remains 0.38282.
Below 0.3 was not reached without QAT in this session.
