# GSQ dual-plane pilot, 2026-12-23

Qwen3-1.7B, 100 percent T2 coverage, 6-bit asymmetric-clip
vocabulary, 3.962 total bpw. Pilot blocks 0, 9, 18, 27 of 28.
Wall time 156.88 minutes.

Anchors: plain 0.39506 exact, sequential GPTAQ 0.38805 exact,
checkpoint with medqat3 scales 0.35346 against reference
0.35844, drift 0.00498 unexplained. Same-session base 0.35346;
not claimed as a new best point.

| Arm | Block 0 | Block 9 | Block 18 | Block 27 | Gain vs base |
|---|---:|---:|---:|---:|---:|
| Refit only (control) | 0.35346 | 0.35297 | 0.35297 | 0.35297 | 0.00049 |
| GSQ limited scale | 0.34541 | 0.33761 | 0.33721 | 0.33130 | 0.02216 |
| GSQ frozen scale | 0.34028 | 0.32960 | 0.32316 | 0.33285 | 0.02061 |

Gates set in advance: 0.0015 signal, 0.005 full run. Refit
passed neither; both GSQ arms passed both. Only 4 of 28 blocks
trained, no extrapolation. KLD below 0.3 not reached. Full
28-block limited-scale run prepared, waiting on compute quota
reset on 2026-12-26.

By Nikan Wystāf, ChukarAI.
