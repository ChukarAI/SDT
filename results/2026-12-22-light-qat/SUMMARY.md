# Light QAT scale and norm sessions, Qwen3-1.7B, 2026-12-22

By Nikan Wystaf, ChukarAI. Each arm judged against its same-session
anchor, win gate 0.002 KLD, held-out checkpoint selection, TF32 off.

| Arm | KLD | Anchor | Note |
|---|---:|---:|---|
| qat1 anchor vocab6 absmax, 3.9393 total bpw | 0.39594 | - | |
| qat2 anchor vocab6 asym_clip, 3.9619 total bpw | 0.39506 | 0.39594 | delta -0.00088, below win gate |
| qat3 scales base900, reduced token budget | **0.38144** | 0.39506 | best held-out step 300, stopped 500, best honest 1.7B point |
| qat4 scales lowlr900 | - | 0.39506 | GPU out of memory, no measurement |
| qat5 scales base1800 | - | 0.39506 | GPU out of memory, no measurement |
| qat6 scales aux900 | - | 0.39506 | GPU out of memory, no measurement |
| qat3b scales base900, larger token budget | 0.38913 | 0.39506 | best held-out step 650, stopped 850, worse than qat3 |
| qat5b scales base1800, larger token budget | 0.40549 | 0.39506 | best held-out step 500, stopped 700, worse than anchor |

Honest notes: 0.38144 improves the previous best honest point
0.38282 by only 0.00138, below the 0.002 win gate against that
point; it is a clear win against its own session anchor. More
tokens and a longer schedule did not help. Held-out selection ranks
checkpoints inside an arm but does not reliably rank arms. The
below-0.3 gate on Qwen3-1.7B is still not reached.

Lost run: the first full-token attempt died at step 500 of 900
after a connectivity drop and kernel stop, best held-out 0.98027,
snapshot only in memory, arm lost, only the two anchor records
survived. The rerun completed as qat3b. Later runs checkpoint every
50 steps and back up after every arm.
