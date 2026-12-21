# SDT Probe results, 2026-12-20

2xL40S on-demand, started 09:09 Tehran.


## Run 1 (crashed)
v2.13 Stage A and v2.14 Stage B both crashed at Triton compile: missing
Python headers on VM. Fixed with python3-dev + build-essential (see
setup notes). Stage B blocks had already finished before the polish
crash: MSE down on every block, code movement 17-20% sign-flip.

## Run 2 (completed)
- v2.13 Stage A Dynamic KL, 200 steps, lr 5e-5/2.5e-5:
  - 50% T2: PTQ KLD 1.58097 -> Stage A 2.40028 (worse)
  - 75% T2: PTQ KLD 0.72821 -> Stage A 0.92147 (worse)
- v2.14 Stage B, 75% T2, 120 steps/block, lr_block 2e-5:
  - PTQ KLD 0.72763 -> Stage B 1.07116 (worse)
  - All 28 blocks MSE down; sign-flip 16.6-20.4%, L1 latent 0.66-1.04%,
    zero ratio up ~1-3 pts. No deadzone trapping.
  - Polish KL 1.94 -> 1.57 -> 1.79 -> 1.42 (unstable)

## Run 3 (forward KL control, v2.9 recipe)
- v2.13 Stage A forward KL, 50 steps, lr 2e-4/1e-4, 75% T2:
  - PTQ KLD 0.72763 -> Stage A 0.85838 (worse)
  - Training KL rose 2.39 -> 2.62 by step 40.
- v2.9 success (0.809 -> 0.740) did not reproduce.

## Verdict
All three lightweight recovery paths made KLD worse than same-run PTQ.
Codes move and block MSE improves, but gains do not transfer to KLD.
Problem is objective/data, not deadzone. Lightweight recovery closed for
now; keep remaining compute credit as reserve. Publish negative result.
