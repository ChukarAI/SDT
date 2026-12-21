# CAT-Q, bias correction, and on-policy probes (2026-12-21)

Student: Qwen3-1.7B, Surgical Dual-Ternary (SDT) at 75% T2, body 3.0355 bpw,
total 3.6623 bpw, int8 activations, no LoRA. Calibration: 192 real sequences
(WikiText, C4, Hermes function calling, Python code, Glaive function calling)
plus 60 structured teacher traces (math, code, JSON, logic) from a larger
same-family model. Evaluation: KLD on general, json_tool, and long_ctx slices,
judged only against the same-session PTQ anchor. Win gate: improvement above
0.002 KLD.

## Results

| Stage | KLD | Verdict |
|---|---|---|
| PTQ anchor, 75% T2 | 0.69633 | Same-session baseline. Drift 0.0313 vs the 0.72763 reference, health gate pass |
| Bias correction, best of 6 held-out-selected variants | 0.74747 | Rejected. Per-layer validation improved, end-to-end compounding destroyed it. Full shrink variant reached 26.40 |
| Official CAT-Q checkpoint, evaluated under our protocol | 0.85330 | Pure ternary, body 2.125 bpw, FP16 activations. Slices: general 1.250, json_tool 1.868, long_ctx 0.399. Lower bpw than SDT, higher KLD, no headroom shown on this metric |
| CAT-Q style modulation, run 1 (FP proxy, lr 0.001, 12 epochs) | 0.95048 | No gain. Step 0 already 0.937, initial flip rates T1 12.5%, T2 20.9% |
| CAT-Q style modulation, run 2 (PTQ reconstruction proxy, flip 0, lr 0.001, 60 epochs, 192 sequences) | 0.69954 | No gain. Windows worsened held-out, soft fallback fired, rollback to step 0 |
| CAT-Q style modulation, run 3 (lr 0.0001) | 0.73922 | No gain. Held-out improved 2.467 to 2.379, canonical KLD got worse |
| On-policy pilot (160 prompts, student prefixes, teacher continuations, lr scales 5e-6, norms 2.5e-6) | 0.68815 | Win on this run, delta -0.00818, best step 100, held-out 2.458 to 2.406 |
| On-policy round 2 (480 examples, 600 steps planned) | 0.69969 | Held-out best 2.393, canonical worse than PTQ. Pilot win did not replicate |
| On-policy round 3 (half learning rate) | 0.72090 | No gain |

## Reading

CAT-Q training code is not released, so the modulation arms are our
reimplementation from the paper and the published config, without the r=64
LoRA present in that config. Under this budget, CAT-Q style modulation and
bias correction as formulated are closed: neither beat same-session PTQ in
any run.

On-policy distillation is the only arm that ever beat PTQ, and only once.
The held-out signal was real across runs, but it did not transfer to
canonical KLD reliably. Continuing this path without changing the data or
selecting on a larger criterion is not justified by these numbers.

Together with the 2026-12-20 probes (Dynamic KL, Stage B STE, forward-KL
control, rotation), every lightweight recovery path we have tried is now
documented as no-gain or non-replicating at 75% T2 on Qwen3-1.7B. The SDT
format itself still beats equal-bpw INT4 at this ratio by a wide margin.
The next step this evidence supports is full QAT with serious compute, or a
structural change to the second plane, not another lightweight recovery run.

## Files

- `arm1_ptq.json`: PTQ anchor
- `arm2_bias.json`: bias correction variants
- `catq_checkpoint_anchor.json`: official CAT-Q checkpoint under our protocol
- `catq_run1.json`, `catq_run2.json`, `catq_run3.json`: modulation runs
- `onpolicy_pilot.json`, `onpolicy_round2.json`, `onpolicy_round3.json`: on-policy runs
