# SDT Phase-1 Results (verified)

Model: **Qwen/Qwen3-1.7B**. Activations: **INT8 per-token** in every run below
(unless stated). Eval slices: general (275 tokens), json_tool (350 tokens),
long_ctx (1022 tokens). KLD is forward KL vs the FP reference, teacher-forced.

> **How to read this file.** Every number below was read directly from the
> raw result JSONs in this directory (`run2c_fixed.json`, `run2b.json`).
> Nothing here is a relayed or rounded claim.

## Run 2C-Fixed — the clean Phase-1 ceiling

Config: fp16, `int8_per_token`, matrix, joint, `delta_kld` ranking,
`--use-gptq-diffusion`, `--no-swiglu-smooth`, `--no-gen-probes`,
ratios `0.0, 0.25, 0.35, 0.50, 0.75, 1.0`, INT4 equal-BPW baseline on.
JSON timestamp `2026-12-07T19:48:00Z`. Wall time 10.0 min (quantize 355.9 s
over 196 layers). Peak CPU RAM 25.47 GiB. **Peak VRAM was never measured**
(nvidia-smi logged 0/0 before and after; no in-process hook) — do not quote
a VRAM number for this run.

Script verdict: **STOP / RETHINK PTQ** — "Even high-ratio Dual-Ternary
exceeded 0.08 KLD under pure PTQ."

| Run | Body BPW | Total BPW | Est MB | KLD All | General | JSON | Long | p99 | Same Top-P | Top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SDT 0% | 1.732 | 2.594 | 532.1 | 7.54330 | 6.846 | 4.26186 | 8.85482 | 26.59401 | 0.1973 | 0.2927 |
| SDT 25% | 2.165 | 2.950 | 605.0 | 3.75876 | 4.401 | 2.39358 | 4.05339 | 14.75788 | 0.3242 | 0.5458 |
| INT4 eq 25% | 2.163 | 2.947 | 604.5 | 4.05625 | 4.460 | 2.34965 | 4.53205 | 16.64715 | 0.2999 | 0.5033 |
| SDT 35% | 2.340 | 3.092 | 634.3 | 3.14426 | 3.689 | 1.73968 | 3.47857 | 14.43065 | 0.3928 | 0.6023 |
| INT4 eq 35% | 2.342 | 3.095 | 634.8 | 3.32662 | 4.133 | 1.98464 | 3.56929 | 14.63501 | 0.3692 | 0.5914 |
| SDT 50% | 2.597 | 3.303 | 677.4 | 2.43349 | 3.268 | 1.31500 | 2.59202 | 14.13032 | 0.4760 | 0.7080 |
| INT4 eq 50% | 2.597 | 3.304 | 677.6 | 2.03495 | 2.934 | 1.33090 | 2.03411 | 11.53244 | 0.5228 | 0.7565 |
| SDT 75% | 3.033 | 3.660 | 750.7 | 0.65112 | 1.573 | 0.51759 | 0.44885 | 6.01668 | 0.7583 | 0.9235 |
| INT4 eq 75% | 3.025 | 3.653 | 749.3 | 2.48406 | 3.295 | 1.64558 | 2.55303 | 12.39311 | 0.4529 | 0.6624 |
| SDT 100% | 3.457 | 4.007 | 821.9 | 0.35755 | 0.781 | 0.42072 | 0.22188 | 5.27434 | 0.8294 | 0.9617 |

**The 50% inversion.** At equal BPW, INT4 beats SDT at 50% on All (2.035 vs
2.433), General, Long, Top-P and Top-5 — SDT still wins the JSON slice
narrowly (1.315 vs 1.331). SDT wins narrowly at 25%/35% on All and wins
**every** slice at 75%. The INT4 baseline is non-monotonic: worse 50%→75%
here (2.035→2.484) and worse 15%→25% in Run 2B (5.746→8.170). SDT's All-KLD
is monotonic. SDT's advantage is layer-set dependent, not uniform.

**Confound to disclose.** The surgical plan is chosen from 350 JSON tokens
only (`rank_layers_by_delta_kld` scores on the `json_tool` slice), and the
INT4 baseline reuses SDT's plan (same layers, INT4 instead of T2) — so plan
instability infects the baseline too. The paper must disclose this; a later
cycle should give the baseline its own ranking.

**No generation evidence.** This run used `--no-gen-probes`, so the "clean
ceiling" is KLD-only. Schema/burnout/repetition for 2C-Fixed were never
measured.

Top-10 delta-KLD layers (from the JSON, `[name, score]`):

1. `model.layers.0.self_attn.v_proj` — 0.145510
2. `model.layers.27.mlp.up_proj` — 0.081360
3. `model.layers.19.self_attn.k_proj` — 0.081130
4. `model.layers.16.mlp.up_proj` — 0.058390
5. `model.layers.3.self_attn.k_proj` — 0.056900
6. `model.layers.0.mlp.up_proj` — 0.055990
7. `model.layers.0.mlp.down_proj` — 0.050830
8. `model.layers.21.self_attn.k_proj` — 0.048670
9. `model.layers.21.mlp.down_proj` — 0.047520
10. `model.layers.5.mlp.down_proj` — 0.044990

## Run 2B — matrix + delta_kld, plain quantization (no GPTQ)

JSON timestamp `2026-12-07T03:54:50Z`. Same config as 2C-Fixed except no
GPTQ diffusion. This was the best pre-GPTQ run and the reason the GPTQ
combination was tried.

| Run | Body BPW | KLD All | General | JSON | Long | Top-5 |
|---|---:|---:|---:|---:|---:|---:|
| SDT 0% | 1.732 | 8.895 | 7.268 | 8.970 | 9.308 | 0.0905 |
| SDT 15% | 2.001 | 6.784 | 5.627 | 5.858 | 7.412 | 0.2125 |
| INT4 eq 15% | 1.998 | 5.746 | 5.168 | 5.618 | 5.945 | 0.3078 |
| SDT 25% | 2.163 | 5.285 | 5.100 | 4.873 | 5.476 | 0.3230 |
| INT4 eq 25% | 2.170 | 8.170 | 6.251 | 6.559 | 9.238 | 0.1937 |
| SDT 35% | 2.350 | 4.084 | 4.293 | 4.031 | 4.045 | 0.4857 |
| INT4 eq 35% | 2.354 | 5.853 | 5.445 | 5.216 | 6.181 | 0.3260 |
| SDT 50% | 2.599 | 2.144 | 3.298 | 2.500 | 1.712 | 0.6837 |
| INT4 eq 50% | 2.612 | 4.008 | 4.628 | 4.207 | 3.773 | 0.4863 |
| SDT 75% | 3.035 | 0.950 | 1.875 | 1.170 | 0.626 | 0.8840 |
| INT4 eq 75% | 3.025 | 2.089 | 3.279 | 3.162 | 1.401 | 0.7523 |
| SDT 100% | 3.457 | 0.492 | 0.730 | 0.612 | 0.387 | 0.9514 |

Row granularity (Run 2A, same sweep) lost to INT4 on All at every ratio
15–75% and is not the recommended path; its JSON is not included here.

## Run 1 — matrix, joint, INT8, smoothing ON (the failure that taught us)

KLD All: 0% 9.865, 25% 7.981, 35% 4.730, 50% 2.381, 75% 1.508,
**100% 6.605** — the 75%→100% jump was the smoking gun. Cause (forensic
diagnostics A/B/C): SwiGLU smoothing on `model.layers.2.mlp.down_proj`
(`max_row_bias=95.24`; T2 `relL2=15.92` vs T1 `0.55`). Disabling smoothing
dropped 100% T2 KLD from 6.5695 to 0.4815 (13.6×). Smoothing stays OFF in
all later runs. `schema_break` 67%; `repetition_loop` 67–100%.

**The FP reference itself loops 5/6.** Run 1 is the only file with
generation-probe data, and its `fp_reference_generation` (FP32 teacher under
the Phase-1 harness) is flagged 5/6, all `repetition_loop` (0.8333). The
teacher repeats the tool call and continues with a fake `User:` turn until
the 384-token cap. The Phase-1 harness cannot distinguish a good model from
a broken one on repetition — the probe fix in SDT+ v2/v3 was necessary, not
cosmetic.

## The GPTQ bug (Run 2C, buggy)

The first GPTQ run looked like a GO: KLD flat ~0.03 from 0% to 100%. It was
a bug: `gptq_block_diffuse` quantized single `[O,1]` columns with
`group_size=128`, and with `use_row_bias=True` the beta absorbed the column
— an identity function. ~127/128 columns passed through unquantized. The
audit (`sdt_gptq_audit.py`) confirmed `max|diff| = 0.0`, 128 unique floats
per 128-group, discreteness fraction 0.0. The fix fits a frozen grid once
per 128-column block (T1 3 levels, T2 9 levels, INT4 16 levels) and snaps
only to it; Gate 1 passed 100% (≤3/≤9/≤16 levels, discreteness 1.0).
Run 2C-Fixed above is the post-fix result.

## What is NOT here

- No SDT+ recovery results (run pending).
- No generation probes for 2A/2B/2C/2C-Fixed (all `--no-gen-probes`).
- No wall-time or peak-RAM/VRAM fields in any experiment JSON (resource
  numbers live in run logs/messages, not in these files).
