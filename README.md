# Surgical Dual-Ternary (SDT)

**Surgical Dual-Ternary**: keep most weights at 1.58-bit single-ternary (T1) and
surgically add a second ternary plane (T2) only to the most sensitive matrices
or rows, selected by delta-KLD, with elastic INT4 upgrades only where sensitivity demands it.
The dual-ternary part is multiplier-free; INT4 matrices use
integer multiply-accumulate kernels.

**Authors:** Nikan Wystāf, ChukarAI (Chukar Lab)

## Status

Updated 2026-12-27. Measured from real exported files:

| Model | File bytes | KLD from file | Notes |
|---|---:|---:|---|
| Qwen3-1.7B SDT final | 866,497,621 | **0.11878** | 755,179 bytes below Q3_K_S (867,252,800 bytes, recorded KLD 0.19350); perplexity 23.1654 vs teacher 21.1796; MMLU for this final file unmeasured (earlier v3 file: 0.4280) |
| Qwen3-4B SDT | 1,863,284,886 | **0.13384** | Below Q3_K_S byte budget; perplexity 23.4094; MMLU 0.5930 |
| Qwen3-8B SDT | 3,756,496,693 | **0.15283** | Below Q3_K_S byte budget; perplexity 19.1016; MMLU 0.6579 (750/1140). Recorded Q3_K_S control 2026-12-25, not same-session: KLD 0.10398, perplexity 12.0028, MMLU 0.7123, so 8B is still behind that rival |
| Tucy A Chat 4B | 1,999,511,290 | **0.17432 loop2, 0.16797 loop4** | Canonical held-out; identity leakage zero; collapse passed; phone and MLX parity unmeasured |

- KLD below 0.3 is reached at 1.7B, 4B, and 8B. Dual-ternary
  alone stalled above the gate at 1.7B (full sequential GSQ
  0.32450). Elastic allocation, upgrading only the most
  sensitive matrices to GPTQ INT4 under exact byte accounting,
  crossed the gate at 0.29283 with 8 INT4 matrices, and gated
  elastic batches paid for with measured rANS slack, plus
  fresh-session-gated KD, reached the final 0.11878 file.
  Entropy coding changes bytes, not KLD: the entropy-only file
  kept KLD exactly 0.17190 while shrinking from 862,725,635 to
  841,791,187 bytes.
- Honest limits: phone decode measured 6.4 tokens per second
  for the earlier file at checkpoint KLD 0.28205, against
  Q3_K_S at 8.2 on the same phone; the exact packed resident
  file is built but its phone number is unmeasured.
  Same-session Q3_K_S controls beside the 4B and 8B files were
  not rerun. The long-term KLD target of 0.09 is not reached.
  No model is released yet.
- Full paper: [`paper/sdt-paper-draft.md`](paper/sdt-paper-draft.md)

![Qwen3-1.7B size vs KLD](paper/figures/fig9_qwen17_size_kld.png)

![Qwen3-4B and Qwen3-8B SDT files, Qwen3-8B Q3_K_S recorded control 0.10398 not same-session, and Tucy canonical KLD](paper/figures/fig10_8b_tucy.png)

## The idea in one paragraph

Pure 1.58-bit PTQ collapses small, overtrained models, not on prose
perplexity, but on structured outputs (`schema_break`), reasoning termination
(`thinking_burnout`) and agentic loops (`repetition_loop`). Full dual-ternary
on every layer costs ~3.3–3.45 body BPW, where it must compete directly with
mature Q4. SDT spends the second ternary plane only where it matters: layers
are ranked by exact delta-KLD (how much KLD drops when a layer is upgraded
from T1 to T2), and the T2 budget (25–100% of body parameters) is spent
top-down. Scales obey a ratio clamp `0.25 ≤ α2/α1 ≤ 0.44` so the 9 levels
stay distinct. Full spec: [`SDT_SPEC.md`](SDT_SPEC.md).

## Phase-1 headline results (Qwen3-1.7B, INT8 per-token activations)

Best clean run: **Run 2C-Fixed**, matrix granularity, delta-KLD ranking,
fixed GPTQ diffusion, no SwiGLU smoothing, fp16. Full table in
[`results/phase-1/RESULTS.md`](results/phase-1/RESULTS.md);
raw JSON in [`results/phase-1/run2c_fixed.json`](results/phase-1/run2c_fixed.json).

| T2 ratio | Body BPW | SDT KLD (All) | Equal-BPW T1+INT4 KLD | Winner |
|---------:|---------:|--------------:|----------------------:|--------|
| 0%   | 1.732 | 7.543 |, |, |
| 25%  | 2.165 | 3.759 | 4.056 | SDT |
| 35%  | 2.340 | 3.144 | 3.327 | SDT |
| 50%  | 2.597 | 2.433 | **2.035** | **INT4** |
| 75%  | 3.033 | 0.651 | 2.484 | SDT (3.8×) |
| 100% | 3.457 | 0.358 |, |, |

**Read this table honestly:**

- **SDT loses to equal-BPW INT4 at 50% T2** (2.433 vs 2.035). Its advantage
  is layer-set dependent, not uniform, and the "3.8× better at 75%" headline
  is partly because the INT4 baseline *degraded* from 50% to 75%
  (2.035 → 2.484, non-monotonic). The paper reports the inversion; it does
  not claim SDT beats INT4 at every ratio.
- **The 2C-Fixed numbers are KLD-only.** The run used `--no-gen-probes`, so
  there is no generation-probe evidence (schema/burnout/repetition) for the
  fixed-GPTQ numbers.
- **The Phase-1 probe harness itself was broken:** the FP32 teacher loops
  5/6 under it (`repetition_loop` 0.8333), so it cannot distinguish a good
  model from a broken one on repetition. The harness was fixed for SDT+
  (thinking off for direct probes, 768-token caps for reasoning/code).
- **Verdict on pure PTQ: STOP / RETHINK.** Even at 100% T2, KLD is 0.358 -
  far from the ≤0.05–0.10 target. Recovery (SDT+) is the next step, not a
  bigger PTQ sweep.

## Repository contents

| File | What it is |
|---|---|
| [`SDT_SPEC.md`](SDT_SPEC.md) | Technical specification and experimental protocol |
| [`sdt_kaggle_experiment.py`](sdt_kaggle_experiment.py) | Canonical Phase-1 experiment (matrix/row, joint/elastic, delta-KLD ranking, GPTQ diffusion, equal-BPW INT4 baseline). **Do not modify without a decision.** |
| [`sdt_plus_recovery.py`](sdt_plus_recovery.py) | SDT+ recovery v3: Stage A frozen-code KL distillation (scales + row bias + norms) → Stage B block-wise STE code recovery → end-to-end polish. Multi-slice calibration ranking, critical-token-weighted block loss, 2 new probes, marginal-gain curve. See [`docs/sdt_plus_v3_notes.md`](docs/sdt_plus_v3_notes.md). |
| [`collapse_diagnostics.py`](collapse_diagnostics.py) | Generation diagnostics (`schema_break`, `thinking_burnout`, `repetition_loop`, `empty_output`, `token_gibberish`) |
| [`sdt_gptq_audit.py`](sdt_gptq_audit.py) | Forensic audit for the GPTQ diffusion bug found in Run 2C (single-column quantize was an identity function; ~127/128 columns passed through unquantized) and its fix |
| [`build_sdt_plus_notebook.py`](build_sdt_plus_notebook.py) | Builds the Kaggle notebook for the SDT+ run |
| [`results/phase-1/`](results/phase-1/) | Verified Phase-1 tables and raw result JSONs |
| [`docs/engine-design.md`](docs/engine-design.md) | Engine design note (format-first GGUF quant type, fused single-pass kernel, 9-level path at tied ratio 1/3, elastic loading) |

## How to run

```bash
# Fast self-test (CPU, no GPU needed), run before any real run
python sdt_plus_recovery.py --self-test
python sdt_kaggle_experiment.py --self-test

# Phase-1 experiment (needs GPU; 2xT4 on Kaggle was used for Phase 1)
python sdt_kaggle_experiment.py --model Qwen/Qwen3-1.7B --dtype fp32 \
  --act-quant int8_per_token --granularity matrix --mode joint \
  --no-swiglu-smooth --use-gptq-diffusion --t2-ratios 0.0,0.25,0.35,0.50,0.75,1.0

# SDT+ recovery (needs 2 GPUs as written: teacher on cuda:1, student on cuda:0)
python sdt_plus_recovery.py --t2-ratios 0.50,0.75
```

## Quarantine (fail-closed)

Calibration and evaluation use **only public prompts** (inline synthetic
records plus public datasets: wikitext-2, c4, hermes-function-calling,
python-code-instructions, glaive-function-calling-v2). The names of Vibe
Bench's six private suites appear in this repo **only inside the fail-closed
guard lists** (`QUARANTINED_SUITES` in the experiment script and the
diagnostics module) that refuse to run if any of them is used. No item,
prompt, or score from any private suite is in this repository.

## Related work

SDT+ is a composition; the closest neighbours that paper 1 must cite:

- **RoleQ** (arXiv 2610.21808), closest single paper: sparse second ternary
  plane by Fisher saliency + ternary GPTQ + brief scale distillation with
  frozen codes. Differs: sparse per-unit, not dense matrix/row delta-KLD;
  perplexity/MMLU eval, not agent collapse; no Stage-B STE recovery.
- **PTQTP** (arXiv 2509.16989), dual-ternary trit-plane PTQ on all layers.
  No surgical selection, no recovery stage.
- **EfficientQAT** (ACL 2025), block-wise training + end-to-end quant-param
  tuning. Closest cousin of Stage B. Uniform INT2/3/4, not dual-ternary.
- **Norm Tweaking** (AAAI 2024), post-PTQ recovery of normalization weights
  only. Closest cousin of Stage A's norm component.
- **Tied Trit-Planes** (arXiv 2608.08910), ratio-3 uniform 9-level
  quantizer. Prior art for the tied-ratio case of SDT's clamp.

No exact match for the full SDT+ recipe (frozen-code critical-token KL
distillation → block-wise STE code recovery on a surgically selected
dual-ternary grid) was found; all of the above are 2025–2026, so the novelty
window is closing and paper 1 must report perplexity/MMLU alongside
agent-collapse metrics, not only the latter.

## Contact

- Email: nikan@chukarai.cv
- X: [@ChukarAI](https://x.com/ChukarAI) · [@WYSTAF](https://x.com/WYSTAF)

## License

Licensed under the Apache License, Version 2.0. See
[`LICENSE`](LICENSE). Copyright 2026 Nikan Wystāf, ChukarAI.

## Timeline

- 2026-12-06: initial idea brought in from a Gemini session.
- 2026-12-07: SDT project started with the first specification and experiment code.
- 2026-12-20: lightweight recovery probes published (Dynamic KL, Stage B, rotation).
- 2026-12-21: CAT-Q and on-policy session, operating point move to full T2 coverage with compressed vocab, LoRA arms, and on-policy scale training reaching KLD 0.3738 on Qwen3-1.7B.
- 2026-12-24: full sequential GSQ reaches 0.32450 at 1.7B, still above the 0.3 gate.
- 2026-12-25: elastic allocation crosses 0.3 at 1.7B (0.29283, 8 INT4 matrices).
- 2026-12-26: final Qwen3-1.7B file 866,497,621 bytes, KLD from file 0.11878.
- 2026-12-27: Qwen3-4B 0.13384, Qwen3-8B 0.15283, Tucy canonical loop2 0.17432, phone 6.4 tokens per second unpacked, packed unmeasured.

## Future work

SDT for image generation models. The dual-ternary format and surgical
second plane are architecture-agnostic; diffusion transformers are a
planned target after text confirmation and speed measurements, including
small open image models, with fine-tuning and distillation by the
project's designer. This direction was recorded on 2026-12-21.
