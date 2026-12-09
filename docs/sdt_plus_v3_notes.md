# SDT+ v3 Change Notes (2026-12-09)

Implemented in `sdt_plus_recovery.py` ONLY. No notebook rebuild, no Kaggle
push, no cron. `sdt_kaggle_experiment.py` and `collapse_diagnostics.py`
verified byte-identical afterwards (see hashes below).

## Baseline / result

- v2: `sdt_plus_recovery.py` 2040 lines, sha256 prefix `4039c80bb47df2f6`
- v3: `sdt_plus_recovery.py` 2489 lines, sha256 prefix `a94f4edc70339856`
- `sdt_kaggle_experiment.py`: prefix `087b2d13c5fbb0e4` — UNCHANGED
- `collapse_diagnostics.py`: prefix `43cfde373ac93d16` — UNCHANGED

## What changed

### 1. Multi-slice calibration ranking (default)

New functions (placed in a `v3: multislice calibration ranking +
marginal-gain curve` section before `_sdt_cfg`):

- `RANK_SLICE_WEIGHTS = {"json_tool": 0.5, "general": 0.25, "long_ctx": 0.25}`
- `RANK_CALIB_COUNTS = {"json_tool": 3, "general": 3, "long_ctx": 2}`
- `blended_kld(by_slice, weights=None)` — pure helper; blends per-slice
  `kld_mean` with the weights above; missing slices renormalize over
  the slices present; raises `ValueError` on empty input.
- `build_ranking_calibration_slices(eval_slices, gen_probes, seed=42)` —
  builds the 3 ranking slices from (a) the public inline calibration
  records (`build_public_calibration_samples`: general 4, json_tool 4,
  code 2, long_ctx 2) and (b) small streamed sets from the SAME public
  sources as the recovery corpus (wikitext 8 + c4 8 general, hermes 4 +
  glaive 4 json_tool; long_ctx = the 2 longest streamed general texts).
  NEVER from `build_public_eval_kld_slices`. Counts mirror the held-out
  eval slices (3/3/2). Each streamed source failure falls back cleanly
  to the inline records (which alone cover all counts, so this works
  fully offline). Asserts zero exact overlap vs eval slices/probes
  (`assert_zero_overlap`) and runs the fail-closed quarantine guard
  (`assert_public_calibration_records`) on the result.
- `rank_layers_by_delta_kld_multislice(model, calib_cache, t1_bank, t2_bank, weights=None)` —
  mirrors the experiment file's `rank_layers_by_delta_kld` downgrade
  loop exactly (start at 100% T2 via `apply_plan_to_model` — newly added
  to the recovery file's import list — downgrade one layer at a time,
  exact delta-KLD), but scores each layer by the blended KLD over the
  calibration cache instead of the json_tool held-out eval slice alone.
  Returns the same `Dict[str, float]` shape, so `build_surgical_plan`
  works unchanged.
- `PlusConfig.ranking: str = "multislice"`; CLI `--ranking {json,multislice}`
  (default `multislice`). `--ranking json` calls the original
  `rank_layers_by_delta_kld(student, ref_cache, ...)` — the exact v2
  behavior, kept for comparability only.
- In `run_recovery` [6/8]: the multislice branch builds the ranking
  slices + calibration cache with `collect_reference_logits(teacher,
  tokenizer, rank_slices, max_len=512)` and frees the cache right after
  ranking (`del rank_cache; gc.collect()`).

### 2. Critical-token-weighted block MSE in Stage B

- New pure helper `_weighted_mse(y_hat, y, w)`: renormalizes per-token
  weights `w [B, T]` to mean 1.0 over the batch, then weighted mean
  squared error.
- `train_one_block`: computes `cap_ids` (same `tokenize_batch` call
  signature as `capture_block_io`, so the `[N, T]` weights align with
  the `[N, T, H]` hidden states) and `tok_w =
  compute_critical_token_weights(cap_ids, tokenizer, boost=cfg.kl_boost)`
  once per block; the training loop now uses
  `loss = _weighted_mse(yb_hat, yb, tok_w[idx])`.
- Unchanged: capture, STE, hard_snap, discreteness checks, checkpoints.
  `mse_before` / `mse_after` stay PLAIN MSE so they remain comparable
  to v2 logs. Return dict gains `loss_weighting` and
  `weighted_loss_last`.

### 3. Two new generation probes + teacher gate 0/8

- `build_chat_probes` now returns 8 probes (docstring updated):
  - `tool_multiturn` — 3-turn tool-use conversation rendered as a
    messages list (system, user asks, assistant history tool-call JSON,
    user returns the tool result `{"temperature": 18, "unit": "C"}`),
    `enable_thinking=False`, `max_new_tokens=768`, `expect_json=True`,
    `required_fields=("answer",)`, `suite_id="bfcl_public_probe"`.
    Only the final answer is generated and scored.
  - `stop_discipline` — "Answer with exactly one word and then stop
    immediately", `enable_thinking=False`, `max_new_tokens=256`,
    `expect_json=False`, `suite_id="general_public_probe"`. Scored on
    `repetition_loop` / `empty_output` tags plus `n_gen_tokens` and
    `finish_reason` (`"stop"` = stopped promptly, `"length"` = rambled
    to the cap).
- New constants `ORIGINAL_PROBE_IDS` (the 6 Phase-1 ids),
  `NEW_PROBE_IDS` (the 2 v3 ids), `GATE_TAGS =
  ("schema_break", "empty_output", "repetition_loop")`.
- New `teacher_gate_report(gen)`: counts per tag, split original-6 vs
  new-2, with per-probe details. The gate is **0/8 total = original 6
  at 0/6 PLUS new 2 at 0/2**; the original 0/6 gate is NOT redefined
  (stated in the function's docstring, the report dict `"note"`, and
  the Markdown section). `passed` requires 0 bad tags AND n=6 AND n=2.
- `run_recovery` computes the gate on the FP16 teacher probes, prints
  it in the log, and stores it in `sdt_plus_results.json` under
  `"teacher_gate"`. `render_plus_report` renders a "Teacher Acceptance
  Gate (v3: 0/8 total)" section (guarded by key presence).
- NOTE: the gate is reported, not enforced — the run does NOT abort on
  gate failure, matching v2's procedural gate (enforce when results
  arrive).

### 4. Marginal-gain ranking curve (reporting only)

- New pure function `ranking_curve(layer_scores, layer_shapes)`:
  layers sorted by score desc; cumulative delta-KLD vs upgraded
  body-parameter fraction; elbow = first fraction where marginal gain
  falls below 10% of the initial marginal gain, reported BOTH as gain
  per body parameter (primary, budget-constrained view) and as raw
  score; plus the upgraded fractions at 50/80/90% of total delta-KLD.
  Scores are leave-one-out delta-KLD from 100% T2, so the curve is a
  first-order (greedy) approximation — stated in the output
  (`"weights_note"`).
- `run_recovery` computes it after ranking for EITHER ranking mode
  (it only needs `layer_scores` + `layer_shapes`), prints a one-line
  summary in the log, and stores it under `"ranking_curve"` in
  `sdt_plus_results.json`. `render_plus_report` renders a short
  section. Run ratios unchanged (`cfg.t2_ratios`, still 0.50/0.75).

## Verification (CPU)

- `python -m py_compile sdt_plus_recovery.py`: OK.
- `~/torch-cpu-venv/bin/python sdt_plus_recovery.py --self-test`:
  ALL 9 checks passed, including new check [9] (blended_kld
  weights/renormalization/empty-input error; ranking curve totals +
  both elbows + 50% fraction; weighted MSE == plain MSE at unit
  weights and the renormalization arithmetic).
  Full output: checks [1]-[8] identical to v2 (codes==GPTQ Q,
  unused-level/dead column, STE, from_codes, LazyQBank, forward KL,
  zero-overlap, fallback corpus, block smoke test), plus [9] v3
  helpers OK. Final line: `ALL SDT+ SELF-TESTS PASSED SUCCESSFULLY.`
- Offline verification script (`/tmp/v3_verify.py`, cached tokenizer +
  datasets, `HF_HUB_OFFLINE=1`):
  - `build_chat_probes` with the real Qwen3-1.7B tokenizer returns 8
    probes in order; multiturn prompt contains the history tool call
    and tool result and ends with the empty `<think></think>` +
    generation prompt; stop probe renders correctly. PROBES OK.
  - `build_ranking_calibration_slices` offline: all 4 streams fail
    with ConnectionError and fall back to inline records; returns
    3/3/2 with zero overlap vs eval slices. RANKING CALIB OK.
  - `teacher_gate_report`: clean 8-probe run passes 0/8; planted
    `schema_break` on `tool_multiturn` fails with new_2=1/2 while
    original_6 stays 0/6. TEACHER GATE OK.
  - `ranking_curve` on synthetic data: ends at fraction 1.0, elbows
    found. OK.
- `--help` shows `--ranking {json,multislice}`; `PlusConfig()`
  default is `ranking="multislice"`, `t2_ratios=(0.5, 0.75)`,
  `kl_boost=6.0` (unchanged).

## Deviations / judgment calls vs the brief

1. Ranking-calibration composition: the brief said "public calibration
   records plus a small set ... drawn from the recovery-corpus
   sources". Implemented as inline records + small streamed sets from
   those same sources, with inline fallback. The 2 inline "code"
   records have no separate blend weight, so they fold into the
   `general` slice.
2. Ranking curve: the brief asked for "the elbow ratios". I report
   TWO elbow fractions (per-param marginal gain and raw score) plus
   fractions at 50/80/90% cumulative KLD, since "marginal gain" is
   ambiguous between per-layer and per-parameter. The per-param one
   is the primary (budget-constrained) view.
3. Teacher gate is reported, not enforced (no abort on failure) —
   same as v2's procedural gate. If a hard gate is wanted, that is a
   one-line change in `run_recovery` (raise unless
   `teacher_gate["passed"]`).
4. `apply_plan_to_model` was added to the recovery file's import list
   from the experiment file (the experiment file itself untouched).

## Known limitations / NOT verified on CPU

- The multislice ranking loop end-to-end with a real model (196
  layers × 8-text cache) was NOT run: no GPU, no model weights on
  this VM. Estimated cost: the ranking eval is ~2-3x the v2 json-only
  loop (8 texts vs 3); still minutes against hours of Stage A/B.
  The calibration cache costs ~2.5 GB extra CPU RAM while ranking
  (freed immediately after).
- The live dataset-streaming path of `build_ranking_calibration_slices`
  was NOT tested (offline fallback verified instead). On Kaggle the
  streams should work exactly as they do for `build_recovery_corpus`;
  if a stream fails there, the inline fallback covers all counts.
- Stage B weighted-loss training dynamics (does the weighting actually
  help KLD?) can only be judged from a real run; the loss scale is
  kept equal to plain MSE by the mean-1.0 renormalization.
- The 2 new probes have only been RENDERED (real tokenizer), not
  GENERATED by any model; their diagnostic behavior (tags, stop
  behavior) is untested until the next GPU run.
- Pad-token weighting caveat (same as Stage A): `compute_critical_token_weights`
  boosts pad/EOS positions; capture sequences are ~full 512-token
  sequences so padding is minimal in practice.
- The elbow values on REAL scores are unknown until the first v3 run;
  on the toy curve both elbows land at fraction 1.0 (expected: the
  toy scores drop fast).
