# Surgical Dual-Ternary (SDT): Dual Ternary Planes, Elastic INT4 Upgrades, and Measured Files on Qwen3-1.7B, Qwen3-4B, Qwen3-8B, and Tucy A Chat 4B

Nikan Wystāf, ChukarAI

Draft, 2026-12-21. Updated 2026-12-30. Code and raw results: https://github.com/ChukarAI/SDT

Status of this draft: complete write-up of results measured so far,
updated through 2026-12-30 (Sections 6.24 to 6.28). Qwen3-1.7B,
Qwen3-4B, and Qwen3-8B SDT files are below KLD 0.3 measured from
file, with perplexity and MMLU measured at all three sizes. The
final Qwen3-1.7B file measures KLD 0.11878391880078414 from file
in a fresh process, MMLU 546 of 1140, and phone decode 7.8 tokens
per second sustained and 9.0 in the best round against Q3_K_S at
8.7 and 9.8 in the same rounds (Section 6.28). Tucy A Chat 4B
reached a 1,999,928,518-byte final file at canonical KLD loop2
0.1538685912854361 and loop4 0.14777730145464932, and its full
intelligence benchmark against its teacher completed all 10,140
records across loop1, loop2, and loop4 (Section 6.28). No model
is released with this draft: Tucy phone speed and MLX parity are
still unmeasured. Missing measurements are listed in Section 10
and are not filled in by estimation anywhere in the text.

## Abstract

Pure 1.58-bit single-ternary post-training quantization (PTQ) degrades
small language models severely, and the failure is asymmetric: prose
can look acceptable while structured output, reasoning termination,
and agentic loops collapse. Surgical Dual-Ternary (SDT) stores weights
on ternary planes, a first plane T1 and a second plane T2, so that
inference stays multiplier-free: a linear layer becomes additions and
subtractions against the two planes plus per-group scales. The
original hypothesis was surgical placement, T2 only on the matrices a
sensitivity ranking identifies as most critical, at roughly 2.0 to
2.6 body bits per weight (bpw). Phase-1 measurements on Qwen3-1.7B
refuted the low-coverage form of that hypothesis: SDT lost to an
equal-bpw INT4 control at 50 percent T2 coverage and only won
decisively at 75 percent. The decisive correction came later. The
vocabulary tensor is 18.1 percent of Qwen3-1.7B, and leaving it in
FP16 while starving the body was the wrong operating point. Moving to
100 percent T2 coverage with a compressed vocabulary tensor improved
size and quality at once, from KLD 0.69633 at 5.3779 total bpw to
0.43345 at 3.5627 total bpw with a 4-bit vocabulary, and 0.40526 with
a 6-bit vocabulary. On-policy training of scales and norms only, with
the checkpoint selected on a held-out split rather than on the
evaluation itself, reached KLD 0.38282 against the FP16 teacher at
100 percent T2, 6-bit vocabulary, 3.947 total bpw including
vocabulary scale overhead. Light QAT style scale and norm training
on 2026-12-22 reached KLD 0.38144 against its session anchor of
0.39506, an improvement of only 0.00138 over 0.38282 and therefore
below the 0.002 win gate against that earlier point. On 2026-12-23
sequential GPTAQ followed by medium scale and norm QAT moved the
best honest 1.7B point to KLD 0.35844 at 3.962 accounted payload bpw (4.013 total-file bpw)
(Section 6.5), an improvement of 0.02300 over 0.38144 and 0.03662
against the same-session anchor, while still remaining 0.05844
above the 0.3 release gate. The same operating point on Qwen3-4B
measured KLD 0.25406 at 3.713 total bpw with no scale training at
all, the first SDT point below 0.3, while scale training did not
improve the 4B 6-bit point. A long list of
post-training levers was then tested and closed with published
numbers: bias correction, CAT-Q style modulation, rotation
preprocessing, Dynamic KL, straight-through block training, AYOT
calibration, drift-only Hessian compensation, one-shot GPTAQ,
one-shot Qronos adaptation, and RoleQ scale placement transferred
without the rest of its pipeline. At that stage the goal set for this phase, KLD
below 0.3 on Qwen3-1.7B, had not been reached, with or without the
light and medium QAT sessions reported here. Sequential error
compensation and medium QAT had closed part of the gap; the
remaining 0.05844 was later closed by elastic INT4 allocation and
KD, as Sections 6.13 and 6.24 report.
A code and scale audit on the same checkpoint measured a file-size
saving of 0.20617 total bpw from entropy coding of the ternary codes
plus 8-bit logarithmic scales, with transcode-on-load and unmeasured
scale-rounding KLD cost caveats (Section 6.5). A dual-plane GSQ
pilot on 4 of 28 blocks (Section 6.6) then tested code-level
assignment training from that checkpoint: against a same-session
base of 0.35346, a refit-only control gained 0.00049, while GSQ
with limited scale learning reached 0.33130 (gain 0.02216) and
GSQ with frozen scales reached 0.33285 (gain 0.02061, best
intermediate point 0.32316 after block 18), passing both pilot
gates of 0.0015 and 0.005. Only 4 blocks were trained, the result
is not extrapolated to the full model, and KLD below 0.3 was
still not reached. The full sequential GSQ run over all 28 blocks
followed on 2026-12-24 (Section 6.7): from the same-session base
of 0.35346 it reached a best KLD of 0.32450 after block 18, an
improvement of 0.02896 at 3.9619 accounted payload bpw (4.0126 total-file bpw, 862,998,080 bytes), with fp_act KLD
0.32062 and a wall time of 531 minutes. That is still 0.02450
above the 0.3 release gate, so it is not a release. Production-format controls under the canonical slices then measured Q3_K_S at KLD 0.19350 and 867,252,800 bytes, near-equal in size to the 862,998,080-byte SDT file, so at that stage SDT was 0.13100 KLD worse at near-equal total size; Q4_K_S measured 0.03991 at a larger size. That comparison was later superseded by the elastic files of Sections 6.13 and 6.24. A light KD recovery pilot from the GSQ checkpoint gained only 0.00104 against a same-session rebuild anchor of 0.33318, with unexplained anchor drift of 0.00868 from the published 0.32450 point, and is recorded as no signal at that budget (Sections 6.8 and 6.9). At 4B the anchor alone was already below 0.3; perplexity,
benchmark, and export confirmation for that size were later
measured (Section 6.25). A second branch, SDT for image
generation models starting from a small open model, was recorded on
2026-12-21 as future work.

Selective GSQ with strict rollback then recovered the true checkpoint
to 0.31887 (Section 6.10). YAQA-style flip search failed outright
(Section 6.11). Entropy coding passed its gate at 0.10842 bpw saved
(Section 6.12). The decisive step was elastic allocation borrowed
from the Tucy branch: upgrading only the eight most sensitive MLP
matrices from dual-ternary to GPTQ INT4 reached KLD 0.29283 at
873,007,056 bytes and 4.0591 total bpw, the first Qwen3-1.7B SDT
point below the 0.3 gate, at 1.16 percent more bytes than the
dual-only file and still 0.09933 worse than Q3_K_S at near-equal
size (Section 6.13). Qwen3-4B controls and the Tucy A Chat 4B
branch are reported in Sections 6.14 and 6.15. Updates through
2026-12-26 (Sections 6.16 to 6.23): RCO reached 0.28366; SDT
missed every rival size budget; tied9, single-plane, and INT4
head speed paths closed, with phone decode about half of
Q3_K_S; a real rANS file of 823,470,195 bytes is smaller than
Q3_K_S at KLD 0.29283; Qwen3-8B elastic reached 0.20138 against
Q3_K_S 0.10398 with PPL and MMLU measured; Tucy v3 reached
1,924,648,716 bytes at wikitext KLD loop2 0.28026; GSQ on
elastic gained 0.00352 to 0.28931. A ceiling probe on
2026-12-26 (Section 6.23) then tested larger calibration with
scale, norm, and INT4 KD, heavier STE QAT, and larger KD from
the 0.28931 point: the best point was 0.28205 at step 64 of the
first arm, gain 0.00726, size unchanged, while heavier QAT and
larger KD did not beat it and were rolled back. Honest verdict:
size is now smaller, intelligence and speed are still behind
Q3_K_S, the ceiling of this light conversion path is about
0.28, and no model is released. Later the same day (Section
6.24), the jump from 0.28205 was not entropy coding, which
changes bytes and not weights or KLD. It came from spending
the real rANS byte slack on elastic INT4 upgrades: 8 INT4
matrices at the ceiling point became 28, then 38, and after
the post-KD snapshot proved non-reproducible across sessions
(reproducible base 0.22945, not the in-session 0.21378),
further gated elastic batches reached 76 INT4 and 120 dual
matrices at snapshot KLD 0.16033 and KLD from file 0.17190
in the v3 file of 862,725,635 bytes. Only then did
entropy-coded extras, fresh-data KD accepted through a
fresh-session gate, and more elastic upgrades under strict
rollback produce a real file of 866,497,621 bytes, 755,179 bytes below
Q3_K_S, at KLD from file 0.11878 against the recorded Q3_K_S
0.19350, with perplexity 23.1654 against the teacher at
21.1796. Caveats: the production controls measured alongside
are larger than the recorded Q3_K_S reference and were measured
without activation quantization while the SDT student uses int8
activation quantization, phone speed and MMLU for this point
were unmeasured at that stage and are reported in the
2026-12-30 update below; a second KD round was rejected for
failing cross-session reproduction. No model is released with this
draft.


Historical updates through 2026-12-27 (Sections 6.24 to 6.27, superseded by the 2026-12-30 update below where they differ): Section
6.24 reports the final Qwen3-1.7B file above; the same elastic
and KD recipe then applied at larger sizes produced a
Qwen3-4B file of 1,863,284,886 bytes at KLD from file 0.13384,
perplexity 23.4094, and MMLU 0.5930, and a Qwen3-8B file of
3,756,496,693 bytes at KLD from file 0.15283, perplexity
19.1016, and MMLU 0.6579, both below their Q3_K_S byte budgets.
At 8B the recorded Q3_K_S control from 2026-12-25, not rerun
same-session beside the final file, measured KLD 0.10398, PPL
12.0028, and MMLU 0.7123, so the final 8B file is still behind
that recorded rival on all three metrics; KD gave no accepted
gain at 8B and the 4B KD candidate failed
fresh-session verification, so the snapshot restore discrepancy
remains open. The Tucy A Chat 4B branch reached canonical
held-out KLD loop2 0.17432 and loop4 0.16797 with a real rANS
export of 1,999,511,290 bytes, below the 2,000,000,000 byte
ceiling, with identity leakage zero and collapse passed; Tucy
phone decode speed and MLX parity are still unmeasured. On the
phone, the earlier Qwen3-1.7B SDT file at checkpoint KLD
0.28205 decoded at 6.4 tokens per second with two threads on
the big cores, up from 3.7, against Q3_K_S at 8.2 on the same
phone; an exact packed resident layout that changes no weight
is built, and its phone number is not yet measured. No model
is released with this draft.

Update through 2026-12-30 (Section 6.28). Fresh-process
remeasurement fixed the Qwen3-1.7B record at KLD
0.11878391880078414 from the 866,497,621-byte file (75 dual and
121 INT4 matrices), MMLU 546 of 1140, perplexity
23.16539295869035; a later candidate claiming 0.11710 did not
reproduce from file and is not a record, and the in-session
measurement drift behind it was root-caused. On the test phone
the final file decoded at 7.8 tokens per second sustained and
9.0 in the best round, prefill 14 and 18, against Q3_K_S at 8.7
and 9.8 decode and 12 and 15 prefill, and IQ3_S at 4.1 and 4.9
decode: SDT is close to but still behind Q3_K_S on decode and
ahead on prefill. Qwen3-4B firm record is KLD 0.11422 from file;
later candidates reached KLD 0.11218 and 0.10998 from file but
were rejected by the perplexity and MMLU gates, so no new record
is claimed. Qwen3-8B record stays KLD 0.14299 from file against
a same-session Q3_K_S control at 0.10231; swap candidates
reached KLD 0.13711 from file but were rejected on perplexity.
Tucy A Chat 4B final file is 1,999,928,518 bytes at canonical
KLD loop2 0.1538685912854361 and loop4 0.14777730145464932,
identity leakage zero, collapse passed. Its intelligence
benchmark completed 10,140 of 10,140 records: at loop2, MMLU
762 of 1140 against teacher 791 (retention 96.33375474083438
percent) and GSM8K 213 of 250 against 215 (retention
99.06976744186046 percent), with IFEval and tool JSON above the
teacher for format reasons audited in Section 6.28; loop4 and
loop1 are reported per task and no overall intelligence percent
is claimed, because no weighting was locked in advance. Tucy
phone speed and MLX parity remain unmeasured and no model is
released with this draft.

![Figure 1: Qwen3-1.7B KLD progression from 0.69633 through historical stages to the final fresh-process file at 0.11878391880078414](figures/fig1_kld_progression.png)

## 1. Timeline and provenance

- 2026-12-06: the SDT idea is first formulated, in a working session
  that produced the initial specification and experiment script.
- 2026-12-07: the project starts formally. Specification, canonical
  Phase-1 experiment, and collapse diagnostics are frozen as the
  starting point.
- 2026-12-07 to 2026-12-10: Phase-1 PTQ sweep on Qwen3-1.7B, error
  analysis, literature review. Verdict: stop and rethink pure PTQ at
  the original operating point.
- 2026-12-17: kernel co-design requirement recorded from phone
  bandwidth measurements (Section 9.3).
- 2026-12-20: recovery probes. Dynamic KL, straight-through block
  training, and the earlier forward-KL recipe all fail to beat their
  same-session PTQ anchors. Rotation preprocessing is closed by a CPU
  outlier measurement against a gate set in advance.
- 2026-12-21: five measured sessions in one day. CAT-Q and on-policy
  probes; LoRA and the operating-point sweep that moved the design to
  full coverage with a compressed vocabulary; on-policy scale and
  norm training; held-out scale training producing the best honest
  point; large-Hessian and vocabulary-quantizer session; and the
  fixed-corpus session that closed one-shot error compensation and
  RoleQ placement alone. The below-0.3-without-QAT goal was set and
  tested the same day. The image-model branch was recorded the same
  day.
- 2026-12-22: light QAT style scale and norm sessions on Qwen3-1.7B
  and the first Qwen3-4B scaling session, reported in Section 6.4.
  The 1.7B best honest point moved to 0.38144 and the 4B anchor
  measured 0.25406. One full-token arm was lost mid-run to a kernel
  stop before its snapshot reached disk; the loss and the rerun are
  recorded in Section 6.4.
- 2026-12-23: sequential GPTAQ over all 28 blocks followed by three
  medium QAT arms on Qwen3-1.7B, reported in Section 6.5. The best
  honest 1.7B point moved to 0.35844, still above the 0.3 gate. A
  code and scale entropy audit on the same checkpoint is reported in
  the same section. A dual-plane GSQ pilot on blocks 0, 9, 18, and
  27 followed the same day (Section 6.6): both GSQ arms passed the
  pilot gates against a refit-only control, with no extrapolation
  to the full 28-block model.
- 2026-12-24: full sequential GSQ over all 28 blocks on
  Qwen3-1.7B, reported in Section 6.7. Best KLD 0.32450 after
  block 18, against the same-session base of 0.35346, still above
  the 0.3 gate and not a release.
- 2026-12-24: production-format controls under the canonical
  slices, reported in Section 6.8. Q3_K_S measured KLD 0.19350 at
  near-equal total size and Q4_K_S measured 0.03991 at a larger size.
  A light KD recovery pilot from the GSQ checkpoint, reported in
  Section 6.9, gained 0.00104 against its same-session rebuild anchor
  and is recorded as no signal at that budget.

Every session judged each arm only against the anchor of the same
session and the same operating point, with a win gate of 0.002 KLD.
Raw JSON per arm, including failed arms, is published in the
repository under results/.

## 2. Problem and hypothesis

The target is local inference of 1.5B to 8B models on phones and
consumer CPUs, where memory bandwidth and energy, not FLOPs, are the
binding constraints. Ternary weights are attractive because the
matrix product degenerates to additions and subtractions. The
hypothesis was that sensitivity is concentrated: a minority of
matrices accounts for most of the damage done by ternarization, so
spending a second ternary plane only there buys most of the quality
of full dual-ternary at a fraction of the size, without QAT.

Three failure modes motivate the evaluation design, because
perplexity alone does not see them: schema_break (structured output
such as JSON or tool calls becomes invalid), thinking_burnout
(reasoning does not terminate), and repetition_loop (degenerate
looping).

The long-term quality target is KLD at or below 0.09 against the
full-precision teacher. The release gate for the first public model
is weaker and explicit: KLD below 0.3, plus perplexity and benchmark
confirmation, before any usable model is published. Research results,
including negative ones, are published as they are measured.

## 3. Method

### 3.1 Formulation

For a linear weight matrix W, the single-plane approximation is

    What1 = alpha1 * T1 + beta * 1^T,   T1 in {-1, 0, +1},

with per-group scale alpha1 greater than 0 (group size 128) and an
optional per-row bias beta. Matrices selected for surgery receive a
second plane:

    What2 = alpha1 * T1 + alpha2 * T2 + beta * 1^T,   T2 in {-1, 0, +1}.

Inference remains multiplier-free, reusing a ternary kernel twice:

    y = alpha1 * (T1 x) + alpha2 * (T2 x) + beta * (sum_j x_j),

where the input sum is computed once per layer. Norm layers are never
quantized. The embedding and output head, tied in Qwen3-1.7B, were
left in FP16 in Phase 1 and compressed as a separate vocabulary
tensor in the later operating point (Section 5). Size is reported as
total bpw over the whole model, including the vocabulary tensor and,
from the Hessian session onward, its scale overhead. Body-only bpw is
reported only where the original Phase-1 protocol used it, and is
labelled as such.

### 3.2 Scale ratio clamp

Unconstrained fitting of (alpha1, alpha2) can drift to alpha2/alpha1
near 0.5, where distinct level pairs collide and the 9 levels
collapse to 5 to 7. SDT constrains

    0.25 <= alpha2/alpha1 <= 0.44,

where 1/3 gives 9 uniform levels and the range adapts to Gaussian
weight distributions. This clamp is a fixed design invariant, not a
tuned knob, and it was not changed in any session reported here.

### 3.3 Fitting

Two fitting modes are defined. Elastic mode fits and freezes the
first plane, then fits the second on the residual, enabling tiered
loading (base plane plus an optional boost pack). Joint mode assigns
each weight to the nearest of the 9 levels, then refines
(alpha1, alpha2) with a closed-form 2x2 least-squares step; it is
more accurate and is the mode used in the measurements. Fitting
combines joint assignment with GPTQ-style column-wise error diffusion
over the frozen level grid, a diagonal-Hessian threshold search for
the ternarization threshold, and the per-row bias. SwiGLU smoothing
was evaluated and is off: it caused a catastrophic failure localized
to one matrix (Section 4.2).

### 3.4 Surgical selection: delta-KLD ranking

The second plane is allocated by budget: t2_ratio is the fraction of
target body parameters upgraded, at matrix granularity. Unstructured
or scattered placement is forbidden by design: a bitmask costs about
1.0 bpw and destroys SIMD throughput.

Matrices are ranked by delta-KLD: the increase in mean KL divergence
to the full-precision reference when that matrix alone is ternarized,
measured on a calibration slice with structural and control tokens
weighted 5x to 10x (JSON syntax, tool-call keys, reasoning and
termination boundaries), because those tokens carry the failure modes
of Section 2. Calibration and evaluation sets are disjoint, and a
strict quarantine keeps all private benchmark material out of both.

### 3.5 Recovery stage

Pure PTQ does not reach the target, so a lightweight recovery stage
is part of the design. It freezes the ternary codes and trains only
continuous parameters: per-group scales, row biases, and norm gains,
by distillation from the full-precision teacher on on-policy data,
meaning continuations generated for the student's own prefixes.
Section 6 reports what this stage actually delivered, including the
variants that failed. LoRA adapters were tested as an alternative
continuous parameterization and are reported in the same section.

## 4. Phase 1: the low-coverage hypothesis fails

### 4.1 Sweep against an equal-bpw INT4 control

Model Qwen3-1.7B, FP16 weights, int8 per-token activations throughout
(mandatory, matching W1.58A8 deployment reality), matrix granularity,
joint mode, delta-KLD ranking, GPTQ diffusion on, smoothing off. KLD
is teacher-forced forward KL to the FP reference over general, JSON
and tool, and long-context slices. The vocabulary tensor is FP16 in
this protocol, which is why total bpw is high; Section 5 corrects
exactly this.

| Config | Body bpw | Total bpw | KLD all | JSON | Long | Same top-P | Top-5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SDT 0% T2 | 1.732 | 2.594 | 7.54330 | 4.26186 | 8.85482 | 0.1973 | 0.2927 |
| SDT 25% | 2.165 | 2.950 | 3.75876 | 2.39358 | 4.05339 | 0.3242 | 0.5458 |
| INT4 eq 25% | 2.163 | 2.947 | 4.05625 | 2.34965 | 4.53205 | 0.2999 | 0.5033 |
| SDT 50% | 2.597 | 3.303 | 2.43349 | 1.31500 | 2.59202 | 0.4760 | 0.7080 |
| INT4 eq 50% | 2.597 | 3.304 | 2.03495 | 1.33090 | 2.03411 | 0.5228 | 0.7565 |
| SDT 75% | 3.033 | 3.660 | 0.65112 | 0.51759 | 0.44885 | 0.7583 | 0.9235 |
| INT4 eq 75% | 3.025 | 3.653 | 2.48406 | 1.64558 | 2.55303 | 0.4529 | 0.6624 |
| SDT 100% | 3.457 | 4.007 | 0.35755 | 0.42072 | 0.22188 | 0.8294 | 0.9617 |

Reading the table honestly:

- The verdict was stop and rethink PTQ: even 100 percent dual-ternary
  (KLD 0.35755 in this protocol) is far from the 0.09 target, so pure
  PTQ is a ceiling measurement, not a product.
- The 50 percent inversion is real. At equal bpw, INT4 beats SDT at
  50 percent on KLD all, general, long, top-P, and top-5; SDT wins
  only the JSON slice, narrowly. SDT wins narrowly at 25 percent and
  wins every slice at 75 percent.
- The INT4 baseline is non-monotonic in coverage while SDT KLD is
  monotonic. SDT's advantage is layer-set dependent, not uniform.
- Confound, disclosed: the surgical plan is ranked on the JSON slice,
  and the INT4 baseline reuses SDT's plan instead of its own ranking,
  so plan instability infects the baseline too. A later cycle must
  give the baseline its own ranking.
- KLD values across protocols are not directly comparable. The same
  75 percent configuration measured 0.65112 here and 0.69633 as the
  anchor of the 2026-12-21 sessions. Every later claim in this paper
  is therefore judged only against its same-session anchor.

![Historical figure 4: Phase-1 T2 coverage sweep against equal-bpw INT4, FP16 vocabulary protocol, not comparable directly with later sessions](figures/fig4_phase1_pareto.png)

### 4.2 Error analysis

- Smoothing catastrophe. With SwiGLU smoothing on, 100 percent T2 KLD
  was about 6.6, worse than 75 percent. Forensics localized it to a
  single matrix, model.layers.2.mlp.down_proj; disabling smoothing
  improved 100 percent KLD by more than an order of magnitude.
  Smoothing stays off.
- Where the inversion lives. At 50 percent, most of the INT4 gap is
  in the long-context slice; the JSON slice, which the ranking
  optimizes, is where SDT holds up. At 2.6 body bpw most weights
  still live on 3 levels and INT4's 16-level grid wins wherever error
  is diffuse; at 75 percent most weights have 9 adapted levels and
  the crossover flips.
- Ranking instability. The delta-KLD top-30 overlaps only 8 of 30
  between ranking variants, and gate_proj, a quarter of body
  parameters, is systematically deprioritized by delta-KLD. Whether
  the 50 percent plan starves gate_proj cannot be proven from saved
  files, because ranks 31 to 196 were not stored.
- Tail concentration. The p99-to-mean KLD ratio grows with coverage:
  as the mean improves, the remaining damage concentrates in fewer
  tokens. Mean KLD alone understates harm.
- Discreteness audit. An early GPTQ implementation bug passed weights
  through unquantized and produced a flat KLD near 0.03 at every
  ratio, which looked like a breakthrough and was an identity
  function. The audit, distinct-level counts and discreteness
  fraction, caught it. No number in this paper predates the fix, and
  the audit runs before any quality number is read.

## 5. The operating point was wrong

The single largest measured improvement did not come from a new
algorithm. It came from noticing that the budget was spent in the
wrong place. The tied vocabulary tensor is 18.1 percent of
Qwen3-1.7B. At 75 percent T2 coverage with an FP16 vocabulary, the
model sat at KLD 0.69633 and 5.3779 total bpw: most of the bytes were
in the one tensor that was never quantized, while a quarter of the
body was starved on a single ternary plane.

The sweep of 2026-12-21 moved coverage and vocabulary width together:

| Operating point | Total bpw | KLD |
|---|---:|---:|
| 75% T2, FP16 vocabulary (old point) | 5.3779 | 0.69633 |
| 100% T2, dual-ternary vocabulary | 3.3891 | 0.50332 |
| 100% T2, 4-bit vocabulary | 3.5627 | 0.43345 |
| 100% T2, 5-bit vocabulary, group 128 | about 3.74 | 0.40227 |
| 100% T2, 6-bit vocabulary, group 128 | 3.9245 before scale overhead, 3.947 with | 0.40526 |
| 100% T2, 8-bit vocabulary | 4.2862 | 0.39239 |

Full coverage with a 4-bit vocabulary is smaller and better than the
old point at once. Coverage of 87.5 percent was worse than 100
percent at every vocabulary width tested, so the surgical allocation
idea survives only in the weaker form that placement matters at the
margin; at this model size, the winning point gives every matrix the
second plane and spends the savings on compressing the vocabulary.
The 6-bit vocabulary at group 128, anchor KLD 0.40526 reproduced
exactly in three separate sessions, became the reference point for
all later work. The 5-bit anchor measured slightly better in one
session and the 8-bit point is better still but larger; the 6-bit
point was kept as the anchor because its total size, 3.947 bpw with
scale overhead counted, stays under 4 bpw with margin for the scale
training of Section 6.

Size labels in this section and in the earlier operating-point tables are accounted payload bpw unless exact file bytes and total-file bpw are stated. The corrected SDT file accounting is given in Section 6.8: 3.9619 accounted payload bpw and 4.0126 total-file bpw. Two accounting warnings belong here. First, early total-bpw figures
omitted vocabulary scale overhead; the honest figure for the 6-bit
point is 3.947 bpw, with symmetric scale overhead of 0.0226 bpw and
asymmetric overhead of 0.0452 bpw. Second, many published low-bit
results keep an FP16 head, which at this model size pushes a nominal
3-bit body above 5 total bpw. Comparisons that do not count the head
are not comparisons at equal size.

![Historical figure 2: vocabulary width sweep at 100 percent T2 coverage, historical stage before elastic allocation and gated KD](figures/fig2_vocab_sweep.png)

## 6. Recovery: what training continuous parameters delivers

### 6.1 On-policy scale and norm training

Training only scales and norms, codes frozen, on on-policy teacher
data, is the strongest recovery lever measured:

- At the 4-bit vocabulary point: 0.43345 to 0.40586, a win of 0.028.
- At the 6-bit vocabulary point: 0.40526 to 0.3738 in the first
  session. That number is optimistic and is not the headline: the
  checkpoint was selected on the evaluation itself.
- Repeated with checkpoint selection on a held-out split (432 train
  and 48 held-out on-policy texts), base learning rate, 900-step
  schedule with early stop: 0.38282, a win of 0.02244 against the
  0.40526 anchor. This is the best honest point of the project.
- The same protocol at lower learning rate gave 0.39093; at higher
  rate it diverged to 0.41756 and was rejected; adding 30 percent
  auxiliary corpus data gave 0.40803 and was rejected. At the 5-bit
  point the win was small (0.40227 to 0.39900); at 4-bit group 256
  and 6-bit group 64 scale training made things worse (0.45292 and
  0.41798 against their anchors) and those configurations were
  rejected. Group 128 at 6-bit remains the configuration that works.

### 6.2 LoRA adapters

LoRA was tested at both operating points. Rank 64 reached 0.670 at
the old 75 percent point, 0.41478 at the 4-bit vocabulary point, and
0.39522 at the 6-bit point; rank 128 reached 0.424 and 0.387 at the
4-bit and 6-bit points. A 4-bit adapter at 0.40891 beat its FP16
adapter counterpart, which is a storage-relevant result if adapters
are ever shipped. Two findings close the adapter path as the main
route: LoRA diverges past an early optimum at every learning rate
tested, so early stopping is essential and fragile; and merging the
adapter back into the dual-ternary grid by requantization gave
0.44591, worse than the anchor. That path is closed. Combining scale
training with a rank-128 adapter at the 6-bit point gave 0.384,
worse than scale training alone in the same session: the adapter
disturbs the scale optimum. Scale and norm training beat LoRA, and
combining them gave no extra gain.

### 6.3 On-policy pilot and its non-replication

An earlier on-policy pilot at the old operating point reached 0.68815
against the 0.69633 anchor, a win above the 0.002 gate. Two follow-up
rounds measured 0.69969 and 0.72090 and did not replicate it. The
pilot is reported because it motivated the scale-training protocol of
Section 6.1, not as a result in its own right.

### 6.4 Light QAT sessions and the first 4B scaling point (2026-12-22)

On 2026-12-22 the scale and norm recipe was rerun as a light QAT
style session on Qwen3-1.7B, training against the original model
logits on the same held-out protocol, starting from an
asymmetric-clip vocabulary anchor. The absmax anchor measured
0.39594 at 3.9393 total bpw and the asymmetric-clip anchor 0.39506
at 3.9619 accounted payload bpw (4.0126 total-file bpw), a difference of 0.00088, below the win gate.
Scale and norm training from the asymmetric-clip anchor (scale
learning rate 5e-6, norm learning rate 2.5e-6) reached KLD 0.38144,
a win of 0.01362 against its session anchor, with the checkpoint
selected at step 300 of a 900-step schedule by held-out KLD
(1.07289 to 0.99299) and early stop at step 500. Slice detail at
that point: general 0.63323, JSON and tool 0.46257, long context
0.28590; top-1 flip rate 0.1627, top-5 match rate 0.969. Three
further arms in the same session (lower learning rate, longer
schedule, auxiliary data) ended in GPU out-of-memory errors and
produced no measurement. Against the previous best honest point of
0.38282 the improvement is 0.00138, below the win gate, so this
session confirms the scale and norm lever at the new anchor rather
than moving the headline by itself.

Two follow-up arms at a larger token budget did not help. A repeat
of the base recipe (qat3b) reached only 0.38913 against the same
0.39506 anchor (best held-out step 650, held-out 1.07265 to
0.97614, early stop at step 850 of 900), worse on the canonical
eval than the reduced-budget arm despite better held-out. A longer
schedule arm (qat5b, 1800 planned steps) reached 0.40549, worse
than its anchor by 0.01043 (best held-out step 500, stopped at step
700). More tokens and a longer schedule in this recipe did not
help, and held-out selection again ranked checkpoints inside an arm
without reliably ranking arms. The below-0.3 gate on Qwen3-1.7B is
still not reached, and no model release follows from these
sessions.

One engineering loss is recorded plainly. The first full-token
attempt died at step 500 of 900 after a brief connectivity drop and
a kernel stop. Its best held-out at that point was 0.98027, but the
best snapshot existed only in memory and the checkpoint was written
only at arm end, so the whole arm was lost and only the two anchor
records survived. The rerun reproduced the same held-out trajectory
to step 500 and completed as qat3b above. Later runs checkpoint
every 50 steps, write the best snapshot to disk on each held-out
improvement, and back results up outside the session after every
arm.

The same operating point was then measured on Qwen3-4B, full T2
coverage with a compressed vocabulary, in a memory-light driver
that streams code banks and Hessians from disk. The anchors alone
crossed the 0.3 line:

| Arm | Configuration | Total bpw | KLD |
|---|---|---:|---:|
| arm1 anchor | 6-bit vocabulary, absmax | 3.713 | **0.25406** |
| arm2 anchor | 6-bit vocabulary, asym_clip | 3.725 | 0.25552 |
| arm3 anchor | 4-bit vocabulary, absmax | 3.520 | 0.27634 |
| arm4 anchor | 4-bit vocabulary, asym_clip | 3.532 | 0.26932 |
| arm5 scales | 6-bit asym_clip, base schedule | 3.725 | 0.25947 |
| arm6 scales | 4-bit asym_clip, base schedule | 3.532 | 0.26601 |

The best 4B point is the plain 6-bit absmax anchor, KLD 0.25406 at
3.713 total bpw, with no scale training. Scale and norm training
from the 6-bit asymmetric-clip anchor gave 0.25947, worse than its
0.25552 anchor by 0.00395 (best held-out step 500, stopped at step
700), so at 4B the recovery lever that helped at 1.7B did not help
the 6-bit point. At 4-bit it gave 0.26601 against a 0.26932 anchor,
a win of 0.00331 that still does not reach the 6-bit anchor. Slice
detail at the best 4B point: general 0.41832, JSON and tool
0.34152, long context 0.17991; top-1 flip rate 0.1384, top-5 match
rate 0.9769. Two readings are licensed and no more: the operating
point scales, in that a larger model at the same format sits well
below the 1.7B floor; and the 1.7B difficulty is partly a small
model effect, not only a format effect. Perplexity, benchmark, and
export confirmation at 4B are still missing (Section 10), so the
0.25406 point is a KLD result, not yet a releasable model.

### 6.5 Sequential GPTAQ and medium QAT (2026-12-23)

On 2026-12-23 the sequential form of error compensation and a
medium scale and norm QAT stage ran in one session on Qwen3-1.7B
at the same operating point, 100 percent T2 coverage, 6-bit
asymmetric-clip vocabulary, 3.962 accounted payload bpw (4.013 total-file bpw). The session reproduced
both anchors exactly, absmax 0.39594 and asymmetric-clip 0.39506,
so the protocol and evaluation are unchanged from Section 6.4.
Total session wall time was 458.27 minutes.

Sequential GPTAQ processed all 28 blocks in order, recomputing
drift after each block replacement, with per-layer gamma chosen on
held-out calibration columns and capped at 0.25, a
target-displacement budget with automatic gamma halving, and
rollback of any layer whose held-out objective worsened. It
reached KLD 0.38805, an improvement of 0.00701 against the
0.39506 anchor. The one-shot form closed in Section 8 was
negative; the sequential form is positive but modest, consistent
with the warning that only a small fraction of propagated error is
compensable once the codec is already strong.

Three medium QAT arms then trained scales and norms on the
sequential GPTAQ bank, with checkpoints selected only on the
held-out split:

| Arm | Schedule | Best held-out step | Early stop | KLD |
|---|---|---:|---:|---:|
| medqat1, low learning rate | 2700 planned | 500 | 900 | 0.35866 |
| medqat2, low learning rate, second seed | 2700 planned | 650 | 1050 | 0.36675 |
| medqat3, base learning rate | 1800 planned | 300 | 700 | **0.35844** |

The best point, medqat3 at KLD 0.35844, improves on the previous
best honest point of 0.38144 by 0.02300, well above the 0.002 win
gate, and on the same-session anchor by 0.03662. It is the current
best honest 1.7B point. It does not cross the release gate: the
remaining distance to KLD 0.3 is 0.05844, and no model release
follows from this session. All three arms again early-stopped on
held-out KLD well before their planned schedules, and longer
training again worsened held-out numbers. The pattern from
Section 6.4 repeats at larger budget: scale and norm training
saturates early, because diagonal scales cannot flip a wrong
sign or zero assignment in the ternary codes.

A code and scale audit was run on the sequential GPTAQ bank
afterwards, on CPU, reading the stored codes directly. The first
plane zero rate is 0.49138 with entropy 1.50822 bits per code;
the second plane zero rate is 0.34681 with entropy 1.58436 bits
per code. Joint entropy of the code pair is 3.07329 bits per
weight against 3.20 bits for fixed packing, a measured file-size
saving of 0.10378 total bpw from entropy coding alone. Storing
the per-group scales as 8-bit logarithmic values instead of FP16
saves a further 0.10238 total bpw, for a combined measured saving
of 0.20617 total bpw. Two caveats are part of the result. The
entropy saving is a file-size saving with transcode at load; no
smaller resident footprint or per-token decode claim is made. The
KLD cost of rounding scales to 8-bit logarithmic values has not
been measured yet, so the combined saving is not yet a claim of
equal quality at lower size. Entropy coding of the codes
themselves changes no weight value.

![Historical figure 5: sequential GPTAQ and medium QAT KLD at that stage, historical stage, final file later 0.11878 in figures 1 and 9](figures/fig5_gptaq_medqat.png)

![Historical figure 6: entropy and scale saving in bytes, entropy coding does not change KLD](figures/fig6_entropy_saving.png)

### 6.6 Dual-plane GSQ pilot on 4 of 28 blocks (2026-12-23)

Scale training saturates because diagonal scales cannot flip a
wrong sign or zero assignment in the ternary codes (Section 6.5).
The next lever is code-level assignment training: GSQ-style
learning of sign and mask logits for both ternary planes, soft
during training with temperature annealed to hard -1, 0, +1
codes, initialized from the current checkpoint codes so the
hardened start reproduces them exactly. KLD was measured only
on hardened codes after each block. The pilot trained blocks
0, 9, 18, and 27 of 28 in stages (q and k projections, then
v and o, then the MLP), with a closed-form scale refit after
hardening in every arm, accepted only on held-out improvement.
Two gates were set in advance: an improvement of at least
0.0015 as a signal to continue, and at least 0.005 to justify
a full 28-block run. Total pilot wall time was 156.88 minutes.

The session reproduced the plain anchor at 0.39506 and the
sequential GPTAQ anchor at 0.38805 exactly. The checkpoint
anchor with medqat3 scales measured 0.35346 against its
reference value of 0.35844 from Section 6.5, a drift of
0.00498 whose cause is not yet identified: the applied scale
parameters match the checkpoint file by checksum, and a
rebuild re-measurement gave the identical 0.35346. The
0.35346 reading is therefore used only as the same-session
base for judging the pilot arms, and it is not claimed as a
new best point. The best honest 1.7B point remains 0.35844
until the drift is explained.

| Arm | Block 0 | Block 9 | Block 18 | Block 27 | Final gain vs base |
|---|---:|---:|---:|---:|---:|
| Refit only (control) | 0.35346 | 0.35297 | 0.35297 | 0.35297 | 0.00049 |
| GSQ, limited scale learning | 0.34541 | 0.33761 | 0.33721 | **0.33130** | **0.02216** |
| GSQ, frozen scales | 0.34028 | 0.32960 | **0.32316** | 0.33285 | 0.02061 |

The refit-only control gained 0.00049 and passed neither gate,
so the GSQ gains are not attributable to scale refitting. Both
GSQ arms passed both gates by a wide margin. The limited-scale
arm improved monotonically and finished best at 0.33130. The
frozen-scale arm reached the best intermediate point, 0.32316
after block 18, then block 27 worsened it by 0.00969 to
0.33285, which is why the prepared full run keeps a best
snapshot and can roll back a block that worsens canonical KLD.
Code flip rates stayed in the expected range for the second
plane and were much smaller for the first plane, consistent
with the second plane carrying most of the correctable error.

Three caveats are part of the result. Only 4 of 28 blocks
were trained, and the gain is not extrapolated to the full
model: later blocks may add less, or interact. KLD below 0.3
was not reached; the best intermediate pilot point, 0.32316,
is still above the gate, and it is a partial-model point, not
a releasable checkpoint. The anchor drift of 0.00498 is
unexplained, so pilot gains are judged only against the
same-session base. The full 28-block run that this pilot
justified is reported next, in Section 6.7.

![Historical figure 7: GSQ dual-plane pilot, historical pilot, final file later 0.11878](figures/fig7_gsq_pilot.png)

### 6.7 Full sequential GSQ over 28 blocks (2026-12-24)

The full run applied the limited-scale GSQ arm of Section 6.6
sequentially to all 28 blocks of Qwen3-1.7B, in block order,
starting from the same checkpoint, with a best snapshot kept
on disk and a block rolled back when it worsened canonical
KLD. Total wall time was 531 minutes. The operating point is
unchanged: 100 percent T2 coverage, 6-bit asymmetric-clip
vocabulary, 3.9619 accounted payload bpw and 4.0126 total-file bpw (862,998,080 bytes).

| Point | KLD | Note |
|---|---:|---|
| Same-session base | 0.35346 | Checkpoint anchor, drift caveat of Section 6.6 |
| GSQ pilot, limited scale, 4 blocks | 0.33130 | Section 6.6, partial model |
| Full sequential GSQ, best snapshot | **0.32450** | After block 18 of 28 |
| Full sequential GSQ, fp_act | 0.32062 | Same best snapshot |
| Release gate | 0.30000 | Not reached, gap 0.02450 |

The best snapshot, taken after block 18, measured KLD
0.32450, an improvement of 0.02896 against the same-session
base of 0.35346 and of 0.00680 against the 4-block pilot
final point of 0.33130. Blocks after 18 did not improve on
that snapshot, which is consistent with the pilot warning
that later blocks may add less or interact, and it is why
the best snapshot, not the final block state, is the
reported checkpoint. The fp_act reading at the same snapshot
is 0.32062.

The caveats of Section 6.6 carry over unchanged. The anchor
drift of 0.00498 against the 0.35844 reference point of
Section 6.5 is still unexplained, so the gain is judged only
against the same-session base of 0.35346. KLD below 0.3 was
not reached: 0.32450 is 0.02450 above the gate, and this
checkpoint is not a release. Perplexity, benchmark, export,
and matched-format confirmation are still missing
(Section 10). What the full run does establish is that
code-level assignment training over the whole model returns
a real, monotonic-then-saturating gain where scale-only
training had saturated, and that the remaining distance to
the gate is now 0.02450 rather than 0.05844 measured against
the Section 6.5 point.

![Historical figure 8: full sequential GSQ alone, historical stage, elastic and gated KD later reached 0.11878](figures/fig8_gsq_full.png)


### 6.8 Production-format controls at matched total size (2026-12-24)

The comparisons in earlier sections were judged against same-session
SDT anchors. That rule protects internal progress claims, but it does
not answer the adoption question: at the same total file size, how
does SDT compare with a production quantization file a user can
download today? On 2026-12-24 that missing control was measured for
Qwen3-1.7B under the canonical SDT evaluation slices, general, JSON
and tool, and long context, 1,647 tokens in total, against the FP16
teacher. Each production control was measured twice. Repeat drift was
0.00000 for every control. A Q8_0 sanity control measured KLD 0.00200
twice, which shows that the control measurement path itself was
healthy.

Size accounting is corrected at the same time. The SDT operating
point was previously described as 3.9619 total bpw. That value is
accounted payload bpw. The exact shape-identical SDT export file audited for size is 862,998,080 bytes. That export was built for size and speed work and does not contain the GSQ codes, so the byte comparison assumes the same layout and tensor shapes and a GSQ export must be byte-counted again before release. With
the total parameter denominator of 1,720,574,976, total-file bpw is
862,998,080 x 8 / 1,720,574,976 = 4.0126. The difference is 0.0507
bpw. Treating the rounded payload value as exact implies about
10,904,830 bytes outside the accounted payload, but the audited
records do not identify the composition of that difference, so no
cause is claimed. Every production comparison below uses exact file
bytes and the same denominator.

| Model file | Exact bytes | Total-file bpw | Mean KLD | p95 KLD | Same top-P |
|---|---:|---:|---:|---:|---:|
| SDT full GSQ KLD, shape-identical export size | 862,998,080 | 4.0126 | 0.32450 | not in audited summary | not in audited summary |
| Q3_K_S | 867,252,800 | 4.0324 | 0.19350 | 0.83163 | 0.8701 |
| Q3_K_M | 939,539,008 | 4.3685 | 0.11050 | 0.50581 | 0.8980 |
| IQ3_S | 1,000,956,672 | 4.6541 | 0.16110 | 0.79202 | 0.8907 |
| Q4_K_S | 1,060,190,784 | 4.9295 | 0.03991 | 0.17032 | 0.9399 |
| Q8_0 sanity control | 1,834,426,944 | 8.5294 | 0.00200 | 0.00871 | 0.9848 |

The equal-size verdict is negative. Q3_K_S is only 4,254,720 bytes
larger than the shape-identical SDT export file, 0.49 percent relative to the SDT file, yet
its KLD is 0.19350 against the SDT point at 0.32450. SDT is 0.13100
KLD worse, about 1.68 times the rival KLD at near-equal total size.
Q4_K_S, at 1,060,190,784 bytes and 4.9295 total-file bpw, measured
KLD 0.03991. It is not an equal-size rival, but it fixes the quality
target precisely: reaching Q4_K_S-level KLD from the current SDT
point requires closing a 0.28459 KLD gap, about an eightfold KLD
reduction, while also accounting for its larger file.

This control changes the claim that can be made. SDT has a measured
dual-ternary operating point and a real code-level training gain over
its own anchors, but it does not yet beat the same-size production
file on quality. CPU speed, if later proven, cannot be the only
advantage. The next quality work must either lower KLD at equal total
bytes or reduce total bytes at equal KLD.

### 6.9 Light KD recovery from the GSQ checkpoint: no signal

A light knowledge-distillation recovery pilot was then run from the
full GSQ checkpoint. Before training, rebuilding the checkpoint
anchor measured KLD 0.33318 twice, not the published GSQ value of
0.32450. The anchor drift is 0.00868 and remains unexplained. Training
was therefore judged only against the same-session rebuild anchor of
0.33318, and the drift is part of the result, not a footnote to be
removed. If the rebuild anchor is the correct current reading, the
gap to Q3_K_S is 0.13968 rather than 0.13100.

The main arm merged a rank-16 LoRA correction inside the quantizer,
snapped the latent weight to the exact dual-plane grid with a
straight-through estimator on every forward pass, froze scales, and
trained norms. The intended end product was pure SDT codes at the
same format and size, with no adapter at inference. A first attempt
at learning rate 1e-4 diverged by step 100, with held-out KLD rising
from 0.31070 to 0.41665. The arm was restarted at learning rate 2e-5.
Its best held-out point was 0.30742 at step 250, training stopped at
step 450 of 600, and canonical KLD measured 0.33214. The gain against
the same-session anchor was only 0.00104, below the 0.002 win gate
and far below the pre-set continuation gates. Mean code flip rate was
about 0.0000054 per plane, so almost no ternary code changed. The
recorded verdict is no signal at this budget.

A scale-only control arm worsened on held-out KLD at every measured
step and stopped at step 200. Its recorded canonical KLD, 0.33056,
is not used as evidence for scale training, because snapped entries
from the LoRA arm leaked into that arm within the same process and
its best held-out step was step 0. It is therefore not an independent
control.

The honest conclusion is narrow and negative. Light KD recovery on
top of this GSQ state, in the form and budget tested, did not produce
a meaningful gain, did not approach the 0.3 gate, and did not close
the gap to Q3_K_S. The unexplained anchor drift of 0.00868 must be
resolved before stronger recovery claims are made, because a drift
larger than the measured training gain can otherwise manufacture or
erase apparent progress.


### 6.10 Selective GSQ with strict rollback and the drift root cause (2026-12-24)

The 0.00868 anchor drift of Section 6.9 was traced to a driver bug:
the saved state was the final state after block 27, not the best
block 18 snapshot, and blocks were reverted only when worsening
exceeded 0.0005, so small worsenings accumulated from 0.32450 to
0.33318. The paper claim of a best snapshot on disk did not match
the code and is corrected here. Selective GSQ with rollback on any
worsening and a real best snapshot then ran over blocks 19 to 27
(run 3: anchor 0.33318 to 0.32783, blocks 21 and 27 accepted) and
blocks 0 to 18 (run 4: blocks 0 and 3 accepted, final 0.31887).
Total selective gain was 0.01431 from the true checkpoint, still
above the 0.3 gate.

### 6.11 YAQA-style flip search: closed (2026-12-24)

A local flip search on GSQ codes with a Kronecker Fisher sketch,
exact KL gradient, and a 2 percent per-layer flip cap was tested on
blocks 0, 9, 18, and 27. The diagonal control measured 0.33674,
the Kronecker arm 13.08364, and the refit arm 13.74111. The method
as implemented is harmful at this budget and is closed. The YAQA
paper gain is measured against FP rounding, not against an
optimized checkpoint, which is the likely reason the transfer fails.

### 6.12 Entropy and scale compression (2026-12-24)

Entropy coding of the ternary codes passed its 0.10 bpw gate with a
measured saving of 0.10842 total bpw. The best scale arm,
ratio8 with refit, measured 0.32432. Entropy reduces size without
KLD cost; it does not improve intelligence.

### 6.13 Elastic allocation: below 0.3 on Qwen3-1.7B (2026-12-25)

The Tucy branch (Section 6.15) showed that pure dual-ternary fails
on sensitive MLP matrices while selective INT4 upgrades rescue the
model at minimal added bytes. The same recipe was applied to
Qwen3-1.7B. Sensitivity of all 84 MLP matrices was ranked with full
Hessians from the fixed corpus (30,720 calibration tokens). Worst
matrices were upgraded in batches of four to GPTQ INT4, group 128,
asymmetric, with strict rollback on any canonical KLD worsening.
The anchor reproduced exactly at 0.31887. Batch one (L27 gate, down,
up; L26 down) reached 0.30811. Batch two (L26 up, L25 down, L24
down, L21 down) reached 0.29283. The eight-matrix configuration
adds 10,008,976 bytes for a total of 873,007,056 bytes and 4.0591
total bpw, a gain of 0.02604, and is the first Qwen3-1.7B SDT point
below the 0.3 gate. The minimum found is six matrices at 0.29979
and 4.0475 bpw, but its margin is only 0.00021; seven matrices at
0.29695 is the safer choice. Twelve matrices reach 0.28584 at
4.0824 bpw. Controls on the same eight matrices and bytes: plain
INT4 0.31521, GPTQ with dynamic scales 0.30038, dampening 0.1
0.29903. Fisher-drop of the second plane on four low-sensitivity
matrices saved 10,852,764 bytes but worsened KLD to 0.39325 and is
rejected. Nine-level refit on twelve remaining dual matrices
worsened KLD to 0.29440 and was not accepted. Honest position:
elastic SDT is below 0.3 but still 0.09933 worse than Q3_K_S
(0.19350) at near-equal size. RCO, outlier channels, and stronger
KD with forced flips remain queued.

### 6.14 Qwen3-4B production controls (2026-12-24)

Under the canonical protocol, Qwen3-4B Q3_K_S measured KLD 0.15152
at 3.7529 bpw and Q3_K_M 0.08483 at 4.128 bpw, against the SDT 4B
anchor of 0.25406 at 3.713 bpw. SDT at 4B is smaller and below 0.3,
but a same-size superiority claim is rejected: Q3_K_S is better at
slightly larger size.

### 6.15 Tucy A Chat 4B branch (2026-12-24)

The looped 4B Tucy model started from a catastrophic dual-ternary
anchor (loop2 KLD 2.82583). Per-matrix Hessian sensitivity, GPTQ,
and elastic allocation brought the smallest under-gate point to
0.28117 at 4.437037 bpw, then selective MLP INT4 upgrades to
2,243,387,758 bytes at 4.360111 bpw with loop2 0.29987, and a
margin version at 0.28264 and 4.404023 bpw with clean collapse
probes. Real rANS entropy coding is lossless and produced a
2,137,423,493-byte file at 4.154166 bpw with full roundtrip hash
equality. Held-out chat KLD was 0.14823 for the margin version.
These are test numbers, not a release claim.

### 6.16 RCO, outlier channels, and forced-flip KD (2026-12-25)

Sparse residual corrections (RCO) on the elastic configuration:
100,000 corrections reached KLD 0.28716 (gain 0.00567,
873,507,568 bytes); 1,000,000 corrections reached the best
Qwen3-1.7B point so far, 0.28366 (gain 0.00917, 878,007,568
bytes, 4.0824 bpw). Outlier INT4 channels with a 5 MB budget
reached 0.28862 and lose to RCO at equal bytes. Stronger KD with
58,480 forced flips worsened KLD to 0.29773 and was rolled back.
The gap to Q3_K_S (0.19350) remains 0.09016.

### 6.17 Size-budget curve: SDT misses every rival budget (2026-12-25)

At exact rival file budgets the best SDT points were 0.30081 at
the Q3_K_S budget (867,252,800 bytes, reference 0.19350), 0.14352
at the Q3_K_M budget (939,539,005 bytes, reference 0.11050), and
0.13888 at the Q4_K_S budget (1,060,190,783 bytes, reference
0.03991). Byte spending order: INT4 for top MLP matrices first,
then top attention, then RCO on residuals. An ideal entropy path
reached 0.14908 at the effective Q3_K_S budget, better than
0.19350, but that is a Shannon bound, not a measured file.

### 6.18 Tied9, single-plane, and INT4 head: speed paths closed (2026-12-25)

Merging the two ternary planes into one 9-level code (tied9,
exact formula c = clamp(round(3*T1 + 3*(a2/a1)*T2), -4, 4))
cost +0.06256 KLD on the dual anchor (0.31887 to 0.38143) and
+0.03805 on elastic (0.29283 to 0.33088), pushing both back
above 0.3. Nine-level refit reached 0.37076; exact ratio
a2 = a1/3 reached 0.38716; elastic8 tied9 refit 0.32866.
Single-plane ternary was catastrophic (12.07773; with one
million RCO corrections 11.44279). An INT4 vocabulary head
(vocab4) cost +0.00884 (0.30167) and left the gate. On the
target phone, SDT decode measured 3.7 tok/s against Q3_K_S at
about 7 to 8.2 tok/s: speed is roughly half, and the target of
at least double Q3_K_S (about 14 tok/s) is unmet. Canonical
resident traffic is about 1.065 GB per token, so 14 tok/s needs
about 14.9 GB/s, above measured phone bandwidth; the resident
layout must shrink, not only the kernel.

### 6.19 Real rANS file smaller than Q3_K_S (2026-12-25)

A streaming rANS exporter built a real file of 823,470,195 bytes
(3.828814 bpw), saving 49,536,861 bytes against the packed form
and 43,782,605 bytes against Q3_K_S, with exact roundtrip on all
197 entries. Reference KLD is the elastic8 point 0.29283, not
re-measured in that run. Honest position: size is now smaller
than Q3_K_S, intelligence is still behind, phone speed unproven.

### 6.20 Qwen3-8B scaling and controls (2026-12-25)

Qwen3-8B anchor vocab4: KLD 0.22249 at 3,640,558,208 bytes
(3.555782 bpw). Elastic allocation (12 MLP matrices INT4)
reached 0.20565 at 3,700,743,184 bytes (3.6146 bpw); exact
student output KLD 0.20138. RCO did not reach its gain gate.
Controls measured 2026-12-25: Q3_K_S 3,769,612,096 bytes, KLD
0.10398, PPL 12.0028, MMLU 0.7123 (812 of 1140); Q3_K_M
4,124,161,856 bytes, KLD 0.05408, PPL 11.6284, MMLU 0.7263.
Teacher PPL 11.0555, MMLU 0.7439 (848 of 1140 questions);
SDT PPL 20.5214, MMLU 0.6272 (715 of 1140). PPL here is
WikiText-2 raw test, 64 chunks of 1,024 tokens, 65,472 scored
tokens. MMLU here is not the full official set: the first 20
questions of each of 57 subjects, 1,140 questions, zero-shot,
letter chosen by highest logit. A real export of 3,700,947,475 bytes
roundtripped exactly. SDT is smaller and below 0.3, but KLD is
about double Q3_K_S. Qwen3-4B Q4_K_S control measured 0.03715.

### 6.21 Tucy A Chat 4B: rest quantization, KD, v3 (2026-12-25)

Quantizing the non-body rest tensors cut them from 386,960,000
to 186,189,496 bytes; wikitext KLD loop2 0.28310, loop4
0.28146, held-out chat loop2 0.15161. Two KD rounds (192 steps
each, student loop2, teacher loop4) gained 0.001329 and
0.001253, each below the 0.002 tie gate, cumulative above it.
The v3 file is 1,924,648,716 bytes (3.740630 bpw), under the
2.00 GB target, wikitext KLD loop2 0.28026 and loop4 0.27851
(not canonical), loader verified on all 187 body and 587 rest
entries. A third KD round gained 0.000250 and was rolled back.
Canonical measurement, external reference parity, and phone
decode speed remain unmeasured. No base model name appears here;
origin is stated only in the licence notice.

### 6.22 GSQ on elastic (2026-12-25)

Selective GSQ with strict rollback over all 28 blocks on top of
the elastic configuration accepted only block 17: KLD 0.29283
to 0.28931, gain 0.00352, size unchanged at 873,007,056 bytes.
The gap to Q3_K_S is still 0.09581. The gain is small and real;
it does not close the intelligence gap.

### 6.23 Ceiling probe: larger KD, heavier QAT, larger calibration (2026-12-26)

From the GSQ-on-elastic point (anchor reproduced exactly at
0.28931, size unchanged at 873,007,056 bytes and 4.0591 bpw),
three arms probed the ceiling of light conversion. Training
data was wikitext-2 train in 256-token chunks, 8192 chunks in
total, about 2.1 million tokens seen. Arm A, larger calibration
with KD on scales, norms, and the INT4 matrices, measured
0.30498 at step 32, 0.28205 at step 64, 0.30091 at step 96,
and 0.28670 at step 128; the step-64 point is the best of the
run, gain 0.00726 from the anchor, and the curve is noisy, so
continuing past the best point made it worse. Arm B, heavier
STE QAT on blocks 20 to 27, started at 0.28752, measured
0.30961, 0.28856, 0.29786, and 0.28722 at steps 32 to 128,
and 0.28544 after hard snap; it did not beat arm A and was
rolled back. Arm C, larger KD for 256 steps at a lower learning
rate, best measured 0.29279 at step 128 and ended at 0.29616;
it did not beat arm A and was rolled back. Best final point:
KLD 0.28205, still 0.08855 behind Q3_K_S at 0.19350. Honest
verdict: scale KD gave a small real gain, heavier QAT and
larger KD at this budget did not raise the ceiling, and the
ceiling of this light conversion path is about 0.28. Closing
the gap to Q3_K_S does not come from these three methods at
this budget.

### 6.24 From 0.28205 to the v3 file at 0.17190, then entropy-coded extras, KD, and elastic slack (2026-12-26)

The lineage matters here, because the first number in this
section, KLD 0.17190 from file, does not come from entropy
coding. Entropy coding is lossless: it changes byte count,
not weights, and therefore not KLD. The quality jump from
the Section 6.23 ceiling point came from elastic upgrades
paid for with real rANS byte slack, plus KD arms whose
in-session gains partly failed to reproduce. The measured
chain is as follows.

The ceiling point of Section 6.23 was KLD 0.28205 at
873,007,056 packed bytes, with 188 dual-ternary matrices and
only 8 elastic INT4 matrices, after GSQ accepted block 17
(0.29283 to 0.28931) and arm A KD on scales, norms, and the
INT4 matrices reached its step-64 best. In the first upgrade
round the small snapshot alone measured 0.28872, not
0.28205, so work continued from the measured anchor. Five
gated elastic batches added 20 INT4 matrices, 28 in total,
and KLD reached 0.25002 at an estimated rANS size of
860,464,275 bytes. KD arm D (learning rate 1e-5) best
measured 0.23962 at step 16 and KD arm E (5e-6) best
measured 0.22929 at step 16, both in session. In the second
round, elastic attention batches at layers 25 and 24 and at
layers 23 and 22 were accepted, 36 INT4 in total, KLD
0.22704, and fine KD arms F, G, and H reached 0.21869.
Elastic layer 21 and KD arm M then recorded 0.21378 in
session at 38 INT4 matrices and an estimated rANS size of
866,629,955 bytes.

That 0.21378 was not the reproducible base. Snapshot restore
between sessions was not exact: 0.22929 restored as 0.23747,
0.21869 as 0.24633, and 0.21378 as 0.22945, a drift of
0.01567 on the last point. Diagnosis found post-elastic
snapshots reproduced exactly across sessions while post-KD
snapshots measured better in their own session than after
restore; the exact cause was not established. The honest
reproducible base for the next round was therefore 0.22945.

The decisive step was measuring the real file instead of
trusting the estimate. The first real rANS file was
843,239,243 bytes, 24,013,557 bytes below Q3_K_S, so the
earlier estimate had been conservative and real slack was
available. That slack was spent on further elastic upgrades
under a strict 0.002 gain gate: attention o at layer 20 to
0.22336, MLP layer 17 to 0.20963, MLP gate and up at layer
18 to 0.20621, attention layer 19 to 0.19942, attention
layer 18 to 0.19481, attention k and v at layers 25 to 22
to 0.19144, MLP and attention at layer 12 to 0.18414, at
layer 11 to 0.17343, at layer 10 to 0.17000, and at layer 6
to 0.16033. The stack reached 76 INT4 and 120 dual-ternary
matrices. Fresh-data KD in this round gave little or
negative gain and was not kept. The 0.16033 is the fp32
snapshot number.

Exporting that stack as the v3 rANS file cost quality in
rounding, not in entropy coding. With norms and row biases
kept in fp32, the v3 file measured 862,725,635 bytes,
4,527,165 bytes below Q3_K_S, roundtrip exact on all 197
entries, at KLD from file 0.17190. The 0.01157 gap from the
0.16033 snapshot is fp16 rounding of alphas, INT4 scales,
and the vocabulary tensor. Diagnosis measured each part
alone from 0.16033: norms to 0.17515, row biases to
0.17228, alphas to 0.16503, INT4 scales to 0.16445, and
vocabulary to 0.16438, which is why norms and row biases
were kept fp32 and the file improved from 0.17794 to
0.17190. Perplexity from the v3 file was 23.2328 against
the teacher at 21.1796, and MMLU from file was 0.4280
against the teacher at 0.5790 on 1,000 questions. So the
0.28205 to 0.17190 jump is explained by 8 to 76 INT4
matrices bought with measured rANS slack, gated batch by
batch, minus fp16 export rounding. No part of that KLD
change is attributed to entropy coding.

Three further steps then closed the remaining gap. First,
the fp16 and fp32 extras (scales, alphas, row biases, norms,
vocabulary lo and scale) were entropy coded with rANS over byte
planes and the all-zero dead masks were omitted. The entropy-only
v4 file measured 841,791,187 bytes, 25,461,613 bytes below the
recorded Q3_K_S file at 867,252,800 bytes, at KLD 0.17190 from
file, exactly matching the v3 file it was derived from, as
lossless coding must. A 4-bit
residual on the vocabulary lo and scale components was the best
single residual variant at 0.16231 and 844,222,541 bytes; alpha
and INT4 residuals and the all-residual combination were worse
and were not kept. One integrity note is recorded honestly: the
fp32 snapshot measured 0.17013 in this session against 0.16033
recorded earlier, the cause was not established, and the
from-file v4a KLD matched v3 exactly, so the file path is exact
even though the snapshot number drifted.

Second, KD on fresh wikitext-103 train data (626,910 tokens,
2,448 chunks of 256 tokens, disjoint arm offsets with no wrap)
trained scales, alphas, row biases, and norms. The best arm
(learning rate 2e-6, step 32) measured 0.16395 in session and
0.16464 in a fresh session, drift 0.00069, a gain of 0.00529
against the fresh-session base of 0.16993, above the 0.002 gate,
and was accepted.

Third, the byte slack was spent on elastic upgrades from
dual-ternary to INT4 under strict rollback with the same 0.002
gate. Accepted upgrades covered layers 4, 3, 8, 1, 13, 14, and
15, attention q and o at layer 17, and attention k and v at
layers 13 down to 10. The final stack is 121 INT4 and 75
dual-ternary matrices with the vocabulary residual only. The
final v4 rANS file is 866,497,621 bytes, 755,179 bytes below
Q3_K_S, SHA256
9facc7080294610a4d9cb7c6bc374dc2c3c7f3162b3c370709cefa0c3139ca8b,
with KLD from file 0.11878 against the recorded Q3_K_S KLD of
0.19350 at 867,252,800 bytes. Slice KLDs are json_tool 0.17697,
general 0.23299, and long_ctx 0.06812. Perplexity from file is
23.1654 against the teacher at 21.1796 on wikitext-2, 128 chunks
of 512 tokens. Residual combinations on the final stack were all
worse or over budget (alpha plus vocab 0.12503 at 869,479,848
bytes, INT4 plus vocab 0.12043 at 874,526,114 bytes, alpha plus
INT4 0.12074 at 875,077,022 bytes, all residuals 0.12284), so
the vocabulary residual alone was kept.

Production-format controls were measured with dequantized
weights in an fp16 model and no activation quantization, on the
same slices: IQ3_XXS 888,064,416 bytes at KLD 0.22961, IQ3_S
1,000,956,672 bytes at 0.18877, Q3_K_M 1,073,242,528 bytes at
0.14774, and a second Q3_K_S file at 1,000,956,320 bytes at
0.20592. Two caveats apply to every comparison in this section.
The control files are larger than the recorded 867,252,800-byte
Q3_K_S reference, and the SDT student uses int8 per-token
activation quantization while the controls were measured without
activation quantization, so this is not an identical-runtime
comparison. The recorded Q3_K_S point itself (0.19350 at
867,252,800 bytes) is from the earlier matched measurement.

A phone GGUF in the nibble9 layout was exported at
1,041,166,048 bytes, SHA256
23f267dd8a24ea41dcc5c6495c67c7e103939b7da94a1a39cb0e81c461630b9b,
with 75 dual, 121 INT4, and 113 norm tensors, 310 tensors in
total. Row bias remains fp16 in the GGUF because the SDT format
fixes its size at O times 2 bytes and fp32 breaks the engine.
Phone speed for this file is unmeasured and no speed claim is
made. MMLU for this point is also unmeasured.

A second KD round on the final elastic stack was then run on
disjoint wikitext-103 train texts (1,274,668 tokens, 4,979
chunks of 256 tokens, four arms of 48 steps). The snapshot base
measured 0.12119 in session. The best in-session candidate
(learning rate 1e-6, step 32) recorded 0.11102, but it did not
reproduce in a fresh session: the values path measured 0.12352,
the raw-parameter path measured 0.11776, and an exported file
measured 0.11800 at 866,758,624 bytes with perplexity 23.0146.
The from-file gain against the accepted final file is 0.00078,
below the 0.002 gate, and the recorded in-session number is not
cross-session reproducible, so the candidate was rejected and
the 0.11878 file above remains the accepted point. The cause
of the in-session versus fresh-session discrepancy is not
established and is recorded as an open measurement-integrity
item; no number from this round is claimed.


![Figure 9: Qwen3-1.7B measured file size vs KLD, final 866,497,621 bytes at 0.11878, v3 862,725,635 bytes at 0.17190, entropy-only 841,791,187 bytes at same 0.17190](figures/fig9_qwen17_size_kld.png)

### 6.25 Qwen3-4B and Qwen3-8B upgrade: elastic at larger sizes (2026-12-27)

The elastic recipe that worked at 1.7B was applied at 4B and
8B under the same rules: sensitivity-ranked upgrades from
dual-ternary to GPTQ INT4 in batches, strict rollback, exact
byte accounting against the Q3_K_S budget, and final numbers
measured from the exported file rather than in session.

Qwen3-4B: the selected file is 1,863,284,886 bytes, 23,712,906
bytes below the Q3_K_S budget, with 152 dual-ternary and 100
INT4 matrices. KLD from file is 0.13384, perplexity 23.4094,
and MMLU 0.5930. In session the elastic stack had reached
0.12980; a KD candidate that looked better in session failed
fresh-session verification and was rejected, so the from-file
number above is the accepted point.

Qwen3-8B: the selected file is 3,756,496,693 bytes, 13,115,403
bytes below the Q3_K_S budget, with 198 dual-ternary and 54
INT4 matrices. KLD from file is 0.15283, perplexity 19.1016,
and MMLU 0.6579 (750 of 1140), all measured after decoding
the exported file, with int8 activation quantization. The PPL
protocol is WikiText-2 raw test, first 64 non-overlapping
1,024-token chunks of non-empty texts joined by newline,
add_special_tokens off, 65,472 scored tokens. The MMLU
protocol is the same 1,140-question subset as Section 6.20,
zero-shot letter by highest logit. KLD slices total 1,647
tokens: general 275, json_tool 350, long_ctx 1,022. KD at 8B gave no accepted gain: every KD arm
measured worse than its 0.13980 in-session base and none was
kept. The in-session versus from-file gap at both sizes is the
same snapshot restore discrepancy recorded in Section 6.24;
its cause is not established, and from-file numbers are the
only ones claimed here.

Honest reading: at 4B and 8B the SDT files are smaller than
Q3_K_S and below the 0.3 gate by a wide margin, with
perplexity and MMLU now measured. A same-session Q3_K_S
control at these exact files has not been rerun in this round,
so no claim of beating Q3_K_S quality at 4B or 8B is made.
At 8B the recorded 2026-12-25 Q3_K_S control (Section 6.20)
measured KLD 0.10398, PPL 12.0028, and MMLU 0.7123, ahead of
the final file on all three metrics, so on the recorded
numbers the 8B file is still behind its rival. That control
was not same-session and its PPL joining and tokenization
differed slightly from the final-file protocol above, and it
ran through llama.cpp while the SDT student ran with int8
activation quantization, so the gap is recorded, not a
same-session verdict.

### 6.26 Tucy A Chat 4B: elastic slack, identity repair, canonical 0.17432 (2026-12-26 to 2026-12-27)

The Tucy branch continued from the v3 point of Section 6.21.
Elastic upgrades spent the rANS slack under a hard
2,000,000,000 byte ceiling in measured batches with rollback;
rest tensors were quantized (loop conditioning, seam state,
and GDP small tensors to INT8, GDP ab projection to INT4,
norms kept in bf16). A collapse failure at longer generation
(distinct-2 0.8884, repeated rate 0.2899, think leak in 11 of
32 prompts) was repaired by generation configuration: strong
identity system prompt, greedy decoding, repetition penalty
1.05, loop2. Creator identity leakage found in testing, where
two of sixteen identity answers named the base model maker,
was repaired with mild identity KD and a compensation round
gated on both WikiText and held-out chat degradation at most
0.002 in loop2 and loop4; the accepted round kept identity
leakage at zero with held-out degradation 0.00138 in loop2 and
0.00146 in loop4. A measured swap step, seven INT4 upgrades
against one downgrade chosen by direct per-matrix measurement,
gave the largest single gain of the round.

Final Tucy point, measured from the exported file: rANS export
1,999,511,290 bytes, 488,710 bytes below the ceiling, loader
verified on all 187 main entries and 587 rest entries by hash.
Canonical held-out KLD is loop1 0.18697, loop2 0.17432, and
loop4 0.16797 on 3,608 scoring positions; canonical large on
11,053 tokens is loop2 0.17479 and loop4 0.16846. Collapse
from file passed: distinct-2 0.9779, repeated rate 0.1510,
think leak zero of 32. Identity from file: leakage zero in 16
prompts, the model names itself Tucy version A from ChukarAI,
and non-English prompts start in English, matching the
English-only first version. The complete file is preserved
locally with matching SHA256.

Still unmeasured for Tucy: phone decode speed, MLX reference
parity, and any Grid claim. No Tucy release is made with this
draft.


### 6.27 Phone speed: 6.4 tokens per second and exact packed resident (2026-12-27)

Phone decode for Qwen3-1.7B SDT was measured inside the phone
app on a Nothing Phone 2a, two threads pinned to the big
cores, with the earlier elastic file at checkpoint KLD
0.28205 (188 dual-ternary matrices, 8 INT4 matrices, vocab
asym6 in an INT8 container, no RCO). Decode reached 6.4
tokens per second with prefill 12 tokens per second, up from
3.7 and then 5.2 in earlier builds, against Q3_K_S at 8.2
tokens per second on the same phone. The kernel is no longer
the main bottleneck: resident traffic is 1,064,710,144 bytes
per token, about 6.8 GB/s effective, close to the Q3_K_S
bandwidth point.

The next step changes no weight and therefore costs no KLD:
exact packed resident layout, dual-ternary body at 56 bytes
per group of 128 weights including scales, and the vocab
asym6 head packed at 102 bytes per block, with roundtrip
verified on all nine dual states and all 64 vocab levels.
Estimated resident traffic falls to about 873,959,424 bytes
per token. That estimate is arithmetic, not a phone
measurement; the packed file phone number is not yet measured
and no speed claim is made for it. Reaching about 14 tokens
per second at batch one needs a further resident reduction or
a different head path, and that remains open.

### 6.28 Fresh-process records, phone speed, and Tucy intelligence (2026-12-28 to 2026-12-30)

This section supersedes the headline numbers of Sections 6.24
to 6.27 where they differ. Every record below was measured from
the exported file in a fresh process. In-session numbers that
did not reproduce from file are reported as rejected, not as
records.

Qwen3-1.7B. The final file is 866,497,621 bytes with 75 dual
and 121 INT4 matrices. Fresh-process decode measures KLD
0.11878391880078414, perplexity 23.16539295869035 against the
teacher at 21.179639153546212, and MMLU 546 of 1140. A later
queue reported KLD 0.11710 and MMLU 553 of 1140 in session, but
fresh decode of that candidate file reproduced the base weights
exactly, KLD 0.11878391880078414 and MMLU 546 of 1140, with the
only file difference a lossless re-encoding of vocabulary
residual components. The 0.11710 claim is therefore withdrawn
and the distance to KLD below 0.1 is 0.01878391880078414, about
a 15.8 percent further reduction, which no proven lever in this
paper reaches. Alpha-ratio funding was also rejected on the
final file: 4-bit ratio cost 0.00477 and 0.00357 KLD in two
runs against a 0.0015 gate.

Phone speed, final file. On a Nothing Phone 2a with 2 threads
on the big cores and the same prompt for every file, the packed
final file (993 MB class GGUF) measured decode 7.8 tokens per
second sustained with prefill 14, and 9.0 decode with prefill 18
in the best round. Q3_K_S (827 MB class) measured 8.7 decode
and 12 prefill sustained, 9.8 and 15 in the best round. IQ3_S
(955 MB class) measured 4.1 decode and 5 prefill sustained, 4.9
and 6 in the best round. SDT decode is therefore close to but
still behind Q3_K_S, prefill is ahead, and both are far ahead of
IQ3_S. N-gram drafting gave no gain in ordinary chat (draft
acceptance 5 of 16, 2 of 12, and 2 of 9 in three rounds) and is
off by default outside code and editing. An exact 56-byte body
layout was rejected by cycle modelling, about 105 to 125 cycles
per 256 weights against about 68.9 for the current layout, so
the kernel work stopped at the measured point rather than
trading intelligence for speed.

Qwen3-4B. The firm record is KLD 0.11422 from file. A
conditional candidate at KLD 0.11096 did not reproduce from
saved state (re-export 0.11871) and is not claimed. The drift
was root-caused: hub kernels in the training stack persisted
after the first train-mode forward and changed in-session KLD;
disabling them made in-session and fresh-process KLD agree.
With that fix, fresh base measured KLD 0.11871, perplexity
19.931153, MMLU 684 of 1140. Two later candidates measured from
file at KLD 0.11218 with MMLU 688 of 1140 but perplexity
20.026070, and KLD 0.10998 with perplexity 19.918144 but MMLU
678 of 1140, below the 686 floor. Both were rejected by the
full gate, so the firm record stays 0.11422.

Qwen3-8B. The record file is 3,768,983,619 bytes at KLD
0.14299 from file, perplexity 18.606471086915565, MMLU 740 of
1140, reproduced exactly in the latest session. The
same-session Q3_K_S control measured KLD 0.10231, perplexity
11.760281, MMLU 806 of 1140, so the real KLD gap is 0.04068.
Entropy coding of extras freed an estimated 1,555,946 bytes
and swap candidates reached KLD 0.13788, 0.13767, and 0.13711
from file, but every candidate had perplexity about 1.2 worse
than the record (19.906548790141905, 19.819759933277457, and
19.877398590596034) and was rejected. Focused KD on the weakest
slice also failed its gate. The 8B record therefore stays
0.14299 and 8B remains behind Q3_K_S on KLD, perplexity, and
MMLU at near-equal size.

Tucy A Chat 4B. The final file is 1,999,928,518 bytes, 71,482
bytes under the 2,000,000,000-byte ceiling, with 127 INT4 and
58 dual body matrices. Canonical KLD is loop2
0.1538685912854361 and loop4 0.14777730145464932, identity
leakage zero on the identity screen, collapse32 and collapse64
passed. Later swap and KD candidates that improved canonical
KLD all leaked identity and were rejected, so this file stands.
HKV16 KV tiering passed its measured gates; LastKV and 2KB
token schemes were rejected as measured. Tucy phone speed and
MLX parity are unmeasured.

Tucy intelligence. Teacher and student were measured on locked
data, MMLU 1140, GSM8K 250, IFEval 200, and tool JSON 100, at
loop1, loop2, and loop4, greedy, temperature 0, seed 42,
maximum 512 tokens, 10,140 of 10,140 records complete. No
overall intelligence percent is claimed because no task
weighting was locked in advance. Loop2: MMLU teacher 791 of
1140, Tucy 762 of 1140, retention 96.33375474083438 percent;
GSM8K 215 of 250 against 213 of 250, retention
99.06976744186046 percent; IFEval 109 of 200 against 116 of
200; tool JSON 51 of 100 against 89 of 100. A scoring audit of
the raw outputs found zero mismatches and showed the tool JSON
gap is format compliance only: the first JSON object was
correct in all 100 outputs of both arms, and failures were
extra text after the JSON, 49 teacher cases against 11 student
cases, so no tool-ability superiority is claimed. The IFEval
difference interval includes zero and no superiority is claimed
there either. Loop4: MMLU 822 against 780 of 1140, retention
94.8905109489051 percent; GSM8K 216 against 226 of 250;
IFEval 100 against 114 of 200; tool JSON 65 against 78 of 100.
Loop1: MMLU 744 against 686 of 1140, retention
92.20430107526882 percent; GSM8K 207 against 195 of 250;
IFEval 114 against 110 of 200; tool JSON 94 against 80 of 100.
Loop2 is therefore the measured operating point: near-teacher
MMLU and GSM8K retention in a 2 GB class file, with loop4
trading more compute for higher teacher scores that the student
follows only partly, and loop1 clearly weaker. One deviation is
disclosed: batched generation text parity was 3 of 8 exact,
below the original 6 of 8 gate, with the same batching applied
to both arms.


![Figure 10: Qwen3-4B firm record 0.11422, Qwen3-8B record 0.14299 against same-session Q3_K_S control 0.10231, Tucy canonical loop2 0.1538685912854361 and loop4 0.14777730145464932](figures/fig10_8b_tucy.png)

![Figure 11: Tucy intelligence retention by loop and task, 10,140 of 10,140 records, no overall percent, tool JSON gap is JSON-only format compliance](figures/fig11_tucy_intelligence.png)

![Figure 12: Qwen3-1.7B final file phone speed on Nothing Phone 2a, decode 7.8 sustained and 9.0 best round against Q3_K_S 8.7 and 9.8, prefill ahead](figures/fig12_phone_speed.png)

## 7. Calibration, vocabulary quantizer, and measurement integrity

### 7.1 Large Hessian calibration

The anchors were built with small calibration, on the order of a few
thousand tokens. Rebuilding with a large calibration bank of 45,325
tokens moved the 6-bit anchor from 0.40526 to 0.39871, a win of
0.00655: real, and much smaller than the 0.02 to 0.08 the literature
suggested. Adding an asymmetric, clip-searched vocabulary quantizer
gave 0.39840, the best anchor measured, a further 0.00031 and below
the win gate. At 4-bit vocabulary the same quantizer upgrade was
worth much more: 0.40469 against 0.43345 for symmetric absmax. The
vocabulary quantizer matters most exactly where the vocabulary is
narrowest.

Two warnings came out of this session. Scale training on the large
bank worsened canonical KLD to 0.44043 despite better held-out
numbers, and the same held-out versus canonical disagreement repeated
in the next session at larger size (held-out improving while
canonical KLD reached 0.42541, worse than its anchor). Held-out
selection is necessary, as Section 6.1 shows, but the current
held-out split is not a reliable proxy for the canonical evaluation
in every configuration, and that disagreement is unresolved.
Separately, an FP16-activation evaluation priced the activation
quantization floor: 0.38396 against the 0.40526 anchor, so int8
per-token activation quantization costs about 0.021 KLD at this
point. That is a ceiling on what activation-side work could return,
not a plan.

### 7.2 The fixed corpus

In the Hessian session the large-bank anchor measured 0.39871 in the
main run and 0.41327 in a continuation run. The calibration corpus
was being rebuilt by streaming public datasets on every run: a seed
fixed the shuffle, but dataset versions were not pinned, stream order
was not fixed, a failing source silently changed the composition, and
no hash of the texts was recorded. Differences near 0.015 KLD cannot
be trusted under those conditions. The fix is a materialized snapshot
with content hashes: 192 selected texts from 208 records, SHA-256 per
text and a final corpus hash,
6b149409c1df5f690728cd8a71d6cdc9458b8abc681f6f5000af843f2cfda04e,
loaded from disk with every hash verified and a hard stop on any
mismatch. On the fixed corpus both anchors reproduced exactly,
0.40526 and 0.39871, which shows the fixed corpus matches the first
Hessian run and that the continuation difference came from the
streaming rebuild or run order. Every future session asserts this
hash before any arm runs. One honest caveat remains: token counts and
source composition were identical in the two Hessian runs, so the
corpus may in fact have been the same and the difference may have
come from model state or arm order. The snapshot removes the variable
and makes the question decidable; it does not by itself prove which
cause produced the 0.41327 reading.

### 7.3 The TF32 artifact

In the first attempt of the fixed-corpus session, TF32 matrix
multiplication was enabled and the anchor read 0.38042 instead of
0.40526, with the large bank at 0.41787 instead of 0.39871. With
TF32 disabled both numbers returned exactly. Approximate matmul is
not admissible for KLD comparisons at this scale, and the 0.38042
reading is invalid and is not used anywhere in this paper. It is
recorded here because it was briefly reported as an improvement
before the cause was found, and the correction belongs in the same
document as the claim. Future sessions assert TF32 is off, assert the
corpus hash, and reproduce the anchor before spending on any arm.

## 8. Closed paths

Negative results are results. Each path below was measured against
its same-session anchor with the 0.002 win gate and is closed in the
form tested. Raw numbers are published per arm.

| Path | Measured outcome | Verdict |
|---|---|---|
| Bias correction | Best held-out variant 0.74747 against anchor 0.69633; full shrink collapsed to 26.40 | Closed |
| CAT-Q style modulation, no LoRA | 0.95048, 0.69954, 0.73922 in three runs against 0.69633 | No gain, closed |
| Official CAT-Q checkpoint, for reference | 0.85330 at body 2.125 bpw, FP16 activations; its released config contains a rank-64 LoRA absent from the paper description | Reference only, not comparable at equal size |
| Rotation preprocessing | CPU outlier measurement: median rotated-to-raw ternary MSE ratio about 0.944, missing the pre-set gate of 0.85 or lower | Closed before GPU spend |
| Dynamic KL recovery | 0.92147 against PTQ 0.72821 | Worse, closed |
| Straight-through block training (Stage B) | 1.07116 against PTQ 0.72763 | Worse, closed |
| Forward-KL recovery recipe | 0.85838 against PTQ 0.72763; an earlier 0.740 result did not reproduce | Closed |
| AYOT calibration | 0.618 at 4-bit vocabulary, 0.593 at 6-bit, about 0.18 worse than anchors | Closed with existing traces |
| Drift-only Hessian compensation | Anchor 0.42597, worse than both banks; scale training on it 0.40327 | Closed |
| Merged adapter requantization | 0.44591 against the 4-bit anchor 0.43345 | Closed |
| One-shot GPTAQ | Gamma 0.1: 0.43818; 0.25: 0.44327; 0.5: 0.71348; 1.0: 4.20323, against large-bank anchor 0.39871 | Closed in one-shot form |
| One-shot Qronos adaptation | Gamma 0.1: 0.45670; 0.25: 0.50254; 1.0: 4.51075 | Closed in one-shot form |
| RoleQ scale placement alone | KLD 3.23931, full collapse; scale overhead fell from 0.205 to 0.013 bpw | Closed as a transfer without the rest of its pipeline |

Three of these deserve a sentence each. The one-shot error
compensation forms applied a shifted target, built from full-bank
drift statistics, to all layers at once: every layer tried to
compensate the accumulated drift of all previous layers in a single
step, and the corrections compounded. Mean target displacement at
full gamma was 38.7 percent of mean absolute weight, which is not a
correction but a different model. This closes the one-shot form, not
the sequential form, in which drift is recomputed after each block is
replaced; that form was then measured in Section 6.5 and gave a modest positive result. The
RoleQ result refutes transferring role-aligned scale placement alone
onto this dual-ternary grid; it does not refute RoleQ, whose published
pipeline also includes a learned rotation and frozen-code scale
distillation, neither of which was present here. The CAT-Q reference
number is not a defeat at equal size: it is a pure ternary model at
lower body bpw with FP16 activations, and no equal-size, equal-eval
comparison exists yet.

![Historical figure 3: closed post-training paths, KLD change versus same-session anchor, elastic allocation and gated KD later succeeded](figures/fig3_closed_paths.png)

## 9. Discussion

### 9.1 The measured floor and the below-0.3 question

The below-0.3 question is now answered with measured files, and
the answer came from elastic allocation, not from the levers
that were expected to close the gap. The dual-only path stalled
above the gate: best honest point 0.35844 after sequential GPTAQ
and medium QAT (Section 6.5), full sequential GSQ 0.32450
against its same-session base (Section 6.7), selective GSQ
0.31887 (Section 6.10), and a ceiling probe at 0.28205 only
after the first elastic step (Section 6.23). Elastic allocation,
upgrading the most sensitive matrices from dual-ternary to GPTQ
INT4 under exact byte accounting, crossed the gate at 1.7B with
8 INT4 matrices at KLD 0.29283 (Section 6.13), and spending the
measured rANS slack on further gated elastic batches, with KD
arms accepted only through fresh-session gates, reached a real
file of 866,497,621 bytes at KLD from file 0.11878, 755,179
bytes below Q3_K_S at 867,252,800 bytes and below its recorded
KLD 0.19350 (Section 6.24). Entropy coding contributed bytes,
not quality: the entropy-only v4 file kept KLD exactly 0.17190
while shrinking from 862,725,635 to 841,791,187 bytes.

The same recipe at larger sizes first produced the historical
2026-12-27 files of Section 6.25, then the fresh-process
records of Section 6.28: Qwen3-4B firm record KLD 0.11422
from file, with later candidates at 0.11218 and 0.10998
rejected by perplexity and MMLU gates; Qwen3-8B record
3,768,983,619 bytes at KLD 0.14299, perplexity
18.606471086915565, MMLU 740 of 1140, against a same-session
Q3_K_S control at KLD 0.10231, perplexity 11.760281, MMLU
806 of 1140, so 8B remains behind its rival at near-equal
size. Tucy A Chat 4B final file is 1,999,928,518 bytes at
canonical loop2 0.1538685912854361 and loop4
0.14777730145464932, with intelligence measured on 10,140 of
10,140 records and loop2 MMLU retention 96.33375474083438
percent and GSM8K retention 99.06976744186046 percent; no
overall intelligence percent is claimed. Two honest limits
remain. First, the long-term KLD target of 0.09 is still not
reached at any size. Second, quality at equal size is not the
same as a released, fast product: final 1.7B phone decode
7.8 tokens per second sustained and 9.0 best round still
trails Q3_K_S at 8.7 and 9.8 although prefill is ahead, and
Tucy phone speed and MLX parity are unmeasured (Section
6.28).

A literature review found no verified 2025 to 2026 PTQ paper
that is near-lossless at a true total of 3 to 4 bpw on Qwen
models of 1B to 4B with comparable KLD evidence; good published
numbers usually carry an FP16 vocabulary head that pushes total
size above 5 bpw. The measured floor reported here is
therefore specific: dual-ternary alone floors in the low 0.30s
at 1.7B under this recipe, and the elastic INT4 mix is what
moves the floor to 0.11878 from file. Whether that mix still
deserves the multiplier-free claim in full is stated plainly:
the INT4 matrices use integer multiply-accumulate kernels, so
the format is multiplier-free only on its dual-ternary part.

### 9.2 What is next, and what it needs

The next steps are no longer crossing 0.3; that gate is passed
at 1.7B, 4B, and 8B with from-file numbers. What remains is
closing the speed and confirmation gaps without losing the
quality already measured. In order: measure phone decode for
the exact packed resident file and for the final 0.11878 file,
whose phone GGUF is exported but unmeasured (Sections 6.24
and 6.27); measure MMLU and generation diagnostics for the
final 1.7B file; rerun same-session Q3_K_S controls beside the
4B and 8B files before any equal-size quality claim at those
sizes (Section 6.25); measure Tucy phone decode and MLX
reference parity (Section 6.26); and resolve the snapshot
restore discrepancy, where post-KD in-session numbers measured
better than after restore and the cause is not established
(Section 6.24). Stronger code-level training toward the 0.09
long-term target remains open and depends on compute beyond
the sessions reported here; public credit for any future
support is given only after it has landed and been used. No
sponsor is named in this draft.

### 9.3 Kernel co-design

Low bits do not automatically mean fast. Measured on a consumer
phone, a 521 MB ternary 2B model decoded at 6.3 tokens per second,
about 3.3 GB/s effective memory read, while a 1.02 GB Q4_K_M model
sustained 11.4 tokens per second, about 11.6 GB/s. The current
ternary kernel uses roughly a quarter of achievable bandwidth; the
bottleneck is compute and weight unpacking, not memory. The SDT
format is therefore co-designed with the phone kernel: block layout
matched to a lookup-table kernel using addition and subtraction,
never unpacking to float, int8 activations, NEON instructions,
fusion, and cache tiling. The engine must support the 6-bit
vocabulary tensor and per-group scales of the current operating
point. SDT phone decode is now measured: 6.4 tokens per second for
the earlier elastic file at checkpoint KLD 0.28205, two threads
on the big cores, against Q3_K_S at 8.2 on the same phone
(Section 6.27). The exact packed resident layout is built and
roundtrip verified, but its phone number is unmeasured, so no
packed speed claim is made. Speed remains behind Q3_K_S until
that measurement exists.

### 9.4 Prior-art positioning

SDT is not the first dual-ternary or sensitivity-placed design.
RoleQ is the closest prior art: role-aligned scales, ternary GPTQ,
frozen-code scale distillation, and an optional sparse second ternary
plane placed by Fisher saliency; at 2.16 bpw on Qwen3-8B it reports
MMLU 62.8 against 76.8 at full precision. Its findings corroborate
the Phase-1 inversion: near 2 bpw, ternary plus planes barely beats
INT2, and error-magnitude rankings fail where loss-sensitivity
rankings succeed. Delta-KLD is closer to the error-magnitude family,
which is a stated risk to the ranking choice, and the move to full
coverage makes the ranking less load-bearing than originally
designed. Dense dual-ternary decomposition at about 3.42 bpw is the
baseline SDT sparsifies. GPTAQ (ICML 2025) and Qronos (ICLR 2026) are
the error-compensation family tested in Section 8 in one-shot form;
LoaQ extends the same idea to sub-block output approximation and is
untested here. CAT-Q is the strongest published ternary PTQ baseline
and has not been measured on this evaluation at equal size. SDT's
distinguishing combination, as measured rather than as designed, is:
full dual-ternary body with a compressed vocabulary tensor counted
honestly in total bpw, the anti-collapse scale-ratio clamp,
held-out-selected scale and norm training, an equal-bpw INT4 control
in Phase 1, KLD with tail behaviour as the headline metric, published
negative results with the same detail as wins, and a kernel
co-design constraint from phone bandwidth measurements.

### 9.5 Future work: image generation models

The dual-ternary format and surgical second plane are
architecture-agnostic, and diffusion transformers are a planned
target after the text model reaches its quality gate. This direction
was recorded on 2026-12-21. The chosen first probe target is Iris-3B,
a 3B open image model under a permissive license, chosen over larger
alternatives because it is the smallest production-class candidate
and has not, to our knowledge, been ternarized. At 3.5 to 4 bpw a 3B
model would occupy roughly 1.3 to 1.5 GB, against about 3 GB at FP8
and 6 GB at FP16, which would make it usable on laptops without a
discrete GPU and on mid-range phones if a lookup-table kernel
sustains bandwidth; those size figures are arithmetic, and no speed
figure is claimed before measurement. The order of work was fixed: text model below the 0.3 gate
first, which Sections 6.13 and 6.24 now report, then a quality
probe of SDT on
the image model against its original and against existing ternary
image models, and only then fine-tuning and distillation, which the
project's designer can direct with graphic-design judgement and data.
An SDT image model would then be a ChukarAI model in its own right,
not only a compressed copy of another model. No image result exists
yet and none is claimed.

## 10. Limitations and missing measurements

- Speed is still behind on decode. The final Qwen3-1.7B file
  measured phone decode 7.8 tokens per second sustained and 9.0
  in the best round, prefill 14 and 18, against Q3_K_S at 8.7
  and 9.8 decode and 12 and 15 prefill (Section 6.28). Prefill
  is ahead and decode is close, but no decode speed win is
  claimed, and the SDT file is larger on the phone (993 MB
  class packed GGUF against 827 MB class Q3_K_S).
- Intelligence confirmation is measured but bounded. Final
  Qwen3-1.7B MMLU is 546 of 1140 and perplexity
  23.16539295869035 against the teacher at 21.179639153546212
  (Section 6.28); the schema_break, thinking_burnout, and
  repetition_loop diagnostics still need reporting for the
  final files. At 4B the firm record is KLD 0.11422 and later
  lower-KLD candidates were rejected by perplexity and MMLU
  gates. At 8B the same-session Q3_K_S control (KLD 0.10231,
  PPL 11.760281, MMLU 806 of 1140) is ahead of the record file
  (KLD 0.14299) on all three metrics, so no equal-size quality
  win is claimed at 8B.
- The 1.7B control comparison has caveats. The production
  controls measured alongside Section 6.24 are larger than the
  recorded 867,252,800-byte Q3_K_S reference and were measured
  without activation quantization, while the SDT student uses
  int8 per-token activation quantization. The recorded Q3_K_S
  point, KLD 0.19350 at 867,252,800 bytes, is from the earlier
  matched measurement.
- In-session measurement drift is root-caused but the rule
  stays. Post-KD in-session numbers repeatedly measured better
  than fresh-process file numbers, including a withdrawn 1.7B
  claim of 0.11710 against a reproduced 0.11878391880078414 and
  a conditional 4B candidate at 0.11096 against re-export
  0.11871. Hub kernels persisting after train-mode forward were
  identified as a cause and disabling them restored agreement
  (Section 6.28). Only from-file numbers in a fresh process are
  claimed for final points.
- Tucy is unconfirmed on device. The final 1,999,928,518-byte
  file measures canonical KLD loop2 0.1538685912854361 and
  loop4 0.14777730145464932 with identity leakage zero,
  collapse passed, and a complete 10,140-record intelligence
  benchmark (Section 6.28), but phone decode speed, MLX
  reference parity, and any Grid claim are unmeasured. No
  overall intelligence percent is claimed.
- Held-out versus canonical disagreement is unresolved
  (Section 7.1). Checkpoint selection on held-out data is more
  honest than selection on the evaluation, but in two later
  configurations held-out improvement accompanied canonical
  worsening.
- Families and sizes are limited. Evidence is Qwen3 at 1.7B,
  4B, and 8B, plus the Tucy A Chat 4B branch. Nothing here
  licenses claims about other families or
  mixture-of-experts models.
- Baseline fairness. The Phase-1 INT4 control reuses SDT's
  layer plan instead of its own ranking, and CAT-Q has not
  been measured on this evaluation at equal total size.
- The long-term target is not reached. KLD 0.09 remains out
  of reach at every measured size; the best firm from-file
  point is 0.11422 at 4B, and 1.7B stands at
  0.11878391880078414, a distance of 0.01878391880078414 from
  below 0.1.
- No model is released with this draft.
- Compute accounting. Session costs were tracked per session
  against caps, but exact final billing, including tax, was
  higher than the running estimates used during the sessions.
  Cost figures in session logs are therefore approximate and
  no cost-efficiency claim is made in this paper.

## 11. Conclusion

SDT began as a surgical allocation hypothesis and was
corrected by measurement three times: low second-plane
coverage loses to INT4 at equal size, an FP16 vocabulary
tensor was consuming the budget the body needed, and
dual-ternary alone floors above the quality gate at 1.7B.
Elastic allocation, upgrading only the most sensitive
matrices to GPTQ INT4 under exact byte accounting, is the
step that crossed the gate: 8 INT4 matrices reached KLD
0.29283 (Section 6.13), and spending measured rANS slack on
further gated elastic batches with fresh-session-gated KD
produced a real Qwen3-1.7B file of 866,497,621 bytes at KLD
from file 0.11878391880078414 in a fresh process, below the
recorded Q3_K_S size and KLD, with perplexity
23.16539295869035 against the teacher at 21.179639153546212
and MMLU 546 of 1140 (Section 6.28). The same recipe produced
a firm Qwen3-4B record at KLD 0.11422 from file and a
Qwen3-8B record at 0.14299, both below their Q3_K_S byte
budgets with perplexity and MMLU measured, with the 8B file
still behind its same-session Q3_K_S control at 0.10231 on
KLD, perplexity, and MMLU, and Tucy A Chat 4B reached
canonical loop2 0.1538685912854361 and loop4
0.14777730145464932 in a 1,999,928,518-byte final file with a
complete intelligence benchmark (Section 6.28). Entropy coding
contributed bytes only and is never credited with quality.

The honest limits are equally clear. Phone decode at 7.8
tokens per second sustained and 9.0 in the best round still
trails Q3_K_S at 8.7 and 9.8, although prefill is ahead; Tucy
phone speed and MLX parity are unmeasured; lower-KLD Qwen
candidates keep failing perplexity or MMLU gates; and the 0.09
long-term KLD target is not reached. No model is released
with this draft. The image-model branch remains future work
after the text confirmation and speed measurements above.

## 12. Reproducibility

Code, specification, session logs, and raw JSON per arm, including
failed arms, are in the public repository under an Apache-2.0
license: https://github.com/ChukarAI/SDT. Results are grouped by
session date under results/. The fixed calibration corpus snapshot
and its hash are recorded in Section 7.2. Judgement rule for every
arm: same-session, same-operating-point anchor, win gate 0.002 KLD,
held-out checkpoint selection where training is involved, TF32 off,
discreteness audit before any quality number is read.

## References

Named works discussed in the text. Only identifiers verified during
the project's literature review are given; unverified identifiers are
not cited.

- GPTAQ: Efficient Finetuning-Free Quantization for Asymmetric
  Calibration. ICML 2025.
- Qronos: Correcting the Past by Shaping the Future in Post-Training
  Quantization. ICLR 2026.
- RoleQ: Role-Aligned Scales for Converting Language Models to
  Ternary. arXiv:2610.21808, submitted 2026-10-15.
- LoaQ: Layer-wise Output Approximation Quantization.
- CAT-Q, ternary PTQ with learnable modulation; official checkpoint
  measured in Section 8.
- GPTQ: Accurate Post-Training Quantization for Generative
  Pre-trained Transformers.
- Xylolabs Qwen3-1.7B GGUF model card, external KLD figures cited
  in Section 9.1: https://huggingface.co/Xylolabs/Qwen3-1.7B-GGUF
- Project-internal sources: SDT_SPEC.md; Phase-1 results; session
  logs of 2026-12-20, 2026-12-21, 2026-12-22, and 2026-12-23; surgery research note of
  2026-12-21; kernel co-design note of 2026-12-17; fixed-corpus
  documentation; sequential GPTAQ preparation note.
