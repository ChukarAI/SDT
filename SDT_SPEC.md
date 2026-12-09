# Surgical Dual-Ternary (SDT) — Technical Specification & Experimental Protocol

**Organization:** ChukarAI (Chukar Lab)  
**Target Hardware (Phase 1):** Kaggle `2x NVIDIA T4` (16 GB VRAM each, FP32/FP16; no native BF16)  
**Target Deployment:** Local CPU (`bitnet.cpp` / `ggml` multiplier-free kernels) & low-VRAM consumer GPUs  
**Primary Validation Model (Phase 1):** `Qwen/Qwen3-1.7B`  
**Secondary Validation Model (Phase 2):** `LiquidAI/LFM3-1.7B` (Tri-Hybrid architecture)

---

## 1. Executive Summary & Core Hypothesis

Pure 1-bit (binary) and 1.58-bit (single-ternary) Post-Training Quantization (PTQ) severely degrades small, overtrained language models ($1.5\text{B}\text{--}8\text{B}$). Crucially, failure is **asymmetric**: models often retain acceptable prose perplexity while suffering catastrophic collapse on **structured outputs (`schema_break`)**, **reasoning termination (`thinking_burnout`)**, and **agentic loops (`repetition_loop`)**.

Conversely, applying full Dual-Ternary ($T_1 + T_2$, 9 levels) to 100% of layers pushes effective weight size to $\approx 3.3\text{--}3.45\text{ BPW}$, where it must compete directly with mature `Q4` / `IQ3` formats.

**SDT Hypothesis:** By keeping the bulk of the model at 1.58-bit single-ternary ($T_1$) and **surgically** applying a second ternary residual plane ($T_2$) *only* to the most sensitive matrices or output rows—selected via **Critical-Token-Weighted Surgery**—we can preserve a **100% multiplier-free** architecture at $\approx 2.0\text{--}2.6\text{ body BPW}$ while preventing agentic and structural collapse without expensive Quantization-Aware Training (QAT).

---

## 2. Mathematical Formulation

For any quantized `nn.Linear` weight matrix $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$:

### 2.1 Single-Ternary Plane ($T_1$)
Standard layers are quantized to 3 levels ($T_1 \in \{-1, 0, +1\}^{d_{\text{out}} \times d_{\text{in}}}$) with per-row or per-group scale $\alpha_1 > 0$ and optional per-row multiplier-free bias $\beta \in \mathbb{R}^{d_{\text{out}}}$:
$$\hat{W}_1 = \alpha_1 T_1 + \beta \mathbf{1}^T$$

### 2.2 Dual-Ternary Planes ($T_1 + T_2$)
Surgically selected sensitive layers (or continuous subsets of sensitive output rows) receive a second ternary plane $T_2 \in \{-1, 0, +1\}$ with scale $\alpha_2 > 0$:
$$\hat{W}_2 = \alpha_1 T_1 + \alpha_2 T_2 + \beta \mathbf{1}^T$$

At inference time on CPU, the linear projection remains **100% multiplier-free** and reuses existing ternary kernels twice:
$$y = \alpha_1 (T_1 x) + \alpha_2 (T_2 x) + \beta \left(\sum_{j=1}^{d_{\text{in}}} x_j\right)$$
*(Note: $\sum_j x_j$ is computed once per layer input vector; overhead is negligible.)*

### 2.3 Scale Ratio Constraint (Anti-Level-Collapse)
Unconstrained fitting of $(\alpha_1, \alpha_2)$ can cause $\alpha_2 / \alpha_1 \approx 0.5$, collapsing distinct levels (e.g., $\alpha_1(+1) + \alpha_2(-1) \approx \alpha_1(0) + \alpha_2(+1)$) from 9 levels down to 5–7.
* **Constraint:** Enforce $0.25 \le \frac{\alpha_2}{\alpha_1} \le 0.44$ (where $1/3$ yields 9 uniform levels $\{-4,\dots,+4\}\cdot s$, and the range adapts to Gaussian weight distributions).

### 2.4 Elastic vs. Joint Modes (Explicit Comparison)
1. **Elastic Mode (Residual):** Fit and freeze $(\alpha_1, T_1)$ first, then fit $(\alpha_2, T_2)$ on the residual $R = W - \hat{W}_1$. Enables tiered loading from a single file (base $T_1$ + optional $T_2$ boost pack).
2. **Joint Mode:** Jointly assign each weight to the nearest of the 9 levels $\{\alpha_1 t_1 + \alpha_2 t_2\}$, followed by 2-step closed-form $2 \times 2$ least-squares refinement of $(\alpha_1, \alpha_2)$. Higher accuracy, non-elastic.

---

## 3. Zero-Runtime-Overhead PTQ Enhancements (Ablation Switches)

All four enhancements below add **zero** runtime operations during inference and must be implemented as toggleable boolean flags (`True/False`) in Phase 1 to verify individual impact:

1. **`use_hessian_threshold_search` (Diagonal Hessian + Threshold Grid):**
   * Collect input channel energy $d_j = \mathbb{E}[x_j^2]$ during calibration.
   * Replace naive `absmean` with a vectorized grid search (15–20 threshold candidates $\Delta$) minimizing weighted error $\sum_j d_j (w_j - \hat{w}_j)^2$, with closed-form optimal scale:
     $$\alpha^* = \frac{\sum_j d_j w_j t_j}{\sum_j d_j t_j^2}$$
2. **`use_swiglu_smoothing` (Exact `up_proj` / `down_proj` Smoothing):**
   * `down_proj` is the primary source of activation outliers in SwiGLU blocks.
   * Exploit linearity of `up_proj`: divide output rows of `up_proj` by $s$ ($\tilde{W}_{\text{up}} = \text{diag}(s^{-1}) W_{\text{up}}$) and multiply input columns of `down_proj` by $s$ ($\tilde{W}_{\text{down}} = W_{\text{down}}\,\text{diag}(s)$). Mathematically exact, zero inference overhead.
3. **`use_gptq_diffusion` (Column-wise Error Diffusion):**
   * Standard GPTQ-style error compensation using inverse Hessian $H^{-1}$ applied over the 3-level ($T_1$) or 9-level ($T_1 + T_2$) grid.
4. **`use_row_bias` (Multiplier-Free Per-Row Bias $\beta_i$):**
   * Absorbs weight asymmetry at $<0.005\text{ BPW}$ storage cost.

---

## 4. Surgical Selection & CPU-Friendly Granularity

### 4.1 Granularity Rules (Strict CPU Constraint)
* **FORBIDDEN:** Unstructured element-wise sparsity on $T_2$ (bitmask costs $+1.0\text{ BPW}$ and destroys SIMD throughput) and scattered group-wise $T_2$ (causes branch misprediction in CPU loops).
* **ALLOWED:**
  1. **Matrix-level surgery (Phase 1A):** Entire `nn.Linear` module receives $T_2$.
  2. **Row-wise continuous surgery (Phase 1B):** Only the top-$k\%$ most sensitive output rows of a layer receive $T_2$, stored as a compact dense submatrix and scattered-added to the output indices.

### 4.2 Critical-Token-Weighted Surgery
During calibration, structural and control tokens are weighted **$5\times\text{--}10\times$** higher than standard prose tokens when accumulating $d_j = \mathbb{E}[x_j^2]$ and measuring sensitivity:
* JSON/code syntax tokens (`{`, `}`, `[`, `]`, `"`, `:`)
* Tool call names and argument keys
* Reasoning & termination boundaries (`<think>`, `</think>`, `<|im_end|>`, EOS)

### 4.3 Sequential Error Propagation & KV-Cache Guard
* **Sequential Calibration:** Quantize transformer blocks sequentially ($l = 0 \to L-1$), feeding the *actual quantized output* of block $l-1$ as input to block $l$.
* **KV-Cache Check:** Single-step teacher-forced KLD can miss KV-cache drift. Track `KV-MSE` specifically on `k_proj` and `v_proj` outputs to prevent `thinking_burnout` and `context_drift`.

---

## 5. Experimental Protocol (Kaggle `2xT4`)

### 5.1 Realism & Accounting Rules
* **Activation Quantization Switch (`act_quant`):** Support `"fp16"` (diagnostic) and `"int8_per_token"` (mandatory for Go/No-Go acceptance, matching `bitnet.cpp` `W1.58A8` reality).
* **Dual BPW Reporting:** Always report both:
  * `body_bpw`: Effective bits per weight of quantized transformer linear layers (counting 5 trits/8 bits = `1.60` + scale overhead).
  * `total_bpw`: Full model size including `embed_tokens`, `lm_head` (modeled at `Q6_K`/`Q8_0` parity), `RMSNorm`, and non-linear layers (`Conv1d` in LFM3).
* **Untouched Layers:** Never quantize `embed_tokens`, `lm_head`, `RMSNorm`, `LayerNorm`, or `Conv1d`.

### 5.2 Mandatory Baselines & Pareto Sweep
On `Qwen/Qwen3-1.7B` (run in FP32 on T4 to avoid FP16 overflow during calibration; ~7 GB VRAM):
1. **FP32 Reference** (Baseline)
2. **100% Single-Ternary ($T_1$)** — $0\%$ $T_2$
3. **SDT Pareto Sweep:** $T_2$ budget at `15%`, `25%`, `40%`, `60%` of linear parameters
4. **100% Dual-Ternary ($T_1 + T_2$)** — $100\%$ $T_2$
5. **Equal-BPW Competitor (`T1 + INT4`):** Exact same sensitive layers/rows as SDT, but quantized to standard grouped `INT4` instead of $T_1 + T_2$. *(Critical control to prove whether multiplier-free Dual-Ternary is competitive with mixed `T1 + Q4`.)*

### 5.3 Evaluation Metrics & Quarantine Rule
* **STRICT QUARANTINE (Fail-Closed):** Calibration and validation prompts MUST be 100% public synthetic/open-source prompts. **NEVER** use any item from Vibe Bench's 6 private suites (`state_machine`, `chukar_math`, `chukar_patch`, `tool_schema_torture`, `chukar_agent_loop`, `repo_needle_32k`).
* **Separate Calibration vs. Eval Sets:** Zero prompt overlap between calibration (e.g., 64 mixed prose/JSON/tool/thinking samples) and evaluation.
* **Metrics Logged per Run:**
  * `Mean KLD`, `KLD p99`, `KLD max`, and `Top-1 Flip Rate` vs. FP32 (sliced by **Prose** vs. **JSON/Tool/Code**).
  * Generation diagnostics using `collapse_diagnostics.py` (`empty_output`, `thinking_burnout`, `repetition_loop`, `schema_break`, `token_gibberish`).

---

## 6. Go / No-Go Decision Matrix (Phase 1)

| Outcome on `Qwen3-1.7B` (`act_quant="int8_per_token"`) | Interpretation | Next Action |
| :--- | :--- | :--- |
| At $\le 35\%$ $T_2$ ($\approx 2.2\text{--}2.5\text{ body BPW}$): `KLD <= 0.05`, `schema_break` & `thinking_burnout` near FP32, competitive with `T1 + INT4` | **Strong GO** | Run Phase 2 validation on `LiquidAI/LFM3-1.7B` and scale check on 4B/8B; prototype `ggml` / `bitnet.cpp` dual-plane execution. |
| Only survives at $\ge 60\%$ $T_2$ ($> 2.7\text{ body BPW}$) or loses badly to Equal-BPW `T1 + INT4` | **Iterate** | Inspect ablation table; add lightweight block-wise scale/weight refinement (OmniQuant-style, ~20 min on T4). |
| Collapses even at $100\%$ $T_2$ on tool-calling / thinking | **STOP (No-Go on pure PTQ)** | Pivot away from pure PTQ for <2B overtrained models; investigate lightweight QAT/LoRA repair. |