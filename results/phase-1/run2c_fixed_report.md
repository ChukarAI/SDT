# SDT Phase-1 Validation Report — `Qwen/Qwen3-1.7B`

- **Mode:** `joint` | **Granularity:** `matrix` | **Activations:** `int8_per_token` | **Group Size:** `128`
- **Upgrades:** Hessian-Grid=`True`, SwiGLU-Smooth=`False`, GPTQ=`True`, Row-Bias=`True`, Critical-Tokens=`True`
- **External `collapse_diagnostics.py`:** `True`

## Pareto Sweep Results

| Run | Body BPW | Total BPW | Est MB | KLD (All) | KLD (JSON) | KLD p99 | Same Top-P | Schema Break | Burnout | Rep Loop |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SDT_matrix_000pct_T2` | 1.732 | 2.594 | 532 | 7.54330 | 4.26186 | 26.59401 | 0.1973 | n/a | n/a | n/a |
| `SDT_matrix_025pct_T2` | 2.165 | 2.950 | 605 | 3.75876 | 2.39358 | 14.75788 | 0.3242 | n/a | n/a | n/a |
| `BASE_T1_INT4_eq_025pct` | 2.163 | 2.947 | 604 | 4.05625 | 2.34965 | 16.64715 | 0.2999 | n/a | n/a | n/a |
| `SDT_matrix_035pct_T2` | 2.340 | 3.092 | 634 | 3.14426 | 1.73968 | 14.43065 | 0.3928 | n/a | n/a | n/a |
| `BASE_T1_INT4_eq_035pct` | 2.342 | 3.095 | 635 | 3.32662 | 1.98464 | 14.63501 | 0.3692 | n/a | n/a | n/a |
| `SDT_matrix_050pct_T2` | 2.597 | 3.303 | 677 | 2.43349 | 1.31500 | 14.13032 | 0.4760 | n/a | n/a | n/a |
| `BASE_T1_INT4_eq_050pct` | 2.597 | 3.304 | 678 | 2.03495 | 1.33090 | 11.53244 | 0.5228 | n/a | n/a | n/a |
| `SDT_matrix_075pct_T2` | 3.033 | 3.660 | 751 | 0.65112 | 0.51759 | 6.01668 | 0.7583 | n/a | n/a | n/a |
| `BASE_T1_INT4_eq_075pct` | 3.025 | 3.653 | 749 | 2.48406 | 1.64558 | 12.39311 | 0.4529 | n/a | n/a | n/a |
| `SDT_matrix_100pct_T2` | 3.457 | 4.007 | 822 | 0.35755 | 0.42072 | 5.27434 | 0.8294 | n/a | n/a | n/a |

## Top 15 Most Sensitive Layers (Surgical Priority)

1. `model.layers.0.self_attn.v_proj` — score `0.145510`
2. `model.layers.27.mlp.up_proj` — score `0.081360`
3. `model.layers.19.self_attn.k_proj` — score `0.081130`
4. `model.layers.16.mlp.up_proj` — score `0.058390`
5. `model.layers.3.self_attn.k_proj` — score `0.056900`
6. `model.layers.0.mlp.up_proj` — score `0.055990`
7. `model.layers.0.mlp.down_proj` — score `0.050830`
8. `model.layers.21.self_attn.k_proj` — score `0.048670`
9. `model.layers.21.mlp.down_proj` — score `0.047520`
10. `model.layers.5.mlp.down_proj` — score `0.044990`
11. `model.layers.0.self_attn.o_proj` — score `0.044340`
12. `model.layers.20.self_attn.k_proj` — score `0.039940`
13. `model.layers.3.self_attn.o_proj` — score `0.037860`
14. `model.layers.8.mlp.down_proj` — score `0.037290`
15. `model.layers.2.self_attn.v_proj` — score `0.034330`

## Automated Go / No-Go Verdict

**STOP / RETHINK PTQ**: Even high-ratio Dual-Ternary exceeded 0.08 KLD under pure PTQ. Check --act-quant fp16 ablation to isolate INT8 activation sensitivity vs weight error.
