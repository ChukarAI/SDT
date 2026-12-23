# Sequential GPTAQ and medium QAT, Qwen3-1.7B, 2026-12-23

Operating point: 100 percent T2 coverage, 6-bit asymmetric-clip
vocabulary, 3.962 total bpw. Session wall time 458.27 minutes.
Anchors reproduced exactly from the previous session.

| Stage | KLD |
|---|---:|
| Anchor absmax | 0.39594 |
| Anchor asym_clip | 0.39506 |
| Sequential GPTAQ, 28 blocks | 0.38805 |
| medqat1, low LR, best held-out step 500, early stop 900/2700 | 0.35866 |
| medqat2, low LR seed 2, best held-out step 650, early stop 1050/2700 | 0.36675 |
| medqat3, base LR, best held-out step 300, early stop 700/1800 | **0.35844** |

Best honest 1.7B point: 0.35844, improvement 0.02300 over the
previous best 0.38144, still 0.05844 above the KLD 0.3 release
gate. No model release follows from this session.

Entropy and scale audit on the sequential GPTAQ bank: entropy
coding saving 0.10378 total bpw, 8-bit log scale saving 0.10238
total bpw, combined 0.20617 total bpw file-size saving with
transcode at load. Scale-rounding KLD cost not yet measured.
See entropy_scale_audit.json.

By Nikan Wystaf, ChukarAI.
