# Full sequential GSQ, 2026-12-24

Qwen3-1.7B, 100 percent T2 coverage, 6-bit asymmetric-clip
vocabulary, 3.9619 total bpw. Limited-scale GSQ applied
sequentially to all 28 blocks, best snapshot kept, worsening
blocks rolled back. Wall time 531 minutes.

Same-session base 0.35346, with the anchor drift caveat of
the pilot session (reference point 0.35844, drift 0.00498
unexplained). Gains are judged only against the same-session
base.

| Point | KLD |
|---|---:|
| Same-session base | 0.35346 |
| GSQ pilot, 4 blocks, limited scale | 0.33130 |
| Full sequential GSQ, best snapshot after block 18 | **0.32450** |
| Full sequential GSQ, fp_act | 0.32062 |
| Release gate | 0.30000 |

Improvement against the same-session base: 0.02896.
Distance to the 0.3 release gate: 0.02450. KLD below 0.3
was not reached and this checkpoint is not a release.
Perplexity, benchmark, export, and matched-format
confirmation are still missing.

Artifact record: final.json, 180387 bytes, sha256
f0bf8839cb2dafa65407531dc2e6df4d39a1d2d912a3d34a05c233a431fd099a.
Best snapshot state file, 3000353513 bytes, sha256
e0bfcb87f07ad6e59f9b80baa860cdd7ef92b2b575698b7e58056d21abbd8990.

By Nikan Wystaf, ChukarAI.
