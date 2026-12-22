# Qwen3-4B scaling session, 2026-12-22

By Nikan Wystaf, ChukarAI. Full second-plane coverage, compressed
vocabulary, same protocol as the 1.7B sessions, win gate 0.002 KLD,
held-out checkpoint selection where training is involved, TF32 off.

| Arm | Configuration | Total bpw | KLD |
|---|---|---:|---:|
| arm1 anchor | 6-bit vocabulary, absmax | 3.713 | **0.25406** |
| arm2 anchor | 6-bit vocabulary, asym_clip | 3.725 | 0.25552 |
| arm3 anchor | 4-bit vocabulary, absmax | 3.520 | 0.27634 |
| arm4 anchor | 4-bit vocabulary, asym_clip | 3.532 | 0.26932 |
| arm5 scales | 6-bit asym_clip, base schedule | 3.725 | 0.25947 |
| arm6 scales | 4-bit asym_clip, base schedule | 3.532 | 0.26601 |

The best point is the plain 6-bit absmax anchor at KLD 0.25406,
below 0.3 with no scale training. Scale training worsened the
6-bit point (0.25947 against its 0.25552 anchor) and improved the
4-bit point by 0.00331 (0.26601 against 0.26932), still behind the
6-bit anchor. Perplexity, benchmark, and export confirmation are
still missing, so this is a KLD result, not a released model.
