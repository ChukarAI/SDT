# Held-out scale training session (2026-12-21)

Best arm: vocab6 g128 base rate, 900 steps, KLD 0.38282 against anchor
0.40526, with checkpoint selected on a held-out split (432 train / 48
held-out on-policy texts), not on the canonical eval. This is the most
honest SDT point so far; the earlier 0.3738 was selected on the eval
itself and is optimistic.

Other arms: low rate 0.39093, high rate 0.41756 rejected, auxiliary
data 0.40803 rejected, vocab5 0.39900, vocab4 g256 0.45292 rejected,
vocab6 g64 0.41798 rejected, vocab6 g256 0.40607.
