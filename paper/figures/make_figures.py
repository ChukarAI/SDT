#!/usr/bin/env python3
"""Publication figures for the SDT paper. Verified numbers only, from sdt-paper-draft.md."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import os

OUT = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 200,
})
INK = "#1a1a2e"; ACCENT = "#0f766e"; WARN = "#b45309"; BAD = "#b91c1c"; GREY = "#6b7280"; BLUE = "#1d4ed8"

def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".svg"), bbox_inches="tight")
    plt.close(fig)
    print(name)

# 1. KLD progression
labels = ["75% T2\nFP16 vocab\n(old point)", "100% T2\n4-bit vocab", "100% T2\n6-bit vocab\n(anchor)", "Scale/norm training\nheld-out selected\n(best honest)"]
vals = [0.69633, 0.43345, 0.40526, 0.38282]
fig, ax = plt.subplots(figsize=(8.2, 4.6))
ax.plot(range(4), vals, color=ACCENT, lw=2.4, marker="o", ms=8, zorder=3)
for i, v in enumerate(vals):
    ax.annotate(f"{v:.5f}" if i == 3 else f"{v:.5f}", (i, v), textcoords="offset points",
                xytext=(0, 12), ha="center", fontsize=10, fontweight="bold", color=INK)
# optimistic point
ax.scatter([3], [0.3738], s=90, facecolors="none", edgecolors=WARN, linewidths=2, zorder=4)
ax.annotate("0.3738 eval-selected\n(optimistic, not headline)", (3, 0.3738),
            textcoords="offset points", xytext=(-8, -30), ha="right", fontsize=9, color=WARN)
ax.axhline(0.30, color=BAD, lw=1.6, ls="--")
ax.text(0.02, 0.312, "Release gate: KLD below 0.30 (not reached)", color=BAD, fontsize=9.5)
ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel("KLD vs FP16 teacher (lower is better)")
ax.set_title("SDT KLD progression on Qwen3-1.7B, 2026-12-21 sessions")
ax.set_ylim(0.26, 0.78)
save(fig, "fig1_kld_progression")

# 2. Vocab sweep bpw vs KLD
pts = [("4-bit vocab", 3.5627, 0.43345), ("5-bit vocab g128", 3.74, 0.40227),
       ("6-bit vocab g128", 3.947, 0.40526), ("8-bit vocab", 4.2862, 0.39239)]
fig, ax = plt.subplots(figsize=(8.2, 4.6))
xs = [p[1] for p in pts]; ys = [p[2] for p in pts]
ax.plot(xs, ys, color=BLUE, lw=2.2, marker="o", ms=8)
offsets = [(6, 14), (34, 14), (0, -30), (0, 12)]
for (lab, x, y), off in zip(pts, offsets):
    ax.annotate(f"{lab}\n{y:.5f} at {x:.3f} bpw" if "5-bit" not in lab else f"{lab}\n{y:.5f} at about 3.74 bpw",
                (x, y), textcoords="offset points", xytext=off, ha="center", fontsize=9)
ax.scatter([5.3779], [0.69633], s=80, color=BAD, marker="x", linewidths=2.2)
ax.annotate("Old point: 75% T2, FP16 vocab\n0.69633 at 5.3779 bpw", (5.3779, 0.69633),
            textcoords="offset points", xytext=(-70, 8), ha="center", fontsize=9, color=BAD)
ax.axhline(0.30, color=BAD, lw=1.4, ls="--")
ax.text(3.55, 0.312, "Release gate 0.30", color=BAD, fontsize=9)
ax.set_xlabel("Total bits per weight, whole model including vocabulary tensor")
ax.set_ylabel("KLD vs FP16 teacher (lower is better)")
ax.set_title("Vocabulary width sweep at 100% T2 coverage")
ax.set_xlim(3.38, 5.55); ax.set_ylim(0.27, 0.76)
save(fig, "fig2_vocab_sweep")

# 3. Closed paths: delta vs same-session anchor
closed = [
    ("CAT-Q modulation (best)", 0.69954 - 0.69633),
    ("Merged adapter requantize", 0.44591 - 0.43345),
    ("Drift-only Hessian", 0.42597 - 0.39871),
    ("One-shot GPTAQ (best gamma)", 0.43818 - 0.39871),
    ("Bias correction (best)", 0.74747 - 0.69633),
    ("One-shot Qronos (best gamma)", 0.45670 - 0.39871),
    ("Forward-KL recipe", 0.85838 - 0.72763),
    ("AYOT calibration (6-bit)", 0.593 - 0.40526),
    ("Dynamic KL", 0.92147 - 0.72821),
    ("Straight-through block training", 1.07116 - 0.72763),
]
closed.sort(key=lambda t: t[1])
fig, ax = plt.subplots(figsize=(8.6, 5.2))
names = [c[0] for c in closed]; deltas = [c[1] for c in closed]
ax.barh(names, deltas, color=BAD, alpha=0.82, height=0.62)
for i, d in enumerate(deltas):
    ax.text(d + 0.008, i, f"+{d:.3f}", va="center", fontsize=9)
ax.axvline(0, color=INK, lw=1.2)
ax.set_xlabel("KLD change vs same-session anchor (positive means worse; win gate was -0.002)")
ax.set_title("Closed post-training paths: none beat its anchor")
ax.set_xlim(0, 0.42)
ax.text(0.415, 0.35, "RoleQ placement alone: KLD 3.23931, off scale, closed as a transfer.",
        ha="right", fontsize=9, color=GREY, style="italic")
save(fig, "fig3_closed_paths")

# 4. Phase-1 Pareto
cov = [0, 25, 50, 75, 100]
sdt = [7.54330, 3.75876, 2.43349, 0.65112, 0.35755]
int4_cov = [25, 50, 75]
int4 = [4.05625, 2.03495, 2.48406]
fig, ax = plt.subplots(figsize=(8.2, 4.8))
ax.plot(cov, sdt, color=ACCENT, lw=2.4, marker="o", ms=8, label="SDT (Phase-1 protocol, FP16 vocab)")
ax.plot(int4_cov, int4, color=WARN, lw=2.2, marker="s", ms=7, ls="--", label="Equal-bpw INT4 control")
for x, y in zip(cov, sdt):
    off = (0, -20) if x == 25 else (0, 10)
    ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=off, ha="center", fontsize=9)
for x, y in zip(int4_cov, int4):
    off = (0, 10) if x == 25 else (0, -18)
    ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=off, ha="center", fontsize=9, color=WARN)
ax.annotate("50% inversion:\nINT4 wins", (50, 2.03495), textcoords="offset points",
            xytext=(38, -34), fontsize=9.5, color=WARN,
            arrowprops=dict(arrowstyle="->", color=WARN, lw=1.2))
ax.set_yscale("log")
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
ax.set_xlabel("Second ternary plane (T2) coverage of body parameters (%)")
ax.set_ylabel("KLD, all slices (log scale, lower is better)")
ax.set_title("Phase-1 sweep: low-coverage surgical hypothesis fails")
ax.set_xticks(cov); ax.legend(frameon=False, fontsize=9.5, loc="lower left")
save(fig, "fig4_phase1_pareto")
print("done")

# 5. KLD progression including 2026-12-23 sequential GPTAQ + medium QAT
labels5 = ["Anchor\nasym_clip", "Sequential\nGPTAQ", "medqat1\nlow LR", "medqat2\nlow LR seed 2", "medqat3\nbase LR\n(best honest)"]
vals5 = [0.39506, 0.38805, 0.35866, 0.36675, 0.35844]
fig, ax = plt.subplots(figsize=(8.2, 4.6))
ax.plot(range(5), vals5, color=ACCENT, lw=2.4, marker="o", ms=8, zorder=3)
ax.axhline(0.38144, color=GREY, lw=1.4, ls=":")
ax.text(3.55, 0.3835, "Previous best 0.38144", color=GREY, fontsize=9, ha="right")
ax.axhline(0.30, color=BAD, lw=1.6, ls="--")
ax.text(0.02, 0.305, "Release gate: KLD below 0.30 (not reached, gap 0.05844)", color=BAD, fontsize=9.5)
for i, v in enumerate(vals5):
    ax.annotate(f"{v:.5f}", (i, v), textcoords="offset points", xytext=(0, 12),
                ha="center", fontsize=10, fontweight="bold", color=INK)
ax.set_xticks(range(5)); ax.set_xticklabels(labels5, fontsize=9)
ax.set_ylabel("KLD vs FP16 teacher (lower is better)")
ax.set_title("Sequential GPTAQ and medium QAT on Qwen3-1.7B, 2026-12-23, 3.962 total bpw")
ax.set_ylim(0.27, 0.43)
save(fig, "fig5_gptaq_medqat")

# 6. Entropy and scale file-size saving breakdown
fig, ax = plt.subplots(figsize=(8.2, 4.2))
parts = ["Entropy coding\nof ternary codes", "8-bit log scales\ninstead of FP16"]
saves = [0.10378, 0.10238]
bars = ax.barh(parts, saves, color=[ACCENT, BLUE], height=0.45)
for b, v in zip(bars, saves):
    ax.annotate(f"{v:.5f} bpw", (v, b.get_y() + b.get_height()/2),
                textcoords="offset points", xytext=(8, 0), va="center",
                fontsize=10, fontweight="bold", color=INK)
ax.set_xlabel("Measured file-size saving, total bpw (transcode at load)")
ax.set_title("Code and scale audit saving: 0.20617 total bpw combined")
ax.set_xlim(0, 0.14)
ax.invert_yaxis()
save(fig, "fig6_entropy_saving")

# 7. GSQ dual-plane pilot, 4 of 28 blocks, 2026-12-23
blocks7 = [0, 9, 18, 27]
limited7 = [0.34541, 0.33761, 0.33721, 0.33130]
frozen7 = [0.34028, 0.32960, 0.32316, 0.33285]
refit7 = [0.35346, 0.35297, 0.35297, 0.35297]
fig, ax = plt.subplots(figsize=(8.2, 4.8))
ax.axhline(0.35346, color=GREY, lw=1.4, ls=":")
ax.text(27, 0.3546, "Same-session base 0.35346", color=GREY, fontsize=9, ha="right")
ax.axhline(0.30, color=BAD, lw=1.6, ls="--")
ax.text(27, 0.303, "Release gate 0.30 (not reached)", color=BAD, fontsize=9.5, ha="right")
ax.plot(blocks7, refit7, color=GREY, lw=2.0, marker="s", ms=7, label="Refit only (control), final 0.35297")
ax.plot(blocks7, limited7, color=ACCENT, lw=2.4, marker="o", ms=8, label="GSQ limited scale, final 0.33130")
ax.plot(blocks7, frozen7, color=BLUE, lw=2.4, marker="^", ms=8, label="GSQ frozen scale, final 0.33285")
for x, y in zip(blocks7, limited7):
    ax.annotate(f"{y:.5f}", (x, y), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=9, color=ACCENT, fontweight="bold")
for x, y in zip(blocks7, frozen7):
    ax.annotate(f"{y:.5f}", (x, y), textcoords="offset points", xytext=(0, -18), ha="center", fontsize=9, color=BLUE, fontweight="bold")
ax.set_xticks(blocks7); ax.set_xlabel("Pilot block completed (4 of 28 blocks only, no extrapolation)")
ax.set_ylabel("KLD vs FP16 teacher (lower is better)")
ax.set_title("GSQ dual-plane pilot on Qwen3-1.7B, 2026-12-23")
ax.set_ylim(0.29, 0.365); ax.legend(frameon=False, fontsize=9, loc="lower left")
save(fig, "fig7_gsq_pilot")

# 8. Full sequential GSQ, 28 blocks, 2026-12-24
labels8 = ["Same-session\nbase", "GSQ pilot\n4 blocks\nlimited scale", "Full sequential GSQ\n28 blocks, best snapshot\nafter block 18", "Full GSQ\nfp_act"]
vals8 = [0.35346, 0.33130, 0.32450, 0.32062]
fig, ax = plt.subplots(figsize=(8.2, 4.6))
ax.plot(range(4), vals8, color=ACCENT, lw=2.4, marker="o", ms=8, zorder=3)
ax.axhline(0.30, color=BAD, lw=1.6, ls="--")
ax.text(0.02, 0.303, "Release gate: KLD below 0.30 (not reached, gap 0.02450)", color=BAD, fontsize=9.5)
for i, v in enumerate(vals8):
    ax.annotate(f"{v:.5f}", (i, v), textcoords="offset points", xytext=(0, 12),
                ha="center", fontsize=10, fontweight="bold", color=INK)
ax.set_xticks(range(4)); ax.set_xticklabels(labels8, fontsize=9)
ax.set_ylabel("KLD vs FP16 teacher (lower is better)")
ax.set_title("Full sequential GSQ on Qwen3-1.7B, 2026-12-24, 3.9619 total bpw, 531 minutes")
ax.set_ylim(0.29, 0.375)
save(fig, "fig8_gsq_full")
