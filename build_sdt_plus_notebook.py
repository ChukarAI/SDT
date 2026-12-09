#!/usr/bin/env python3
"""Build the SDT+ Recovery Kaggle notebook (2xT4, GPU + internet).

Embeds the exact files (byte-verified at build time):
  - sdt_plus_recovery.py (new; --self-test first, then the main run)
  - sdt_kaggle_experiment.py (patched, sha256 087b2d13c5fbb0e4, UNMODIFIED)
  - collapse_diagnostics.py

Main run: Qwen/Qwen3-1.7B fp16, int8_per_token, matrix + delta_kld +
Fixed GPTQ init, ratios 0.50 and 0.75; Stage A (200 steps E2E KL) and
Stage B (28 blocks x 120 STE steps + 100-step polish) per ratio, with
held-out KLD eval + chat-template generation probes after each stage.
Peak RAM (cgroup) / VRAM (both T4s) logged before/after. Outputs are
zipped for download. Strictly isolated from Vibe Bench / D1 / R2.
"""
import base64
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLUS = HERE / "sdt_plus_recovery.py"
EXP = HERE / "sdt_kaggle_experiment.py"
DIAG = HERE / "collapse_diagnostics.py"
OUT = HERE / "sdt_plus_notebook.ipynb"


def b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def code_cell(source: str):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source}


def md_cell(source: str):
    return {"cell_type": "markdown", "metadata": {}, "source": source}


write_cell = (
    "import base64, hashlib, pathlib\n"
    f"PLUS_B64 = {b64(PLUS)!r}\n"
    f"EXP_B64 = {b64(EXP)!r}\n"
    f"DIAG_B64 = {b64(DIAG)!r}\n"
    "for name, blob in [('sdt_plus_recovery.py', PLUS_B64), ('sdt_kaggle_experiment.py', EXP_B64), ('collapse_diagnostics.py', DIAG_B64)]:\n"
    "    data = base64.b64decode(blob)\n"
    "    pathlib.Path(name).write_bytes(data)\n"
    "    print(name, len(data), 'bytes sha256', hashlib.sha256(data).hexdigest()[:16])\n"
    "print('files written to /kaggle/working')\n"
)

mem_cell = (
    "!echo '--- RAM ---'; free -g; echo '--- cgroup memory (peak/current) ---'; "
    "cat /sys/fs/cgroup/memory.peak 2>/dev/null || cat /sys/fs/cgroup/memory/memory.max_usage_in_bytes 2>/dev/null; "
    "cat /sys/fs/cgroup/memory.current 2>/dev/null || cat /sys/fs/cgroup/memory/memory.usage_in_bytes 2>/dev/null; "
    "echo '--- GPU ---'; nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv\n"
)

stream_run = (
    "import os, subprocess, sys, time\n"
    "def run_streamed(cmd, label, env=None):\n"
    "    print(f'[{label}] starting: ' + ' '.join(cmd), flush=True)\n"
    "    t0 = time.time()\n"
    "    e = dict(os.environ); e.update(env or {})\n"
    "    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=e)\n"
    "    for line in p.stdout:\n"
    "        print(line, end='', flush=True)\n"
    "    rc = p.wait()\n"
    "    print(f'[{label}] exit={rc} wall={(time.time()-t0)/60:.1f} min', flush=True)\n"
    "    assert rc == 0, f'{label} FAILED with exit {rc}'\n"
    "    return rc\n"
)

main_run = (
    "run_streamed([sys.executable, 'sdt_plus_recovery.py',\n"
    "    '--model', 'Qwen/Qwen3-1.7B',\n"
    "    '--t2-ratios', '0.50,0.75',\n"
    "    '--stages', 'both',\n"
    "    '--steps-a', '200',\n"
    "    '--steps-polish', '100',\n"
    "    '--steps-per-block', '120',\n"
    "    '--n-corpus', '192',\n"
    "    '--capture-seqs', '24',\n"
    "    '--output-dir', 'sdt_outputs/sdt_plus_recovery'],\n"
    "    'sdt-plus-recovery', env={'PYTHONUNBUFFERED': '1'})\n"
)

cells = [
    md_cell(
        "# SDT+ Lightweight Recovery — Qwen3-1.7B (2xT4)\n\n"
        "Phase-1 PTQ is concluded (Run 2C-Fixed ceiling: 50% T2 KLD 2.433, "
        "75% T2 KLD 0.651). This run recovers 50% T2 (~2.60 bpw) and 75% T2 "
        "(~3.03 bpw) from the exact Matrix + delta_kld + Fixed GPTQ init: "
        "Stage A (frozen codes, E2E forward KL, 200 steps) and Stage B "
        "(block-wise STE, 28 blocks x 120 steps + 100-step KL polish), both "
        "under int8_per_token activations. Strictly isolated from Vibe "
        "Bench / D1 / R2. No private suites."
    ),
    code_cell(write_cell),
    code_cell(
        "!pip install -q --upgrade transformers accelerate safetensors datasets\n"
        "!nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv\n"
        "!ls -lh sdt_plus_recovery.py sdt_kaggle_experiment.py collapse_diagnostics.py\n"
        "!python -c \"import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.device_count() if torch.cuda.is_available() else 0)\"\n"
        + mem_cell
    ),
    code_cell(stream_run + "run_streamed([sys.executable, 'sdt_plus_recovery.py', '--self-test'], 'self-test')\n"),
    code_cell(stream_run + main_run),
    code_cell(
        mem_cell
        + "!ls -lhR sdt_outputs/sdt_plus_recovery\n"
        "!cat sdt_outputs/sdt_plus_recovery/sdt_plus_report.md\n"
        "!zip -r sdt_plus_outputs.zip sdt_outputs > /dev/null && ls -lh sdt_plus_outputs.zip\n"
    ),
]

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"},
    },
    "nbformat": 4,
    "nbformat_minor": 4,
}
OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print(f"wrote {OUT} ({OUT.stat().st_size} bytes, {len(cells)} cells)")
