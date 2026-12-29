#!/usr/bin/env python3
"""Run the analysis on any laptop (Windows, macOS, Linux). No GPU, no PyTorch, no datasets needed.
  python lite.py setup                     make a private environment in .venv-lite and install 3 free packages
  python lite.py check                     test the setup on made-up numbers (nothing is kept)
  python lite.py tables RESULTS [OUT]      paper tables from a results folder or zip (e.g. q1_results.zip)
  python lite.py external RESULTS_EXTERNAL other-hospital analysis (the matching results folder must sit beside it)"""
import os, subprocess, sys, tempfile, venv, zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
ENV = BASE / ".venv-lite"
PY = ENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def run(script, *args):
    if not PY.exists():
        sys.exit("Run this first: python lite.py setup")
    return subprocess.call([str(PY), "-I", str(BASE / script), *map(str, args)])


def tables(src, out):
    src = Path(src).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        if src.suffix == ".zip":
            with zipfile.ZipFile(src) as z:
                z.extractall(tmp)
            src = next((p.parent for p in Path(tmp).rglob("*_done.json")), Path(tmp))
        return run("analyze.py", src, "none", Path(out).resolve())


def check():
    """Made-up predictions for two models, only to prove that the software runs."""
    maker = r'''
import json, sys, numpy as np
from pathlib import Path
d = Path(sys.argv[1]); (d / "predictions").mkdir(); g = np.random.default_rng(0)
evals = ["internal_val_none", "internal_none"] + ["external_7k_" + p for p in ("none", "grayscale", "tile_shuffle", "colorjitter", "blur")]
for m in ("resnet50", "swin_t"):
    for s in (7, 11):
        (d / f"{m}_seed{s}_done.json").write_text(json.dumps({"minutes": 0}))
        for e in evals:
            y = np.repeat(np.arange(9), 10); p = g.random((90, 9)); p[np.arange(90), y] += 1; p /= p.sum(1, keepdims=True)
            np.savez(d / "predictions" / f"{m}_seed{s}_{e}_preds.npz", probs=p, y_true=y, y_pred=p.argmax(1))
'''
    if not PY.exists():
        sys.exit("Run this first: python lite.py setup")
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "made_up"; data.mkdir()
        subprocess.check_call([str(PY), "-I", "-c", maker, str(data)])
        code = subprocess.call([str(PY), "-I", str(BASE / "analyze.py"), str(data), "none", str(Path(tmp) / "tables")],
                               stdout=subprocess.DEVNULL)
    print("SETUP OK (tested on made-up numbers, not on results)" if code == 0 else "CHECK FAILED")
    return code


cmd, args = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
if cmd == "setup":
    if sys.version_info < (3, 10):
        sys.exit("Python 3.10 or newer is needed (free: https://www.python.org/downloads/).")
    venv.create(ENV, with_pip=True)
    subprocess.check_call([str(PY), "-m", "pip", "install", "-q", "-r", str(BASE / "requirements-lite.txt")])
    sys.exit(check())
elif cmd == "check":
    sys.exit(check())
elif cmd == "tables" and args:
    sys.exit(tables(args[0], args[1] if len(args) > 1 else BASE / "tables"))
elif cmd == "external" and args:
    sys.exit(run("analyze_external.py", Path(args[0]).resolve()))
else:
    print(__doc__)
