"""Primary analysis (fixed before any result): over (model, class) cells, does the recall lost under a probe on the
INTERNAL test set go with the recall lost when moving to another hospital? Ranks are taken within each class, so easy and
hard classes do not drive the result.   python -I analyze_external.py q1_results_external"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr

res = Path(sys.argv[1])
rows = []
LIMIT = "--check" in sys.argv                                   # --check: run on the CRC_LIMIT dry-run files
for f in (res / "predictions").glob("*_preds.npz"):
    if ("_limit" in f.name) != LIMIT:
        continue
    model, rest = f.name.replace("_limit", "")[:-len("_preds.npz")].split("_seed")
    seed, rest = rest.split("_", 1)
    for s in ("internal", "stanford_small", "stanford_large", "tcga"):
        if rest.startswith(s + "_"):
            view, probe = rest[len(s) + 1:].split("_", 1)
            d = np.load(f)
            for c in np.unique(d["y_true"]):
                rows.append((model, int(seed), s, view, probe, int(c), (d["y_pred"][d["y_true"] == c] == c).mean()))
if not rows:
    sys.exit("no results yet in " + str(res))
R = pd.DataFrame(rows, columns=["model", "seed", "set", "view", "probe", "cls", "recall"])
R = R.groupby(["model", "set", "view", "probe", "cls"])["recall"].mean()          # mean over seeds
base = R.loc[:, "internal", "resize", "none"]
# The external drop starts from the internal VALIDATION set: two drops sharing one baseline correlate by noise alone.
val = []
for f in (res.parent / res.name.removesuffix("_external") / "predictions").glob("*_internal_val_none_preds.npz"):
    model = f.name.split("_seed")[0]
    d = np.load(f)
    val += [(model, int(c), (d["y_pred"][d["y_true"] == c] == c).mean()) for c in np.unique(d["y_true"])]
val = pd.DataFrame(val, columns=["model", "cls", "recall"]).groupby(["model", "cls"])["recall"].mean()
EXACT = [0, 3, 4, 5, 6, 8]                 # ADI LYM MUC MUS NORM TUM; FCT~STR and NCS~DEB are only secondary
PRIMARY = ("stanford_large", "resize", "grayscale", "exact6")
out = []
for ext in ("stanford_large", "stanford_small", "tcga"):
    for view in ("resize", "mpp"):
        for probe, classes in [(p_, c_) for p_ in ("grayscale", "tile_shuffle") for c_ in ("exact6", "all")]:
            try:
                t = pd.concat({"probe_drop": base - R.loc[:, "internal", "resize", probe],
                               "ext_drop": val - R.loc[:, ext, view, "none"]}, axis=1).dropna()
                if classes == "exact6":
                    t = t[t.index.get_level_values("cls").isin(EXACT)]
            except KeyError:
                continue
            k = t.groupby(level="cls").rank(pct=True)
            k -= k.groupby(level="cls").transform("mean")
            r = pearsonr(k["probe_drop"], k["ext_drop"]).statistic
            models = t.index.get_level_values("model").unique()
            rng, boot = np.random.default_rng(42), []
            for _ in range(2000):                      # resample whole models: cells of one model are not independent
                b = pd.concat([k.xs(m, level="model") for m in rng.choice(models, len(models))])
                boot.append(np.corrcoef(b["probe_drop"], b["ext_drop"])[0, 1])
            out.append({"role": "PRIMARY" if (ext, view, probe, classes) == PRIMARY else "secondary", "classes": classes, "external": ext, "view": view, "probe": probe, "models": len(models), "cells": len(k), "r": r,
                        "lo": np.nanpercentile(boot, 2.5), "hi": np.nanpercentile(boot, 97.5)})
O = pd.DataFrame(out)
O.to_csv(res / "probe_vs_external.csv", index=False)
print(O.round(3).to_string(index=False) if len(O) else "not enough finished results yet")
