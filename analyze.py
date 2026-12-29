"""Analyse the output of run_all.py (10 models x 3 seeds) into paper-ready tables.
Usage:  python -I analyze.py <revision_results_dir> <orig_pred_dir | none> <out_dir>
  <orig_pred_dir>: folder with the original seed-42 files {model}_test_preds.npz (optional, 'none' to skip).
Writes (all in <out_dir>): summary_per_seed.csv, summary_mean_sd.csv, mcnemar_holm.csv, rank_stability.csv,
calibration.csv, probe_recall.csv, external_confusion_sum.csv, xai_faithfulness.csv, efficiency.csv, runs.csv."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import chi2, spearmanr
from scipy.optimize import minimize_scalar

res, orig, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
orig = None if orig.lower() == "none" else Path(orig)
NAMES = {"vit_b_16": "ViT-B/16", "resnet50": "ResNet50", "densenet121": "DenseNet121", "mobilenet_v3_large": "MobileNetV3-L",
         "vgg16": "VGG16", "efficientnet_b0": "EfficientNet-B0", "efficientnet_b3": "EfficientNet-B3",
         "convnext_tiny": "ConvNeXt-T", "swin_t": "Swin-T", "convnext_mamba_v2": "ConvNeXt-Mamba", "convnext_gated": "ConvNeXt-Gated (no scan)"}
CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
EVALS = [("internal_val", "none"), ("internal", "none"), ("external_7k", "none"), ("external_7k", "grayscale"),
         ("external_7k", "tile_shuffle"), ("external_7k", "colorjitter"), ("external_7k", "blur")]
B, rng = 2000, np.random.default_rng(42)

# ---- which (model, seed) runs finished
runs = []
for f in sorted(res.glob("*_seed*_done.json")):
    m, s = f.name.replace("_done.json", "").rsplit("_seed", 1)
    if m in NAMES:
        d = json.load(open(f)); runs.append({"model": m, "seed": int(s), **d})
runs = pd.DataFrame(runs)
if runs.empty:
    sys.exit("no finished runs found in " + str(res))
runs.sort_values(["seed", "model"]).to_csv(out / "runs.csv", index=False)
MODELS = [m for m in NAMES if m in set(runs["model"])]
SEEDS = sorted(set(runs["seed"]))
print(f"{len(runs)} finished runs | models {len(MODELS)} | seeds {SEEDS}")


def load(m, s, ev, pr):
    f = res / "predictions" / f"{m}_seed{s}_{ev}_{pr}_preds.npz"
    return np.load(f) if f.exists() else None


# ---- fast bootstrap of accuracy and macro-F1 (vectorised confusion matrices), resamples shared across models
_idx = {}


def boot(y, p):
    n = len(y)
    if n not in _idx:
        _idx[n] = rng.integers(0, n, (B, n), dtype=np.int32)
    idx = _idx[n]
    yb, pb = y[idx].astype(np.int64), p[idx].astype(np.int64)
    acc = (yb == pb).mean(1) * 100
    conf = np.bincount((np.arange(B)[:, None] * 81 + yb * 9 + pb).ravel(), minlength=B * 81).reshape(B, 9, 9)
    tp = np.einsum("bii->bi", conf).astype(float)
    prec, rec = tp / np.maximum(conf.sum(1), 1), tp / np.maximum(conf.sum(2), 1)
    f1 = (2 * prec * rec / np.maximum(prec + rec, 1e-12)).mean(1) * 100
    return acc, f1


def point(y, p):
    conf = np.bincount(y * 9 + p, minlength=81).reshape(9, 9)
    tp = np.diag(conf).astype(float)
    prec, rec = tp / np.maximum(conf.sum(0), 1), tp / np.maximum(conf.sum(1), 1)
    return (y == p).mean() * 100, (2 * prec * rec / np.maximum(prec + rec, 1e-12)).mean() * 100


def ece(probs, y, nb=15):
    conf, pred = probs.max(1), probs.argmax(1)
    edges, e = np.linspace(0, 1, nb + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        k = (conf > lo) & (conf <= hi)
        if k.any():
            e += k.mean() * abs((pred[k] == y[k]).mean() - conf[k].mean())
    return e * 100


def nll(probs, y):
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1)).mean())


def brier(probs, y):
    return float(((probs - np.eye(9)[y]) ** 2).sum(1).mean())


def scale(probs, T):
    z = np.log(np.clip(probs, 1e-12, 1)) / T
    z = np.exp(z - z.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


# ---- per-seed summary with bootstrap CIs, calibration, per-class recall
rows, cal, rec_rows, cache = [], [], [], {}
for m in MODELS:
    for s in SEEDS:
        if not ((runs["model"] == m) & (runs["seed"] == s)).any():
            continue
        dv = load(m, s, "internal_val", "none")
        T = minimize_scalar(lambda t: nll(scale(dv["probs"], t), dv["y_true"]), bounds=(0.05, 20), method="bounded").x if dv is not None else 1.0
        for ev, pr in EVALS:
            d = load(m, s, ev, pr)
            if d is None:
                continue
            y, p, pb = d["y_true"].astype(np.int64), d["y_pred"].astype(np.int64), d["probs"]
            cache[(m, s, ev, pr)] = (y, p)
            a, f1 = point(y, p); ab, fb = boot(y, p)
            rows.append({"model": m, "seed": s, "eval": ev, "probe": pr, "n": len(y), "acc": a,
                         "acc_lo": np.percentile(ab, 2.5), "acc_hi": np.percentile(ab, 97.5), "f1": f1,
                         "f1_lo": np.percentile(fb, 2.5), "f1_hi": np.percentile(fb, 97.5)})
            if pr == "none" and ev != "internal_val":
                cal.append({"model": m, "seed": s, "eval": ev, "ece": ece(pb, y), "nll": nll(pb, y), "brier": brier(pb, y),
                            "T_fit_on_val": T, "ece_after_T": ece(scale(pb, T), y), "nll_after_T": nll(scale(pb, T), y)})
            if ev == "external_7k":
                for c in range(9):
                    rec_rows.append({"model": m, "seed": s, "probe": pr, "class": CLASSES[c], "recall": (p[y == c] == c).mean() * 100})
S = pd.DataFrame(rows)
S.to_csv(out / "summary_per_seed.csv", index=False, float_format="%.3f")
pd.DataFrame(cal).to_csv(out / "calibration.csv", index=False, float_format="%.4f")
pd.DataFrame(rec_rows).groupby(["model", "probe", "class"])["recall"].agg(["mean", "std"]).reset_index() \
  .to_csv(out / "probe_recall.csv", index=False, float_format="%.2f")

# ---- mean +- SD over seeds (+ original seed-42 internal accuracy when available)
agg = S.groupby(["model", "eval", "probe"]).agg(n_seeds=("seed", "nunique"), acc_mean=("acc", "mean"), acc_sd=("acc", "std"),
                                                 f1_mean=("f1", "mean"), f1_sd=("f1", "std"),
                                                 acc_min=("acc", "min"), acc_max=("acc", "max")).reset_index()
if orig is not None:
    o42 = {}
    for m in MODELS:
        f = orig / f"{m}_test_preds.npz"
        if f.exists():
            d = np.load(f); o42[m] = (d["y_true"] == d["y_pred"]).mean() * 100
    agg["acc_seed42_orig"] = [o42.get(m) if (ev, pr) == ("internal", "none") else np.nan for m, ev, pr in zip(agg["model"], agg["eval"], agg["probe"])]
agg["model"] = agg["model"].map(NAMES)
agg.to_csv(out / "summary_mean_sd.csv", index=False, float_format="%.3f")
show = agg[(agg["probe"] == "none") & (agg["eval"].isin(["internal", "external_7k"]))]
print("\nMean +- SD over seeds (accuracy, %):\n", show.pivot(index="model", columns="eval", values=["acc_mean", "acc_sd"]).round(2).to_string())
pr_tab = agg[agg["eval"] == "external_7k"].pivot(index="model", columns="probe", values="acc_mean").round(1)
print("\nExternal accuracy under each probe (mean over seeds; chance = 11.1):\n", pr_tab.to_string())


# ---- paired McNemar vs the best model (by mean accuracy), per seed, Holm-corrected within each seed/eval
def mcnemar(cb, co):
    b, c = int((cb & ~co).sum()), int((~cb & co).sum())
    st = (abs(b - c) - 1) ** 2 / (b + c) if b + c else 0.0
    return b, c, st, float(chi2.sf(st, 1))


mc, ranks = [], []
for ev in ("internal", "external_7k"):
    sub = S[(S["eval"] == ev) & (S["probe"] == "none")]
    if sub.empty:
        continue
    mean_acc = sub.groupby("model")["acc"].mean()
    best = mean_acc.idxmax()
    for s in SEEDS:
        if (best, s, ev, "none") not in cache:
            continue
        yb, pb_ = cache[(best, s, ev, "none")]
        cb, part = pb_ == yb, []
        for m in MODELS:
            if m == best or (m, s, ev, "none") not in cache:
                continue
            ym, pm = cache[(m, s, ev, "none")]
            b, c, st, p = mcnemar(cb, pm == ym)
            part.append({"eval": ev, "seed": s, "best": NAMES[best], "other": NAMES[m], "b": b, "c": c, "chi2": st,
                         "p_raw": p, "dAcc": (cb.mean() - (pm == ym).mean()) * 100})
        part.sort(key=lambda r: r["p_raw"]); k = len(part)
        adj = np.maximum.accumulate([min(1.0, r["p_raw"] * (k - i)) for i, r in enumerate(part)]) if k else []
        for r, a in zip(part, adj):
            r["p_holm"], r["sig_holm"] = a, bool(a < 0.05)
        mc += part
    for s in SEEDS:                                                  # ranking of the models in each seed
        for rk, (m, a) in enumerate(sub[sub["seed"] == s].set_index("model")["acc"].sort_values(ascending=False).items(), 1):
            ranks.append({"eval": ev, "seed": s, "model": NAMES[m], "rank": rk, "acc": a})
MC = pd.DataFrame(mc)
MC.to_csv(out / "mcnemar_holm.csv", index=False, float_format="%.6g")
if not MC.empty:
    t = MC.groupby(["eval", "other"])["sig_holm"].agg(["sum", "count"]).reset_index()
    print("\nBest model vs each other: significant after Holm in k of n seeds:\n", t.to_string(index=False))
R = pd.DataFrame(ranks)
if not R.empty:
    rp = R.pivot_table(index=["eval", "model"], columns="seed", values="rank").reset_index()
    rho = {}
    for ev, g in R.groupby("eval"):
        pv = g.pivot(index="model", columns="seed", values="acc").dropna()   # models that finished every seed
        if pv.shape[1] > 1 and len(pv) > 2:
            cs = [spearmanr(pv[a], pv[b]).statistic for i, a in enumerate(pv.columns) for b in pv.columns[i + 1:]]
            rho[ev] = float(np.mean(cs))
    rp["mean_spearman_between_seeds"] = rp["eval"].map(rho)
    rp.to_csv(out / "rank_stability.csv", index=False)
    print("\nMean Spearman rank correlation between seeds:", {k: round(v, 3) for k, v in rho.items()})

# ---- external confusion summed over seeds (rows = true class, columns = predicted)
conf_rows = []
for m in MODELS:
    tot = np.zeros((9, 9), int)
    for s in SEEDS:
        f = res / f"{m}_seed{s}_external_confusion.csv"
        if f.exists():
            tot += pd.read_csv(f, index_col=0).values
    if tot.sum():
        for i in range(9):
            conf_rows.append({"model": NAMES[m], "true": CLASSES[i], **{c: int(tot[i, j]) for j, c in enumerate(CLASSES)}})
pd.DataFrame(conf_rows).to_csv(out / "external_confusion_sum.csv", index=False)

# ---- XAI faithfulness: Grad-CAM vs random pixel order (deletion: lower is better; insertion: higher is better)
xr = []
for m in MODELS:
    for s in SEEDS:
        f = res / f"{m}_seed{s}_cam.json"
        if f.exists():
            d = json.load(open(f))
            xr.append({"model": m, "seed": s, "del_cam": d["deletion_auc_cam"], "del_rand": d["deletion_auc_random"],
                       "ins_cam": d["insertion_auc_cam"], "ins_rand": d["insertion_auc_random"], "n_images": d["n_images"]})
X = pd.DataFrame(xr)
if not X.empty:
    X["del_gain"] = X["del_rand"] - X["del_cam"]            # > 0: CAM removal hurts the prediction faster than random
    X["ins_gain"] = X["ins_cam"] - X["ins_rand"]            # > 0: CAM insertion restores it faster than random
    g = X.groupby("model").agg(n_seeds=("seed", "nunique"), **{f"{c}_{k}": (c, k) for c in
                               ("del_cam", "del_rand", "ins_cam", "ins_rand", "del_gain", "ins_gain") for k in ("mean", "std")},
                               faithful_seeds=("del_gain", lambda v: int((v > 0).sum()))).reset_index()
    g["model"] = g["model"].map(NAMES)
    g.to_csv(out / "xai_faithfulness.csv", index=False, float_format="%.4f")
    print("\nGrad-CAM faithfulness (mean over seeds):\n", g[["model", "del_cam_mean", "del_rand_mean", "ins_cam_mean", "ins_rand_mean", "faithful_seeds"]].round(3).to_string(index=False))

# ---- efficiency joined with accuracy
er = []
for m in MODELS:
    f = res / f"{m}_efficiency.json"
    if f.exists():
        e = json.load(open(f)); a = S[(S["model"] == m) & (S["eval"] == "external_7k") & (S["probe"] == "none")]["acc"]
        i = S[(S["model"] == m) & (S["eval"] == "internal") & (S["probe"] == "none")]["acc"]
        er.append({"model": NAMES[m], **e, "internal_acc_mean": i.mean(), "external_acc_mean": a.mean()})
if er:
    pd.DataFrame(er).to_csv(out / "efficiency.csv", index=False, float_format="%.3f")
    print("\nEfficiency:\n", pd.DataFrame(er).round(2).to_string(index=False))
print("\nTables written to", out)
