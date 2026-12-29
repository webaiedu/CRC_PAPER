"""Test finished runs at other hospitals (STARC-9: Stanford, TCGA) and probe the internal test set.
  ~/crc-env/bin/python eval_external.py            # uses q1_results (set OUT_DIR for another arm)
Needs the trained best checkpoints; run it only while no training is running. Resumable: existing files are skipped.
CRC_LIMIT=5 uses 5 images per class (pipeline check only)."""
import os, sys, glob, zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
try:
    pid = (BASE / "run.pid").read_text().strip()
    if "run_all.py" in Path(f"/proc/{pid}/cmdline").read_text():
        sys.exit("Training is running; run ./run.sh stop first (one GPU job at a time).")
except FileNotFoundError:
    pass
os.environ["CRC_SKIP_PREFLIGHT"] = "1"
os.environ.setdefault("OUT_DIR", str(BASE / "q1_results"))
for arm in ("gray", "stain"):                    # an arm folder is evaluated with its own settings
    if os.environ["OUT_DIR"].rstrip("/").endswith("_" + arm):
        os.environ["CRC_AUG"] = arm
# reuse the models, transforms and helpers of run_all.py without its training loop or its environment.json
src = (BASE / "run_all.py").read_text()
cut = lambda marker: src.index(marker)
code = src[:cut("# %% 9. ")] + src[cut("# %% 10. "):cut("# %% 11. ")]
g = {"__file__": str(BASE / "run_all.py"), "__name__": "run_all"}
exec(compile(code, "run_all.py", "exec"), g)
np, pd, torch, transforms = g["np"], g["pd"], g["torch"], g["transforms"]
OUT = g["OUT"]
RES = BASE / (OUT.name + "_external")
(RES / "predictions").mkdir(parents=True, exist_ok=True)

# STARC-9 folder -> our class. FCT~STR and NCS~DEB are approximate; BLD has no match; BACK does not exist there.
MAP = {"ADI": "ADI", "LYM": "LYM", "MUC": "MUC", "MUS": "MUS", "TUM": "TUM", "NOR": "NORM", "FCT": "STR", "NCS": "DEB"}
EXACT = [g["CLASSES"].index(c) for c in ("ADI", "LYM", "MUC", "MUS", "TUM", "NORM")]
SETS = {"stanford_small": "STANFORD-CRC-HE-VAL-SMALL-NORMALIZED", "stanford_large": "STANFORD-CRC-HE-VAL-LARGE-NORMALIZED",
        "tcga": "CURATED-TCGA-CRC-HE-VAL-20K-NORMALIZED"}
LIMIT = int(os.environ.get("CRC_LIMIT", "0"))


def frame(name, stem):
    z, d = BASE / "data_extra" / "starc9" / f"{stem}.zip", BASE / "data_extra" / "starc9" / "x" / name
    if not (d / ".complete").exists():
        if not z.exists():
            return None
        try:
            with zipfile.ZipFile(z) as f:
                print("extracting", z.name, flush=True); f.extractall(d)
        except zipfile.BadZipFile:
            print("incomplete download, skipped:", z.name); return None
        (d / ".complete").touch()
    rec = []
    for folder, cls in MAP.items():
        files = sorted(glob.glob(str(d / "**" / folder / "*.png"), recursive=True))
        rec += [{"image_path": p, "label_id": g["CLASSES"].index(cls)} for p in (files[:LIMIT] if LIMIT else files)]
    return pd.DataFrame(rec)


# "resize": whole 256 px tile to 224. "mpp": 256 px at 0.25 um -> 128 px at 0.5 um (training scale), mirrored to 224.
mpp_tf = transforms.Compose([transforms.Resize((128, 128)), transforms.Pad(48, padding_mode="reflect"),
                             transforms.ToTensor(), transforms.Normalize(g["MEAN"], g["STD"])])
if g["AUG"] == "gray":
    mpp_tf.transforms.insert(2, transforms.Grayscale(num_output_channels=3))
VIEWS = [("resize", "none", g["eval_tf"], None), ("resize", "grayscale", g["gray_tf"], None),
         ("resize", "tile_shuffle", g["eval_tf"], "tile_shuffle"), ("mpp", "none", mpp_tf, None)]

jobs = [(n, f, VIEWS) for n, f in ((n, frame(n, s)) for n, s in SETS.items()) if f is not None]
internal = g["test_df"]
if LIMIT:
    internal = internal.groupby("label_id").head(LIMIT)
jobs.append(("internal", internal, VIEWS[:3]))

runs = []
for f in sorted(OUT.glob("*_seed*_done.json")):
    m, s = f.name[:-len("_done.json")].rsplit("_seed", 1)
    if m in g["ALL_MODELS"] and (OUT / "checkpoints" / f"{m}_seed{s}_best.pth").exists():
        runs.append((m, int(s)))
print(len(runs), "finished runs |", [j[0] for j in jobs])

rows = []
for name, seed in runs:
    model = None
    for set_name, df, views in jobs:
        for view, probe, tf, pr in views:
            f = RES / "predictions" / f"{name}_seed{seed}_{set_name}_{view}_{probe}{'_limit' if LIMIT else ''}_preds.npz"
            if not f.exists():
                if model is None:
                    model = g["build"](name, g["HPARAMS"][name]["dropout"], pretrained=False).to(g["DEVICE"])
                    model.load_state_dict(torch.load(OUT / "checkpoints" / f"{name}_seed{seed}_best.pth", map_location=g["DEVICE"]))
                probs, y = g["predict"](model, g["loader"](df, tf, probe=pr))
                g["save_npz"](f, probs=probs.astype(np.float32), y_true=y, y_pred=probs.argmax(1))
            d = np.load(f); y, p = d["y_true"], d["y_pred"]
            present = sorted(set(y.tolist()))
            f1 = lambda keep: g["precision_recall_fscore_support"](y[np.isin(y, keep)], p[np.isin(y, keep)], labels=keep,
                                                                   average="macro", zero_division=0)[2]
            rows.append({"model": name, "seed": seed, "set": set_name, "view": view, "probe": probe, "n": len(y),
                         "acc": (y == p).mean(), "f1_shared": f1(present), "f1_exact6": f1([c for c in present if c in EXACT])})
    print(name, seed, "done", flush=True)
    pd.DataFrame(rows).to_csv(RES / ("external_metrics_limit.csv" if LIMIT else "external_metrics.csv"), index=False)
