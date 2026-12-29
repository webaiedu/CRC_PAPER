# %% [markdown]
# # Q1 / A* revision experiments (NVIDIA DGX Spark): 10 models x 3 seeds, external test, probes, XAI, efficiency
# For each of 10 architectures and each seed (7, 11, 23) this script trains with the paper's recipe and split, then evaluates:
# internal validation/test, the external CRC-VAL-HE-7K set, four shortcut/robustness probes (grayscale, tile shuffle,
# colour jitter, blur), Grad-CAM deletion + insertion faithfulness, and (once per model) parameters, GFLOPs, latency.
#
# **Safety guards (always on):** limit 70 C: slows down above 64 C, pauses at 68 C, resumes at 63 C, stops if it still reaches 75 C.
# Limit 100 GB used memory (CPU+GPU share one pool): clears caches and waits at 92 GB, stops at 100 GB.
#
# **Stop any time:** `./run.sh stop` (or SIGTERM / Ctrl+C) stops within seconds; CRC_STOP_AT=16:20 stops by itself at that time.
# At most the current epoch is repeated afterwards.
#
# **Resume:** everything is saved after every epoch/evaluation. If the run stops for any reason, start it again:
# finished (model, seed) runs are skipped and an unfinished one continues from its last epoch.
# When it prints *Finished*, send `q1_results.zip` (in this folder) to Claude.

# %% 1. Check the environment (installs small missing packages; stops with a clear message if PyTorch/GPU is not ready)
import os, sys, subprocess, importlib, importlib.util, shutil
from pathlib import Path

for mod, pkg in [("pandas", "pandas"), ("sklearn", "scikit-learn"), ("PIL", "pillow")]:
    if importlib.util.find_spec(mod) is None:
        print("installing", pkg, flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)

TORCH_HELP = ("Install the CUDA 13 build of PyTorch into THIS environment, then start again:\n"
              f"    {sys.executable} -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130")
if importlib.util.find_spec("torch") is None or importlib.util.find_spec("torchvision") is None:
    raise RuntimeError("PyTorch is not installed here.\n" + TORCH_HELP)
import torch
if not os.environ.get("SMOKE"):
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot see the GPU (torch " + torch.__version__ + ").\n" + TORCH_HELP)
    print("Python", sys.version.split()[0], "| torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0))

# %% 2. Settings (CRC_QUICK=1 runs a short check on a small subset into a separate folder)
QUICK_TEST = os.environ.get("CRC_QUICK") == "1"
BASE = Path(os.environ.get("CRC_HOME") or (Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()))
DATA = BASE / "data"
os.environ.setdefault("INPUT_ROOT", str(DATA))
os.environ.setdefault("OUT_DIR", str(BASE / ("quick_results" if QUICK_TEST else "q1_results")))
print("data folder   :", os.environ["INPUT_ROOT"])
print("results folder:", os.environ["OUT_DIR"])

# %% 3. Download both datasets from Zenodo once (resumable, checksum-verified; skipped if already present)
import hashlib, urllib.request, zipfile as _zf

FILES = [("CRC-VAL-HE-7K", "2fd1651b4f94ebd818ebf90ad2b6ce06"),
         ("NCT-CRC-HE-100K", "6fd702d11df6292bc054397ae038a464")]


def md5sum(path, chunk=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def download(url, dest):
    have = dest.stat().st_size if dest.exists() else 0
    req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
    with urllib.request.urlopen(req, timeout=60) as r:
        if have and r.status != 206:                 # server ignored the resume request: start over
            have = 0
        size = r.headers.get("Content-Range", "").rpartition("/")[2]   # full size; Content-Length is not always sent
        length = int(r.headers.get("Content-Length", 0))
        total = int(size) if size.isdigit() else (have + length if length else 0)
        if have and not total:                       # unknown size: a cut would look complete and the file be deleted
            raise IOError("server did not say the file size")
        with open(dest, "ab" if have else "wb") as f:
            done, last = have, -1
            while True:
                b = r.read(1 << 22)
                if not b:
                    break
                f.write(b); done += len(b)
                pct = int(100 * done / total) if total else 0
                if pct // 5 != last:
                    last = pct // 5
                    print(f"  {dest.name}: {done / 1e9:5.2f} / {total / 1e9:5.2f} GB ({pct}%)", flush=True)
    if total and done < total:                       # connection closed early without an error
        raise IOError(f"connection closed at {done / 1e9:.2f} of {total / 1e9:.2f} GB")


if not os.environ.get("SMOKE"):
    DATA.mkdir(parents=True, exist_ok=True)
    for name, md5 in FILES:
        if (DATA / name).is_dir():
            print(name, "already present"); continue
        free_gb = shutil.disk_usage(DATA).free / 1e9
        if free_gb < 30:
            raise RuntimeError(f"Only {free_gb:.0f} GB free in {DATA}; about 30 GB is needed.")
        zpath = DATA / f"{name}.zip"
        for attempt in range(5):                     # retries continue from where the download stopped
            try:
                download(f"https://zenodo.org/records/1214456/files/{name}.zip?download=1", zpath); break
            except Exception as e:
                print("  download interrupted:", e, "- retrying", flush=True)
        else:
            raise RuntimeError("Download failed 5 times; check the internet connection and run again.")
        print("  verifying checksum ...", flush=True)
        if md5sum(zpath) != md5:
            zpath.unlink()
            raise RuntimeError(f"{zpath.name} is corrupted and was deleted; run again.")
        print("  extracting ...", flush=True)
        tmp = DATA / f"_extract_{name}"
        shutil.rmtree(tmp, ignore_errors=True)
        with _zf.ZipFile(zpath) as z:
            z.extractall(tmp)
        inner = tmp / name if (tmp / name).is_dir() else tmp
        inner.rename(DATA / name)                    # the folder appears only once extraction is complete
        shutil.rmtree(tmp, ignore_errors=True); zpath.unlink()
        print(name, "ready", flush=True)

# %% 4. Imports and configuration
import gc, glob, json, time, random, signal, zipfile, datetime
import numpy as np, pandas as pd
import torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models as tvm
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             matthews_corrcoef, roc_auc_score, confusion_matrix)

SMOKE = os.environ.get("SMOKE") == "1"           # tiny CPU self-test used during development
SPLIT_SEED = 42                                  # identical to the original paper's split
ALL_MODELS = ["vit_b_16", "resnet50", "densenet121", "mobilenet_v3_large", "vgg16",
              "efficientnet_b0", "efficientnet_b3", "convnext_tiny", "swin_t", "convnext_mamba_v2", "convnext_gated"]
HYBRIDS = ("convnext_mamba_v2", "convnext_gated")   # ConvNeXt-T + new blocks, with / without the state-space scan
MODELS = [m for m in os.environ.get("CRC_MODELS", ",".join(ALL_MODELS)).split(",") if m]
SEEDS = [int(s) for s in os.environ.get("CRC_SEEDS", "7" if QUICK_TEST else "7,11,23").split(",")]
HPARAMS = {  # best values from the original hyper-parameter search (reports/*_best_hparams.json)
    "vit_b_16":           {"head_lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.4},
    "resnet50":           {"head_lr": 3e-3, "weight_decay": 1e-5, "dropout": 0.4},
    "densenet121":        {"head_lr": 3e-4, "weight_decay": 1e-4, "dropout": 0.3},
    "mobilenet_v3_large": {"head_lr": 3e-4, "weight_decay": 1e-4, "dropout": 0.3},
    "vgg16":              {"head_lr": 3e-3, "weight_decay": 1e-5, "dropout": 0.4},
    "efficientnet_b0":    {"head_lr": 1e-3, "weight_decay": 5e-4, "dropout": 0.5},
    "efficientnet_b3":    {"head_lr": 3e-4, "weight_decay": 1e-4, "dropout": 0.3},
    "convnext_tiny":      {"head_lr": 3e-4, "weight_decay": 1e-4, "dropout": 0.3},
    "swin_t":             {"head_lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.4},
    "convnext_mamba_v2":  {"head_lr": 3e-4, "weight_decay": 1e-4, "dropout": 0.3},
    "convnext_gated":     {"head_lr": 3e-4, "weight_decay": 1e-4, "dropout": 0.3},
}
CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
NC = len(CLASSES)
WARMUP_EPOCHS, FINETUNE_EPOCHS = (1, 1) if (SMOKE or QUICK_TEST) else (3, 12)
HEAD_LR, BACKBONE_LR, LABEL_SMOOTH, PATIENCE, MIN_DELTA = 1e-4, 1e-5, 0.05, 4, 1e-4
BATCH, WORKERS = (8, 2) if SMOKE else (64, min(12, max(2, (os.cpu_count() or 4) - 4)))  # DGX Spark: 20 cores
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = DEVICE.type == "cuda"
INPUT_ROOT = Path(os.environ["INPUT_ROOT"])
OUT = Path(os.environ["OUT_DIR"])
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "checkpoints").mkdir(exist_ok=True)
(OUT / "predictions").mkdir(exist_ok=True)
unknown = [m for m in MODELS if m not in HPARAMS]
assert not unknown, f"unknown model(s) {unknown}; choose from {ALL_MODELS}"
print("device:", DEVICE, "| workers:", WORKERS, "| quick test:", QUICK_TEST, "| models:", len(MODELS), "| seeds:", SEEDS)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark = True


def atomic(path, write):
    """write(tmp) then fsync then rename: a stop or power cut never leaves a half-written file under the final name."""
    tmp = Path(str(path) + ".tmp")
    write(tmp)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_json(obj, path):
    atomic(path, lambda t: t.write_text(json.dumps(obj, indent=1)))


def save_npz(path, **arrays):
    def w(t):
        with open(t, "wb") as f:
            np.savez_compressed(f, **arrays)
    atomic(path, w)


# %% 5. Safety guards: temperature, memory, and clean stop
class StopRequested(RuntimeError):
    """The user (or the clock) asked for a stop."""


class GuardStop(RuntimeError):
    """Raised when the machine must not continue (too hot / too much memory). Progress is already saved per epoch."""


class Guard:
    """Polled from every training/evaluation loop (no background thread, so it is safe with forked data workers).
    Temperature limit T: slow down above T-6, pause at T-2, resume at T-7, stop at T+5.
    Memory limit M (used = MemTotal - MemAvailable): clear caches and wait at M-8, stop at M or after 2 minutes."""

    def __init__(self):
        self.temp_max = float(os.environ.get("CRC_TEMP_MAX", 70))
        self.temp_soft, self.temp_pause = self.temp_max - 6, self.temp_max - 2
        self.temp_resume, self.temp_abort = self.temp_max - 7, self.temp_max + 5
        self.mem_max = float(os.environ.get("CRC_MEM_MAX_GB", 100))
        self.mem_pause = self.mem_max - 8
        self.stop_flag, self.stop_ts, self.stop_at = None, None, os.environ.get("CRC_STOP_AT", "").strip()
        if self.stop_at:
            h, mi = map(int, self.stop_at.split(":"))
            self.stop_ts = datetime.datetime.now().replace(hour=h, minute=mi, second=0, microsecond=0).timestamp()
        main_pid = os.getpid()

        def on_signal(num, frame):
            if os.getpid() == main_pid:
                self.stop_flag = f"stop signal {signal.Signals(num).name}"
        for sg in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sg, on_signal)
        self.fake_t, self.fake_m = os.environ.get("CRC_FAKE_TEMP_FILE"), os.environ.get("CRC_FAKE_MEM_FILE")
        self.interval = float(os.environ.get("CRC_GUARD_INTERVAL", 1.0))
        self.last_poll = self.last_tele = 0.0
        self.last_ok = time.time()
        self.t, self.readings, self.mem = None, {}, 0.0
        self.delay, self.pause_s, self.peak_t, self.peak_mem = 0.0, 0.0, 0.0, 0.0
        self.events = OUT / "guard_events.jsonl"
        self.tele = OUT / "telemetry.csv"

    def check_stop(self):
        if self.stop_flag:
            raise StopRequested(self.stop_flag)
        if self.stop_ts and time.time() >= self.stop_ts:
            raise StopRequested(f"stop time {self.stop_at} reached")

    def nap(self, sec):                       # sleep that still reacts to a stop request within a second
        end = time.time() + sec
        while time.time() < end:
            self.check_stop(); time.sleep(min(0.5, max(0.0, end - time.time())))

    def read_temps(self):
        if self.fake_t:
            try:
                return {"fake": float(open(self.fake_t).read().strip())}
            except Exception:
                return {}
        out = {}
        if shutil.which("nvidia-smi"):
            try:
                o = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=10).stdout
                v = []
                for tok in o.replace(",", " ").split():
                    try:
                        v.append(float(tok))
                    except ValueError:
                        pass
                if v:
                    out["gpu"] = max(v)
            except Exception:
                pass
        cpu = []
        for z in glob.glob("/sys/class/thermal/thermal_zone*"):
            try:
                name = open(z + "/type").read().strip().lower()
                if any(k in name for k in ("nvme", "wifi", "iwl", "battery")):
                    continue
                v = float(open(z + "/temp").read().strip()) / 1000.0
                if 0 < v < 150:
                    cpu.append(v)
            except Exception:
                pass
        if cpu:
            out["cpu"] = max(cpu)
        return out

    def read_mem(self):
        if self.fake_m:
            try:
                return float(open(self.fake_m).read().strip())
            except Exception:
                return 0.0
        d = {}
        for line in open("/proc/meminfo"):
            k, v = line.split(":")
            d[k] = int(v.split()[0]) * 1024
        return (d["MemTotal"] - d["MemAvailable"]) / 1e9

    def _event(self, kind, **kw):
        with open(self.events, "a") as f:
            f.write(json.dumps({"time": datetime.datetime.now().isoformat(timespec="seconds"), "event": kind, **kw}) + "\n")

    def _tele(self, now):
        self.last_tele = now
        new = not self.tele.exists()
        with open(self.tele, "a") as f:
            if new:
                f.write("time,gpu_c,cpu_c,mem_gb\n")
            f.write(f"{datetime.datetime.now().isoformat(timespec='seconds')},{self.readings.get('gpu', self.readings.get('fake', ''))},"
                    f"{self.readings.get('cpu', '')},{self.mem:.1f}\n")

    def preflight(self):
        r, m = self.read_temps(), self.read_mem()
        print(f"[guard] temperature now {r or 'NOT READABLE'} | memory used {m:.1f} GB")
        print(f"[guard] limits: slow down >{self.temp_soft:.0f} C, pause {self.temp_pause:.0f} C (resume {self.temp_resume:.0f} C), "
              f"stop {self.temp_abort:.0f} C | memory: wait {self.mem_pause:.0f} GB, stop {self.mem_max:.0f} GB | "
              f"automatic stop time: {self.stop_at or 'none'}")
        if not r and not (SMOKE or os.environ.get("ALLOW_NO_TEMP")):
            raise RuntimeError("No temperature sensor could be read, so the temperature guard cannot protect the machine.\n"
                               "Check that `nvidia-smi` works, or start again with ALLOW_NO_TEMP=1 if you accept running without it.")

    def tick(self):
        self.check_stop()
        now = time.time()
        if now - self.last_poll >= self.interval:
            self._poll(now)
        if self.delay > 0:
            time.sleep(self.delay)

    def _poll(self, now):
        self.last_poll = now
        r = self.read_temps()
        if r:
            self.readings, self.t, self.last_ok = r, max(r.values()), now
            self.peak_t = max(self.peak_t, self.t)
        elif now - self.last_ok > 300:
            raise GuardStop("temperature sensor unreadable for 5 minutes")
        self.mem = self.read_mem()
        self.peak_mem = max(self.peak_mem, self.mem)
        if now - self.last_tele >= 30:
            self._tele(now)
        if self.mem >= self.mem_max:
            raise GuardStop(f"memory used {self.mem:.0f} GB reached the {self.mem_max:.0f} GB limit")
        if self.mem >= self.mem_pause:
            self._relieve_memory()
        if self.t is not None:
            if self.t >= self.temp_abort:
                raise GuardStop(f"temperature {self.t:.0f} C reached the stop limit of {self.temp_abort:.0f} C")
            if self.t >= self.temp_pause:
                self._cool_down()
            self.delay = min(1.0, 0.1 * (self.t - self.temp_soft)) if self.t > self.temp_soft else 0.0

    def _cool_down(self):
        t0 = time.time()
        print(f"[guard] {self.readings} >= {self.temp_pause:.0f} C: pausing until {self.temp_resume:.0f} C", flush=True)
        self._event("pause_temperature", readings=self.readings)
        while True:
            self.nap(3)
            r = self.read_temps()
            if r:
                self.readings, self.t, self.last_ok = r, max(r.values()), time.time()
                self.peak_t = max(self.peak_t, self.t)
            elif time.time() - self.last_ok > 300:
                raise GuardStop("temperature sensor unreadable for 5 minutes while paused")
            if self.t >= self.temp_abort:
                raise GuardStop(f"temperature {self.t:.0f} C reached the stop limit while paused")
            if self.t <= self.temp_resume:
                break
            if time.time() - t0 > 3600:
                raise GuardStop(f"could not cool below {self.temp_resume:.0f} C within 1 hour; check ventilation")
        self.pause_s += time.time() - t0
        self.last_poll = time.time()
        print(f"[guard] resumed at {self.t:.0f} C after {time.time() - t0:.0f} s", flush=True)
        self._event("resume_temperature", seconds=round(time.time() - t0))

    def _relieve_memory(self):
        print(f"[guard] memory used {self.mem:.0f} GB >= {self.mem_pause:.0f} GB: clearing caches and waiting", flush=True)
        self._event("pause_memory", mem_gb=round(self.mem, 1))
        t0 = time.time()
        while True:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self.mem = self.read_mem()
            if self.mem >= self.mem_max:
                raise GuardStop(f"memory used {self.mem:.0f} GB reached the {self.mem_max:.0f} GB limit")
            if self.mem < self.mem_pause - 2:
                break
            if time.time() - t0 > 120:
                raise GuardStop(f"memory stayed at {self.mem:.0f} GB (limit {self.mem_max:.0f} GB) for 2 minutes")
            self.nap(5)
        self.pause_s += time.time() - t0
        self._event("resume_memory", mem_gb=round(self.mem, 1))


GUARD = Guard()
GUARD.preflight()
if GUARD.stop_ts and time.time() >= GUARD.stop_ts:
    print(f"It is already past the stop time {GUARD.stop_at}; nothing started. Set CRC_STOP_AT to a later time, or empty for no limit.")
    sys.exit(0)
if DEVICE.type == "cuda":                       # allocator cap: PyTorch itself cannot take more than ~85% of the limit
    tot = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(0.95, 0.85 * GUARD.mem_max * 1e9 / tot))

# %% 6. Locate both datasets automatically
def find_class_roots(root):
    found = []
    for r, dirs, _ in os.walk(root):
        if all(c in dirs for c in CLASSES):
            n = sum(len(os.listdir(os.path.join(r, c))) for c in CLASSES)
            found.append((r, n))
    return found

roots = find_class_roots(INPUT_ROOT)
for r, n in roots:
    print(f"{n:>7} images  {r}")
train_cands = [(r, n) for r, n in roots if n >= 50_000 and "NONORM" not in r.upper()]
ext_cands = [(r, n) for r, n in roots if 5_000 <= n <= 10_000]
if SMOKE:
    train_cands = [(r, n) for r, n in roots if "train" in r]
    ext_cands = [(r, n) for r, n in roots if "ext" in r]
assert train_cands, f"NCT-CRC-HE-100K not found under {INPUT_ROOT}; run again"
assert ext_cands, f"CRC-VAL-HE-7K not found under {INPUT_ROOT}; run again"
TRAIN_ROOT, EXT_ROOT = os.environ.get("CRC_TRAIN_ROOT") or train_cands[0][0], ext_cands[0][0]   # override: NONORM arm
print("train source:", TRAIN_ROOT, "\nexternal test:", EXT_ROOT)

EXTS = (".tif", ".tiff", ".png", ".jpg", ".jpeg")

def build_df(root):
    rec = [{"image_path": os.path.join(root, c, f), "label_id": i}
           for i, c in enumerate(CLASSES) for f in sorted(os.listdir(os.path.join(root, c)))
           if f.lower().endswith(EXTS)]
    return pd.DataFrame(rec)

# identical construction to the original notebook -> identical 70/15/15 split
df = build_df(TRAIN_ROOT).sample(frac=1.0, random_state=SPLIT_SEED).reset_index(drop=True)
train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df["label_id"], random_state=SPLIT_SEED)
val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["label_id"], random_state=SPLIT_SEED)
train_df, val_df, test_df = (d.reset_index(drop=True) for d in (train_df, val_df, test_df))
ext_df = build_df(EXT_ROOT)
if QUICK_TEST:                                   # small stratified subsets, only to check the pipeline
    sub = lambda d, k: d.sample(frac=1.0, random_state=0).groupby("label_id").head(k).reset_index(drop=True)
    train_df, val_df, test_df, ext_df = sub(train_df, 200), sub(val_df, 50), sub(test_df, 50), sub(ext_df, 50)
print(f"train {len(train_df)} | val {len(val_df)} | test {len(test_df)} | external {len(ext_df)}")
print("external class counts:", ext_df["label_id"].value_counts().sort_index().tolist())

# %% 7. Data pipeline (same augmentation as the paper) + shortcut / robustness probes
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
TF = transforms.functional


def tile_shuffle(x, idx, t=16):
    """Permute a grid of t x t tiles: colour histogram preserved exactly, tissue
    architecture destroyed. Deterministic per image index."""
    c, h, w = x.shape
    g = torch.Generator().manual_seed(1000 + idx)
    tiles = x.unfold(1, t, t).unfold(2, t, t)                     # c, gh, gw, t, t
    gh, gw = tiles.shape[1], tiles.shape[2]
    tiles = tiles.reshape(c, gh * gw, t, t)[:, torch.randperm(gh * gw, generator=g)]
    return tiles.reshape(c, gh, gw, t, t).permute(0, 1, 3, 2, 4).reshape(c, h, w)


train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.80, 1.0), ratio=(0.9, 1.1)),
    transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.20, contrast=0.20, saturation=0.15, hue=0.03),
    transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
eval_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
gray_tf = transforms.Compose([transforms.Resize((224, 224)), transforms.Grayscale(num_output_channels=3),
                              transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
norm = transforms.Normalize(MEAN, STD)

AUG = os.environ.get("CRC_AUG", "")             # extra training arms: "gray" or "stain" (use a separate OUT_DIR)
assert AUG in ("", "gray", "stain"), AUG
assert not (AUG or os.environ.get("CRC_TRAIN_ROOT")) or OUT.name != "q1_results", "set OUT_DIR for an extra arm"
HED = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]], dtype=np.float32)   # H, E, DAB stain vectors


def stain_jitter(im):
    """Random strength of each stain (colour deconvolution), a standard histology augmentation."""
    od = -np.log((np.asarray(im, dtype=np.float32) + 1) / 256)
    c = od @ np.linalg.inv(HED)
    c = c * (1 + (torch.rand(3).numpy() * 0.4 - 0.2)) + (torch.rand(3).numpy() * 0.1 - 0.05)
    return Image.fromarray(np.clip(np.exp(-(c @ HED)) * 256 - 1, 0, 255).astype(np.uint8))


if AUG == "gray":
    train_tf.transforms.insert(4, transforms.Grayscale(num_output_channels=3))
    eval_tf.transforms.insert(1, transforms.Grayscale(num_output_channels=3))   # validate and test the way it trained
elif AUG == "stain":
    train_tf.transforms.insert(4, transforms.Lambda(stain_jitter))


class HistoDS(Dataset):
    """probe: None | tile_shuffle | colorjitter | blur  (all deterministic per image index)."""
    def __init__(self, frame, tf, probe=None):
        self.p, self.y, self.tf, self.probe = frame["image_path"].tolist(), frame["label_id"].tolist(), tf, probe

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        with Image.open(self.p[i]) as im:
            im = im.convert("RGB")
        if self.probe == "tile_shuffle":
            x = norm(tile_shuffle(TF.to_tensor(TF.resize(im, [224, 224])), i))
        else:
            if self.probe == "colorjitter":          # strong stain/illumination shift, +-30% and hue +-0.08
                r = random.Random(2000 + i)
                im = TF.adjust_brightness(im, r.uniform(0.7, 1.3)); im = TF.adjust_contrast(im, r.uniform(0.7, 1.3))
                im = TF.adjust_saturation(im, r.uniform(0.7, 1.3)); im = TF.adjust_hue(im, r.uniform(-0.08, 0.08))
            elif self.probe == "blur":               # out-of-focus scan, Gaussian sigma 3 px
                im = TF.gaussian_blur(im, kernel_size=[9, 9], sigma=[3.0, 3.0])
            x = self.tf(im)
        return x, self.y[i]


def loader(frame, tf, shuffle=False, probe=None, persist=False):
    # "fork" lets worker processes use classes defined in a notebook on any Python version
    ctx = "fork" if WORKERS > 0 and sys.platform.startswith("linux") else None
    return DataLoader(HistoDS(frame, tf, probe), batch_size=BATCH, shuffle=shuffle, num_workers=WORKERS,
                      pin_memory=DEVICE.type == "cuda", persistent_workers=persist and WORKERS > 0,
                      multiprocessing_context=ctx)


EVALS = [("internal_val", "none", val_df, eval_tf, None), ("internal", "none", test_df, eval_tf, None),
         ("external_7k", "none", ext_df, eval_tf, None), ("external_7k", "grayscale", ext_df, gray_tf, None),
         ("external_7k", "tile_shuffle", ext_df, eval_tf, "tile_shuffle"),
         ("external_7k", "colorjitter", ext_df, eval_tf, "colorjitter"), ("external_7k", "blur", ext_df, eval_tf, "blur")]


# %% 8. Models: the paper's ten backbones, same shared head, same freezing rules
class SelectiveScanSSM(nn.Module):
    """Minimal S6 / Mamba block: input-dependent (selective) state-space scan, pure PyTorch (no mamba-ssm needed)."""
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, scan=True):
        super().__init__()
        self.scan = scan                        # False: same gated conv block without the recurrence (control)
        self.d_model, self.d_state, self.d_inner = d_model, d_state, expand * d_model
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(self.d_inner, self.d_inner, d_conv, groups=self.d_inner, padding=d_conv - 1)
        if scan:
            self.x_proj = nn.Linear(self.d_inner, d_state * 2 + 1, bias=False)
            self.dt_proj = nn.Linear(1, self.d_inner, bias=True)
            A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
            self.A_log = nn.Parameter(torch.log(A))
            self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x):                       # x: (B, L, D)
        in_dtype = x.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):   # scan kept in fp32 for stability under AMP
            x = x.float()
            B_, L, _ = x.shape
            xs, z = self.in_proj(x).chunk(2, dim=-1)
            xs = F.silu(self.conv1d(xs.transpose(1, 2))[:, :, :L].transpose(1, 2))
            if not self.scan:
                return self.out_proj(xs * F.silu(z)).to(in_dtype)
            dt, Bm, Cm = torch.split(self.x_proj(xs), [1, self.d_state, self.d_state], dim=-1)
            dt = F.softplus(self.dt_proj(dt))                                # (B, L, d_inner)
            A = -torch.exp(self.A_log)                                       # (d_inner, d_state)
            dA = torch.exp(dt.unsqueeze(-1) * A)                             # (B, L, d_inner, d_state)
            dBx = dt.unsqueeze(-1) * Bm.unsqueeze(2) * xs.unsqueeze(-1)
            h = torch.zeros(B_, self.d_inner, self.d_state, device=x.device, dtype=x.dtype)
            ys = []
            for t in range(L):                                               # L = 49 tokens -> cheap
                h = dA[:, t] * h + dBx[:, t]
                ys.append(torch.einsum("bdn,bn->bd", h, Cm[:, t]))
            y = (torch.stack(ys, dim=1) + self.D * xs) * F.silu(z)
            y = self.out_proj(y)
        return y.to(in_dtype)


class BiMambaBlock(nn.Module):
    """Pre-norm residual block scanning the token sequence forwards AND backwards."""
    def __init__(self, dim, d_state=16, mlp_ratio=2.0, dropout=0.0, scan=True):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.fwd, self.bwd = SelectiveScanSSM(dim, d_state=d_state, scan=scan), SelectiveScanSSM(dim, d_state=d_state, scan=scan)
        self.merge = nn.Linear(2 * dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        h = self.norm1(x)
        f = self.fwd(h)
        b = self.bwd(torch.flip(h, dims=[1])).flip(dims=[1])
        x = x + self.drop(self.merge(torch.cat([f, b], dim=-1)))
        return x + self.drop(self.mlp(self.norm2(x)))


class ConvNeXtMamba(nn.Module):
    """ConvNeXt-Tiny feature extractor -> token sequence -> bidirectional SSM -> dual pooling -> head."""
    def __init__(self, num_classes, head_dim=512, dropout=0.4, pretrained=True, depth=2, d_state=16, scan=True):
        super().__init__()
        backbone = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
        self.features = backbone.features                 # -> (B, 768, 7, 7)
        self.dim = 768
        self.pos_embed = nn.Parameter(torch.zeros(1, 49, self.dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.in_norm = nn.LayerNorm(self.dim)
        self.blocks = nn.ModuleList([BiMambaBlock(self.dim, d_state=d_state, dropout=dropout * 0.25, scan=scan) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(self.dim)
        self.classifier = nn.Sequential(nn.Linear(self.dim * 2, head_dim), nn.BatchNorm1d(head_dim),
                                        nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(head_dim, num_classes))

    def forward(self, x):
        t = self.features(x).flatten(2).transpose(1, 2)   # (B, HW, C)
        if t.size(1) == self.pos_embed.size(1):
            t = t + self.pos_embed
        else:                                             # tolerate other input sizes
            pe = F.interpolate(self.pos_embed.transpose(1, 2), size=t.size(1), mode="linear", align_corners=False)
            t = t + pe.transpose(1, 2)
        t = self.in_norm(t)
        for blk in self.blocks:
            t = blk(t)
        t = self.out_norm(t)
        return self.classifier(torch.cat([t.mean(dim=1), t.max(dim=1).values], dim=1))


def head(in_dim, dropout):
    return nn.Sequential(nn.Linear(in_dim, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True),
                         nn.Dropout(dropout), nn.Linear(512, NC))


def build(name, dropout, pretrained=True):
    W = (lambda w: w.DEFAULT) if pretrained else (lambda w: None)
    if name == "vit_b_16":
        m = tvm.vit_b_16(weights=W(tvm.ViT_B_16_Weights)); m.heads = head(m.hidden_dim, dropout)
    elif name == "resnet50":
        m = tvm.resnet50(weights=W(tvm.ResNet50_Weights)); m.fc = head(m.fc.in_features, dropout)
    elif name == "densenet121":
        m = tvm.densenet121(weights=W(tvm.DenseNet121_Weights)); m.classifier = head(m.classifier.in_features, dropout)
    elif name == "mobilenet_v3_large":
        m = tvm.mobilenet_v3_large(weights=W(tvm.MobileNet_V3_Large_Weights))
        m.classifier = head(m.classifier[0].in_features, dropout)
    elif name == "vgg16":
        m = tvm.vgg16(weights=W(tvm.VGG16_Weights)); m.avgpool = nn.AdaptiveAvgPool2d((1, 1)); m.classifier = head(512, dropout)
    elif name == "efficientnet_b0":
        m = tvm.efficientnet_b0(weights=W(tvm.EfficientNet_B0_Weights)); m.classifier = head(m.classifier[-1].in_features, dropout)
    elif name == "efficientnet_b3":
        m = tvm.efficientnet_b3(weights=W(tvm.EfficientNet_B3_Weights)); m.classifier = head(m.classifier[-1].in_features, dropout)
    elif name == "convnext_tiny":
        m = tvm.convnext_tiny(weights=W(tvm.ConvNeXt_Tiny_Weights))
        m.classifier = nn.Sequential(m.classifier[0], nn.Flatten(1), head(m.classifier[-1].in_features, dropout))
    elif name == "swin_t":
        m = tvm.swin_t(weights=W(tvm.Swin_T_Weights)); m.head = head(m.head.in_features, dropout)
    elif name in HYBRIDS:
        m = ConvNeXtMamba(NC, head_dim=512, dropout=dropout, pretrained=pretrained, scan=name == "convnext_mamba_v2")
    else:
        raise ValueError(name)
    return m


def head_of(m, name):
    return {"resnet50": lambda: m.fc, "vit_b_16": lambda: m.heads, "swin_t": lambda: m.head}.get(name, lambda: m.classifier)()


def last_blocks(m, name):
    return {"vit_b_16": lambda: [m.encoder.layers[-2], m.encoder.layers[-1], m.encoder.ln],
            "resnet50": lambda: [m.layer4],
            "densenet121": lambda: [m.features.denseblock4, m.features.norm5],
            "mobilenet_v3_large": lambda: [m.features[-3], m.features[-2], m.features[-1]],
            "vgg16": lambda: [m.features[-7:]],
            "efficientnet_b0": lambda: [m.features[-2], m.features[-1]],
            "efficientnet_b3": lambda: [m.features[-2], m.features[-1]],
            "convnext_tiny": lambda: [m.features[-1]],
            "swin_t": lambda: [m.features[-2], m.features[-1], m.norm],
            **{h: (lambda: [m.features[-1]]) for h in HYBRIDS}}[name]()


def head_group(m, name):
    """Modules trained from scratch: the head, plus the new blocks of the hybrids (both stages, head learning rate)."""
    return [head_of(m, name)] + ([m.blocks, m.in_norm, m.out_norm] if name in HYBRIDS else [])


def set_trainable(m, name, stage):
    for p in m.parameters():
        p.requires_grad = False
    for mod in head_group(m, name) + (last_blocks(m, name) if stage == 2 else []):
        for p in mod.parameters():
            p.requires_grad = True
    if name in HYBRIDS:
        m.pos_embed.requires_grad = True


def freeze_frozen_bn(m):
    for mod in m.modules():
        if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d)):
            ps = list(mod.parameters(recurse=False))
            if ps and not any(p.requires_grad for p in ps):
                mod.eval()


# %% 9. Preflight: download all pretrained weights now and check every model once (so a problem shows up in minutes, not hours)
if not os.environ.get("CRC_SKIP_PREFLIGHT"):
    with torch.no_grad():
        for _n in MODELS:
            if GUARD.stop_flag:
                print("STOPPED as requested (nothing to save yet)."); sys.exit(0)
            _m = build(_n, HPARAMS[_n]["dropout"], pretrained=not SMOKE).eval()
            assert tuple(_m(torch.randn(2, 3, 224, 224)).shape) == (2, NC), _n
            set_trainable(_m, _n, 2)
            print(f"  {_n:<20} ok  {sum(p.numel() for p in _m.parameters()) / 1e6:7.2f} M params, "
                  f"{sum(p.numel() for p in _m.parameters() if p.requires_grad) / 1e6:6.2f} M trainable in stage 2")
            del _m
        gc.collect()
save_json({"torch": torch.__version__, "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "python": sys.version.split()[0], "models": MODELS, "seeds": SEEDS, "split_seed": SPLIT_SEED, "hparams": HPARAMS,
           "batch": BATCH, "warmup_epochs": WARMUP_EPOCHS, "finetune_epochs": FINETUNE_EPOCHS, "amp": AMP,
           "guard": {"temp_max": GUARD.temp_max, "mem_max_gb": GUARD.mem_max},
           "n_train": len(train_df), "n_val": len(val_df), "n_test": len(test_df), "n_external": len(ext_df)},
          OUT / "environment.json")


# %% 10. Train / predict helpers
def metrics(y, p, probs=None):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="macro", labels=list(range(NC)), zero_division=0)
    out = {"acc": accuracy_score(y, p), "prec_macro": pr, "rec_macro": rc, "f1_macro": f1,
           "mcc": matthews_corrcoef(y, p)}
    if probs is not None and len(set(np.asarray(y).tolist())) == NC:
        out["auc_macro"] = roc_auc_score(y, probs, multi_class="ovr", average="macro")
    return out


def run_epoch(m, dl, crit, opt=None, scaler=None):
    train = opt is not None
    m.train(train)
    if train:
        freeze_frozen_bn(m)
    ys, ps, tot = [], [], 0.0
    for x, y in dl:
        GUARD.tick()
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        with torch.set_grad_enabled(train), torch.autocast(DEVICE.type, enabled=AMP):
            out = m(x); loss = crit(out, y)
        if train:
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], 1.0)
            scaler.step(opt); scaler.update()
        tot += loss.item() * len(y); ys += y.tolist(); ps += out.argmax(1).tolist()
    r = metrics(ys, ps); r["loss"] = tot / len(ys)
    return r


@torch.no_grad()
def predict(m, dl):
    m.eval(); probs, ys = [], []
    for x, y in dl:
        GUARD.tick()
        with torch.autocast(DEVICE.type, enabled=AMP):
            out = m(x.to(DEVICE, non_blocking=True))
        probs.append(torch.softmax(out.float(), 1).cpu().numpy()); ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys)


def train_model(name, seed):
    seed_all(seed)
    hp = HPARAMS[name]
    m = build(name, hp["dropout"], pretrained=not SMOKE).to(DEVICE)
    counts = np.bincount(train_df["label_id"], minlength=NC).astype(np.float32)
    w = torch.tensor(len(train_df) / (NC * np.maximum(counts, 1)), device=DEVICE)
    crit = nn.CrossEntropyLoss(weight=w, label_smoothing=LABEL_SMOOTH)
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=AMP)
    tl, vl = loader(train_df, train_tf, shuffle=True, persist=True), loader(val_df, eval_tf, persist=True)
    tag = f"{name}_seed{seed}"
    ck = OUT / "checkpoints" / f"{tag}_best.pth"
    sp = OUT / "checkpoints" / f"{tag}_resume.pt"                 # last-epoch state, used to resume
    st = torch.load(sp, map_location=DEVICE, weights_only=False) if sp.exists() else None
    best, bad, hist = (st["best"], st["bad"], st["hist"]) if st else (-1.0, 0, [])
    stage0, ep0 = (st["stage"], st["epoch"]) if st else (1, 0)
    if st:
        m.load_state_dict(st["model"]); scaler.load_state_dict(st["scaler"])
        print(f"[{tag}] resuming at stage {stage0}, after epoch {ep0}")

    def save_state(stage, ep, opt, sched=None):
        obj = {"stage": stage, "epoch": ep, "model": m.state_dict(), "opt": opt.state_dict(),
               "sched": sched.state_dict() if sched else None, "scaler": scaler.state_dict(),
               "best": best, "bad": bad, "hist": hist}
        atomic(sp, lambda t: torch.save(obj, t))

    if stage0 == 1:                                               # stage 1: head only
        set_trainable(m, name, 1)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=hp["head_lr"], weight_decay=hp["weight_decay"])
        if st:
            opt.load_state_dict(st["opt"])
        for ep in range(ep0, WARMUP_EPOCHS):
            seed_all(seed * 1000 + 100 + ep)                      # same shuffle order whether or not we resumed
            t = time.time(); tr = run_epoch(m, tl, crit, opt, scaler); va = run_epoch(m, vl, crit)
            if va["f1_macro"] > best + MIN_DELTA:
                best = va["f1_macro"]; atomic(ck, lambda t: torch.save(m.state_dict(), t))
            hist.append({"stage": "warmup", "epoch": ep + 1, **{f"train_{k}": v for k, v in tr.items()}, **{f"val_{k}": v for k, v in va.items()}})
            print(f"[{tag}] warmup {ep+1}/{WARMUP_EPOCHS} val F1 {va['f1_macro']:.4f} ({time.time()-t:.0f}s)", flush=True)
            save_state(1, ep + 1, opt)
        m.load_state_dict(torch.load(ck, map_location=DEVICE))    # stage 2 starts from the best stage-1 weights
        ep0 = 0

    set_trainable(m, name, 2)                                     # stage 2: last block + head
    hpar = [p for mod in head_group(m, name) for p in mod.parameters()] + ([m.pos_embed] if name in HYBRIDS else [])
    hid = {id(p) for p in hpar}
    bp = [p for p in m.parameters() if p.requires_grad and id(p) not in hid]
    opt = torch.optim.AdamW([{"params": bp, "lr": BACKBONE_LR}, {"params": hpar, "lr": HEAD_LR}], weight_decay=hp["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=FINETUNE_EPOCHS, eta_min=1e-7)
    if st and stage0 == 2:
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
    for ep in range(ep0, FINETUNE_EPOCHS):
        if bad >= PATIENCE:
            break
        seed_all(seed * 1000 + 200 + ep)
        t = time.time(); tr = run_epoch(m, tl, crit, opt, scaler); va = run_epoch(m, vl, crit); sched.step()
        if va["f1_macro"] > best + MIN_DELTA:
            best, bad = va["f1_macro"], 0; atomic(ck, lambda t: torch.save(m.state_dict(), t))
        else:
            bad += 1
        hist.append({"stage": "finetune", "epoch": ep + 1, **{f"train_{k}": v for k, v in tr.items()}, **{f"val_{k}": v for k, v in va.items()}})
        print(f"[{tag}] finetune {ep+1}/{FINETUNE_EPOCHS} val F1 {va['f1_macro']:.4f} ({time.time()-t:.0f}s)", flush=True)
        save_state(2, ep + 1, opt, sched)
    pd.DataFrame(hist).to_csv(OUT / f"{tag}_history.csv", index=False)
    m.load_state_dict(torch.load(ck, map_location=DEVICE))
    del tl, vl
    return m


# %% 11. XAI faithfulness (Grad-CAM deletion AND insertion) for every architecture
def cam_layer(m, name):
    """(module whose output is the last spatial feature map, its layout)."""
    if name == "vit_b_16":
        return m.encoder.layers[-1].ln_1, "tokens"     # not encoder.ln: only the class token is read after it, so patch gradients are 0
    if name == "swin_t":
        return m.features[-1], "nhwc"                  # (B, 7, 7, C)
    if name == "resnet50":
        return m.layer4[-1], "nchw"
    if name == "densenet121":
        return m.features.norm5, "nchw"
    return m.features[-1], "nchw"


def to_nchw(t, layout):
    if layout == "tokens":
        t = t[:, 1:]; n = int(round(t.shape[1] ** 0.5))
        return t.reshape(t.shape[0], n, n, -1).permute(0, 3, 1, 2)
    return t.permute(0, 3, 1, 2) if layout == "nhwc" else t


def cam_faithfulness(m, name, frame, n_per_class=50, steps=10):
    """Remove (deletion) or add (insertion) pixels in Grad-CAM order vs random order and track the predicted-class
    probability. Faithful map: deletion AUC low, insertion AUC high, both clearly better than random order."""
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    sub = pd.concat([g.sample(min(n_per_class, len(g)), random_state=SPLIT_SEED)
                     for _, g in frame.groupby("label_id")]).reset_index(drop=True)
    dl = loader(sub, eval_tf)
    layer, layout = cam_layer(m, name)
    store = {}

    def fwd(mod, inp, out):
        if torch.is_grad_enabled() and out.requires_grad:
            store["a"] = out.detach().clone()
            out.register_hook(lambda g: store.__setitem__("g", g.detach()))
    handle = layer.register_forward_hook(fwd)
    curves = {(k, md): [] for k in ("cam", "random") for md in ("deletion", "insertion")}
    gen, n_zero = torch.Generator().manual_seed(SPLIT_SEED), 0
    for x, _ in dl:
        x = x.to(DEVICE)
        with torch.enable_grad():
            xr = x.clone().requires_grad_(True)
            out = m(xr); cls = out.argmax(1)
            out.gather(1, cls[:, None]).sum().backward()
        a, gr = to_nchw(store["a"].float(), layout), to_nchw(store["g"].float(), layout)
        cam = F.relu((gr.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False).flatten(1)
        npx = cam.shape[1]
        n_zero += int((cam.amax(1) <= 0).sum())
        cam = cam / cam.amax(1, keepdim=True).clamp_min(1e-12) + 1e-6 * torch.rand(cam.shape, generator=gen).to(DEVICE)  # random ties
        orders = {"cam": cam.argsort(1, descending=True),
                  "random": torch.stack([torch.randperm(npx, generator=gen) for _ in range(len(x))]).to(DEVICE)}
        for kind, ordr in orders.items():
            for mode in ("deletion", "insertion"):
                probs = []
                for s in range(steps + 1):
                    GUARD.tick()
                    k = int(npx * s / steps)
                    mask = torch.zeros(len(x), npx, device=DEVICE) if mode == "insertion" else torch.ones(len(x), npx, device=DEVICE)
                    if k:
                        mask.scatter_(1, ordr[:, :k], 1.0 if mode == "insertion" else 0.0)
                    xm = x * mask.view(len(x), 1, *x.shape[-2:])          # absent pixels -> dataset mean colour
                    with torch.no_grad(), torch.autocast(DEVICE.type, enabled=AMP):
                        p = torch.softmax(m(xm).float(), 1).gather(1, cls[:, None]).squeeze(1)
                    probs.append(p.cpu().numpy())
                curves[(kind, mode)].append(np.stack(probs, 1))
    handle.remove()
    trap = getattr(np, "trapezoid", getattr(np, "trapz", None))
    res = {"n_images": len(sub), "n_zero_maps": n_zero, "layout": layout}
    for (kind, mode), cl in curves.items():
        c = np.concatenate(cl).mean(0)
        res[f"{mode}_auc_{kind}"] = float(trap(c, dx=1.0 / steps))
        res[f"curve_{mode}_{kind}"] = c.round(4).tolist()
    return res


# %% 12. Efficiency (once per model): parameters, GFLOPs, latency, throughput
def measure_efficiency(m):
    from torch.utils.flop_counter import FlopCounterMode
    m.eval()
    res = {"params_m": sum(p.numel() for p in m.parameters()) / 1e6}
    sync = torch.cuda.synchronize if DEVICE.type == "cuda" else (lambda: None)
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    x1 = torch.randn(1, 3, 224, 224, device=DEVICE)
    with torch.no_grad():
        with FlopCounterMode(display=False) as fc:
            m(x1)
        res["gflops"] = fc.get_total_flops() / 1e9                  # matmul/conv FLOPs (2 x MACs), batch 1
        with torch.autocast(DEVICE.type, enabled=AMP):
            for _ in range(2 if SMOKE else 15):
                m(x1)
            sync(); ts = []
            for _ in range(3 if SMOKE else 60):
                GUARD.tick(); sync(); t = time.perf_counter(); m(x1); sync(); ts.append(time.perf_counter() - t)
            res["latency_ms_bs1"] = float(np.median(ts) * 1e3)
            xb = torch.randn(BATCH, 3, 224, 224, device=DEVICE)
            for _ in range(1 if SMOKE else 3):
                m(xb)
            sync(); t = time.perf_counter()
            n_rep = 1 if SMOKE else 10
            for _ in range(n_rep):
                m(xb)
            sync(); res["throughput_img_s"] = BATCH * n_rep / (time.perf_counter() - t)
    if DEVICE.type == "cuda":
        res["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
    return res


# %% 13. Main loop: for each seed, for each model: train -> evaluate -> save (resumable)
res_path = OUT / "revision_metrics.csv"
done_f = lambda n, s: OUT / f"{n}_seed{s}_done.json"
done = lambda n, s: done_f(n, s).exists()
pred_f = lambda n, s, ev, pr: OUT / "predictions" / f"{n}_seed{s}_{ev}_{pr}_preds.npz"
try:
    rows = pd.read_csv(res_path).to_dict("records")
except (FileNotFoundError, pd.errors.EmptyDataError):
    rows = []
rows = [r for r in rows if done(r["model"], r["seed"])]                  # drop partial rows of an unfinished run
for s in SEEDS:                                                           # rebuild rows of a finished run from saved predictions
    for n in MODELS:
        if done(n, s) and not any(r["model"] == n and r["seed"] == s for r in rows):
            for ev, pr, *_ in EVALS:
                d = np.load(pred_f(n, s, ev, pr))
                rows.append({"model": n, "seed": s, "eval_set": ev, "probe": pr, "n": len(d["y_true"]),
                             **metrics(d["y_true"], d["y_pred"], d["probs"])})


def make_zip():
    zpath = OUT.parent / f"{OUT.name}.zip"

    def w(t):
        with zipfile.ZipFile(t, "w", zipfile.ZIP_DEFLATED) as z:
            for p in OUT.rglob("*"):
                if p.is_file() and "checkpoints" not in p.parts and p.suffix != ".tmp":
                    z.write(p, p.relative_to(OUT.parent))
    atomic(zpath, w)
    return zpath


def run_one(name, seed):
    t, pause0 = time.time(), GUARD.pause_s
    m = train_model(name, seed)
    for eval_set, probe, frame, tf, pr in EVALS:
        probs, y = predict(m, loader(frame, tf, probe=pr))
        yp = probs.argmax(1)
        save_npz(pred_f(name, seed, eval_set, probe), probs=probs.astype(np.float32), y_true=y, y_pred=yp)
        r = {"model": name, "seed": seed, "eval_set": eval_set, "probe": probe, "n": len(y), **metrics(y, yp, probs)}
        if eval_set == "external_7k" and probe == "none":
            pd.DataFrame(confusion_matrix(y, yp, labels=list(range(NC))), index=CLASSES, columns=CLASSES) \
              .to_csv(OUT / f"{name}_seed{seed}_external_confusion.csv")
        rows.append(r)
        print(f"  {eval_set:<12} {probe:<13} acc {r['acc']*100:6.2f}  F1 {r['f1_macro']*100:6.2f}", flush=True)
        pd.DataFrame(rows).to_csv(str(res_path) + ".tmp", index=False)
        os.replace(str(res_path) + ".tmp", res_path)                      # saved after every evaluation, atomically
    cam = cam_faithfulness(m, name, ext_df, n_per_class=2 if SMOKE else (10 if QUICK_TEST else 50))
    save_json(cam, OUT / f"{name}_seed{seed}_cam.json")
    print(f"  Grad-CAM deletion AUC {cam['deletion_auc_cam']:.3f} (random {cam['deletion_auc_random']:.3f}) | "
          f"insertion AUC {cam['insertion_auc_cam']:.3f} (random {cam['insertion_auc_random']:.3f})", flush=True)
    eff_p = OUT / f"{name}_efficiency.json"
    if not eff_p.exists():
        eff = measure_efficiency(m); save_json(eff, eff_p)
        print(f"  efficiency: {eff['params_m']:.1f} M params, {eff['gflops']:.1f} GFLOPs, {eff['latency_ms_bs1']:.1f} ms/img (bs 1), "
              f"{eff['throughput_img_s']:.0f} img/s (bs {BATCH})", flush=True)
    save_json({"minutes": round((time.time() - t) / 60, 1), "paused_minutes": round((GUARD.pause_s - pause0) / 60, 1),
               "peak_temp_c": GUARD.peak_t, "peak_mem_gb": round(GUARD.peak_mem, 1)}, done_f(name, seed))
    rp = OUT / "checkpoints" / f"{name}_seed{seed}_resume.pt"
    if rp.exists():
        rp.unlink()                                                       # free disk space; the best checkpoint stays
    print(f"[{name} seed {seed}] done in {(time.time()-t)/60:.1f} min (peak {GUARD.peak_t:.0f} C, {GUARD.peak_mem:.0f} GB)", flush=True)
    del m; gc.collect()
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()


try:
    for seed in SEEDS:
        for name in MODELS:
            if done(name, seed):
                print(f"[{name} seed {seed}] already finished, skipping"); continue
            run_one(name, seed)
        print(f"=== seed {seed} complete; zip saved: {make_zip()} ===", flush=True)
except StopRequested as e:
    make_zip()
    n_ok = sum(done(n, s) for n in MODELS for s in SEEDS)
    print(f"\nSTOPPED cleanly ({e}). {n_ok}/{len(MODELS) * len(SEEDS)} runs finished. Safe to power off; start again to continue.", flush=True)
    sys.exit(0)
except GuardStop as e:
    print("\n[guard] STOPPED to protect the machine:", e)
    print("Progress is saved. Let it cool / free memory, then start the script again; it continues from the last epoch.")
    make_zip(); sys.exit(3)

# %% 14. Summary + one small zip to send back (checkpoints stay on disk, they are too large to upload)
res = pd.DataFrame(rows); res.to_csv(res_path, index=False)
g = res.pivot_table(index="model", columns=["eval_set", "probe"], values="acc", aggfunc="mean").mul(100).round(2)
print(g.to_string())
zpath = make_zip()
n_done = sum(done(n, s) for n in MODELS for s in SEEDS)
print(f"Finished {n_done}/{len(MODELS) * len(SEEDS)} runs. Send", zpath, "to Claude.")
