# Colorectal histopathology experiments

Nine-class tissue classification of H&E patches: 11 models x 3 seeds, trained on NCT-CRC-HE-100K, tested on
CRC-VAL-HE-7K and on STARC-9 (other hospitals). Research code, not for clinical use.

Everything used is free: Python and open-source packages, and public datasets
([Zenodo 1214456](https://zenodo.org/records/1214456), [STARC-9](https://huggingface.co/datasets/Path2AI/STARC-9),
both CC-BY-4.0: cite their authors). No account, key or payment is needed.

## Which setup do I need?

| Your computer | What you can do | Setup |
|---|---|---|
| Any laptop, no GPU | read the code, build tables and statistics from result files | A |
| Linux PC with an NVIDIA GPU | everything, including training | B |

Git is needed to clone: <https://git-scm.com/downloads>. You can also use "Code > Download ZIP" on GitHub.

    git clone https://github.com/webaiedu/CRC_PAPER.git
    cd CRC_PAPER

## A. Laptop (Windows, macOS, Linux), no GPU

Needs Python 3.10+ and about 500 MB of disk. On Windows, type `py` instead of `python3`.

    python3 lite.py setup                      # installs numpy, pandas, scipy into .venv-lite, then tests itself
    python3 lite.py tables q1_results.zip      # tables from a results file
    python3 lite.py external q1_results_external

Result files are **not** in this repository. Ask the authors for them.

## B. GPU training (Linux, NVIDIA)

Tested on one machine only (NVIDIA DGX Spark, ARM, Python 3.12, CUDA 13). Elsewhere it may need changes.

    sudo apt-get install -y python3-venv python3-dev   # Python.h is needed by the GPU libraries
    ./run.sh setup          # Python environment in ~/crc-env
    ./run.sh quick          # short test; downloads about 12.5 GB of data first
    ./run.sh start          # full run (tens of hours); ./run.sh stop / status / log

`run.sh` stops at 16:20 by default: use `STOP_AT= ./run.sh start` for no time limit. A temperature guard pauses at
68 C and stops at 75 C, and memory use is limited to 100 GB. Do not raise these limits unless you know your hardware.
Test data from other hospitals: `./get_data.sh` (extra downloads, about 22 GB; see `eval_external.py`).

`sync.sh` and `CRC_TP.txt` are the authors' own working files; you do not need them.
