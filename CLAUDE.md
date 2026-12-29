# Colorectal histopathology experiments (Q1 / A* paper)

11 models x 3 seeds (7, 11, 23) trained on NCT-CRC-HE-100K, tested externally on CRC-VAL-HE-7K. All of it is `run_all.py`.

## Commands (always use these; never start run_all.py directly)
- `./run.sh start`  start or continue. Runs detached, so closing Claude Code does not stop it.
- `./run.sh stop`   clean stop, normally within seconds. Wait for "Safe to power off".
- `./run.sh status` finished runs, last temperature/memory reading, last log lines.
- `./run.sh quick`  short check on a small subset (separate folder `quick_results`).
- `./run.sh setup`  create the Python environment `~/crc-env` (first time only).

## Working hours
The PC is on 09:30-16:30. The run stops by itself at 16:20. When the user says "start", run `./run.sh start`, then
`./run.sh status` a minute later. When the user says "stop", run `./run.sh stop` and confirm it says "Safe to power off".

## Rules
- Limits: 70 C and 100 GB. Do not raise or disable them (CRC_TEMP_MAX, CRC_MEM_MAX_GB, ALLOW_NO_TEMP) unless the user asks.
- Do not change split, seeds, hyper-parameters or epochs once the real run has started: results would not be comparable.
- Do not delete or edit anything in `q1_results/` or `data/`. Never invent or fill in a result by hand.
- Do not run two training jobs at once.
- Errors: read the last lines of `run.log`, fix only the cause, start again. Finished runs are skipped.
- To check on it, use `./run.sh status` (few tokens). Do not poll in a loop or print the whole log.
- When it prints "Finished 33/33 runs", the user sends `q1_results.zip` to Claude, or run
  `~/crc-env/bin/python analyze.py q1_results none tables` for the tables.

## Sync (every session)
- Run `./sync.sh` at the start of a session and after finishing work: git pull, push, then copy to the private Drive
  folder (`rclone copy`, never `rclone sync`). Commit finished work first.
- The GitHub repo is public: do not commit `DESIGN.md`, results, chat logs, tokens or anything personal.

## Extra arms and other-hospital tests
- Before each arm: `./run.sh quick gray` (writes to `quick_gray/`). `OUT_DIR=$PWD/q1_results_gray` + `eval_external.py`
  tests that arm; its settings are picked from the folder name.
- After the main run: `./run.sh start gray`, `./run.sh start stain` (separate result folders). `nonorm` is optional.
- With training stopped: `~/crc-env/bin/python eval_external.py`, then `python analyze_external.py q1_results_external`
  (run with `~/crc-env/bin/python -I`). `./downloads.sh` shows dataset download progress.
