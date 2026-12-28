# Provider-selective distillation: thesis and testbed

Final-year thesis (LaTeX, repo root) and its experiments (`experiments/psd`). Work follows `docs/PLAN.md`, one
session per conversation. Read `docs/DESIGN.md` (what and why), `docs/PROGRESS.md` (where we are) and the plan's
section for this session. Log every decision in `docs/DECISIONS.md`.

## Commands

```bash
source ~/fyp/env.sh                      # venv, FYP, HF cache; needed before everything below
cd experiments/psd
python -m pytest -q                      # CPU only, about 10 s
ruff check .  &&  pyright .
python sim_selectors.py --free           # selector simulator, CPU
./freegpu.sh                             # idle GPUs, or exit 1
setsid nohup ./run_queue.sh jobs.txt > ~/fyp/queue_x.log 2>&1 < /dev/null &
```

Thesis: `export PATH=$HOME/fyp/texlive/bin/x86_64-linux:$PATH; latexmk -pdf -outdir=build main.tex`

## Layout

- `experiments/psd/` is the live testbed. `~/fyp/psd` (git tag `testbed-original`) is the frozen original behind
  the old runs, with the screening and pilot scripts since removed: do not edit it.
- `train.py` round loop; `arm_selectors.py` selectors; `tasks.py` domains, prompts, checkers; `sandbox.py` runs generated
  code (program and tests in separate sandboxes); `providers.py` cached teacher answers; `build_splits.py` data;
  `evaluate_adapter.py` greedy evaluation; `run_queue.sh` GPU queue; `report/` thesis figures and analyses of old runs.
- `experiments/ctkd_vs_gkd/` earlier experiment; `tasks.py` imports its `countdown.py`.
- `~/fyp/{data,cache,runs,hf_cache}` stay outside git. A run is `runs/<name>/` with `config.json`, `log.jsonl`,
  `summary.json`, `ckpt_*`, `final/`.
- `requirements.lock` is the pinned environment (Python 3.12). Update it whenever a package changes.

## Traps

- **Never let a generated program share a process, folder of tests or stdout with its judge**, or rewards can be
  forged. Only plain return values may cross (`sandbox.py`). `tests/test_tasks.py` holds the known attacks.
- **Splits are frozen.** `splits.json` has their hashes. Ids are positional, so `build_splits.py` refuses to replace a
  file; add new splits with a separate function. `load()` skips the items in `excluded.json`.
- **Greedy and sampled accuracy can disagree**: old runs raised only the sampled one on MATH and code. Report both.
- **No true resume.** `--init_from` restores adapter, optimiser and prompt pointer, but not round, selector, RNG.
- `train.py` drops prompts whose answers all agree and divides the loss by the tokens of *informative* groups only.
  The first is wrong for KL; the second differs from the thesis equation.
- Logit widths differ: 151,936 (student, 3B) against 152,064 (7B, Coder-7B).
- Learning curves come from the `monitor` split. Selectors may read only `selection`.
- Do not name a module `selectors.py`: it shadows the standard library.
- vLLM needs a fixed `--kv_gib`; its profiler counts other processes' memory. One run per GPU.
- GPUs are shared with no scheduler: at most two, idle only. Another user can take one before a job starts.
- Use `/bin/grep`: the shell's `grep` is a wrapper that can hide counts. `pkill -f` can kill the calling shell.
- `HF_HUB_DISABLE_XET=1` must stay set: the Xet client stalls on this network.
- Keep `~/fyp/HANDOFF.md`, tokens, checkpoints, caches and logs out of git.
