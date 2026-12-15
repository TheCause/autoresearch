# autoresearch

This is an experiment to have the LLM do its own research.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar5`). The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `README.md` — repository context.
   - `prepare.py` — fixed constants, data prep, tokenizer, dataloader, evaluation. Do not modify.
   - `train.py` — the file you modify. Model architecture, optimizer, training loop.
4. **Verify data exists**: Check that `~/.cache/autoresearch/` contains data shards and a tokenizer. If not, tell the human to run `uv run prepare.py`.
5. **Know where runs execute**: `ar/run.py` runs `train.py` on a local GPU, or on a remote one when `AR_GPU_HOST` and `AR_GPU_DIR` are set. Set `AR_AGENT` to your own name (e.g. `claude`, `codex`, `grok`, `local-qwen`): it is written in the `agent` column. `ar/run.py` creates `results.tsv` itself.
6. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment runs on a single GPU. The training script runs for a **fixed time budget of 5 minutes** (wall clock training time, excluding startup/compilation). You launch it simply as: `uv run train.py`.

**What you CAN do:**
- Modify `train.py` — this is the only file you edit. Everything is fair game: model architecture, optimizer, hyperparameters, training loop, batch size, model size, etc.

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only. It contains the fixed evaluation, data loading, tokenizer, and training constants (time budget, sequence length, etc).
- Install new packages or add dependencies. You can only use what's already in `pyproject.toml`.
- Modify the evaluation harness. The `evaluate_bpb` function in `prepare.py` is the ground truth metric.

**The goal is simple: get the lowest val_bpb.** Since the time budget is fixed, you don't need to worry about training time — it's always 5 minutes. Everything is fair game: change the architecture, the optimizer, the hyperparameters, the batch size, the model size. The only constraint is that the code runs without crashing and finishes within the time budget.

**VRAM** is a soft constraint. Some increase is acceptable for meaningful val_bpb gains, but it should not blow up dramatically.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. Conversely, removing something and getting equal or better results is a great outcome — that's a simplification win. When evaluating whether to keep a change, weigh the complexity cost against the improvement magnitude. A 0.001 val_bpb improvement that adds 20 lines of hacky code? Probably not worth it. A 0.001 val_bpb improvement from deleting code? Definitely keep. An improvement of ~0 but much simpler code? Keep.

**The first runs**: establish the baseline AND the noise floor: run the training script as is on five seeds, `python ar/run.py --seeds 42,43,44,45,46 --desc baseline`. Then `python ar/decide.py --noise` prints `sigma` (run-to-run noise of val_bpb) and the smallest gain that can be told apart from noise. Read it: gains below that number are not real, whatever a single run says.

## Output format

Once the script finishes it prints a summary like this:

```
---
val_bpb:          0.997900
training_seconds: 300.1
total_seconds:    325.9
peak_vram_mb:     45060.2
mfu_percent:      39.80
total_tokens_M:   499.6
num_steps:        953
num_params_M:     50.3
depth:            8
```

Note that the script is configured to always stop after 5 minutes, so depending on the computing platform of this computer the numbers might look different. You can extract the key metric from the log file:

```
grep "^val_bpb:" run.log
```

## Logging results

Do not write `results.tsv` by hand: `ar/run.py` appends one row per run (leave the file untracked by git):

```
commit	seed	val_bpb	memory_gb	num_steps	status	agent	description
```

`status` is `ok`, `crash` (no val_bpb, or NaN), `shared` (another process was on the GPU: fewer steps, not comparable) or `invalid` (the log did not report the seed the run was given: never remove the `SEED` lines of `train.py` nor its `seed:` print, or your runs cannot be compared). Logs are kept in `results/logs/`.

## Why one run is not enough

`val_bpb` moves between two runs of the same code: the budget is wall-clock, so the number of steps varies, and the init seed matters. On an RTX 3090, two baseline runs reported for the same configuration and seed differed by ~0.005 val_bpb (two points: a hint, not a measurement — the five-seed baseline gives the real number), about the size of many "improvements". A branch that keeps every single-run win climbs noise. So the decision is made by `ar/decide.py`, never by eye:

- candidate with 1 run, not better than the reference mean: **DISCARD**;
- candidate with 1 run, better: **CONFIRM**, run it on 2 more seeds (`--seeds 43,44`);
- candidate with 3 runs: **KEEP** only if its mean gain exceeds `2 * sigma * sqrt(1/n_cand + 1/n_ref)`, else **DISCARD**.

Most ideas cost one run; only promising ones cost three. Fewer experiments per night, but the ones you keep are real.

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch/mar5` or `autoresearch/mar5-gpu0`).

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on (HEAD is the current best, with 3+ runs logged).
2. Tune `train.py` with an experimental idea by directly hacking the code.
3. git commit
4. Run it once: `python ar/run.py --seeds 42 --desc "<what you tried>" > run.out 2>&1`, then `tail -n 1 run.out` (do NOT let training logs flood your context).
5. If `status=crash`, read the end of the log named in that line (`tail -n 50 <log>`) and attempt a fix. If you can't get things to work after more than a few attempts, give up.
6. Decide: `python ar/decide.py` (compares HEAD to HEAD~1).
   - `CONFIRM`: run `python ar/run.py --seeds 43,44 --desc "<same>"`, then `python ar/decide.py` again.
   - `KEEP`: you "advance" the branch, keeping the git commit.
   - `DISCARD`: `git reset --hard HEAD~1`.
7. Every ~10 experiments, `python ar/decide.py --noise`: sigma improves as more commits get several runs.

The idea is that you are a completely autonomous researcher trying things out. If they work, keep. If they don't, discard. And you're advancing the branch so that you can iterate. If you feel like you're getting stuck in some way, you can rewind but you should probably do this very very sparingly (if ever).

**Timeout**: Each run should take ~5 minutes total (+ a few seconds for startup and eval overhead). `ar/run.py` kills a run after 15 minutes (waiting for the GPU lock does not count) and logs it as a crash.

**Several agents, one GPU**: other agents (other models) may share the GPU. Each works in its own git worktree and branch (e.g. `autoresearch/<tag>-<agent>`); `ar/run.py` takes an exclusive GPU lock, so runs queue instead of colliding. A run may therefore wait before it starts: that is normal, do not kill it.

**Crashes**: If a run crashes (OOM, or a bug, or etc.), use your judgment: If it's something dumb and easy to fix (e.g. a typo, a missing import), fix it and re-run. If the idea itself is fundamentally broken, just skip it, log "crash" as the status in the tsv, and move on.

**NEVER STOP**: Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. If you run out of ideas, think harder — read papers referenced in the code, re-read the in-scope files for new angles, try combining previous near-misses, try more radical architectural changes. The loop runs until the human interrupts you, period.

As an example use case, a user might leave you running while they sleep. If each run takes ~5 minutes you can run approx 12/hour, about 100 runs over the average human sleep; with confirmations that means fewer experiments, but kept results you can trust. The user then wakes up to experimental results, all completed by you while they slept!
