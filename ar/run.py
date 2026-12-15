"""
Run train.py at the current commit on one or more seeds, log each run to results.tsv.

Several agents (any model, any machine) can share one GPU: every run takes an
exclusive lock on the GPU host, so runs queue instead of colliding, and the GPU
keeps training while the other agents think.

Local GPU (this machine):
  python ar/run.py --seeds 42 --desc "increase LR to 0.04"
Remote GPU over ssh (placeholders, set your own):
  export AR_GPU_HOST=user@gpu-host           # ssh target
  export AR_GPU_DIR=/path/to/autoresearch    # clone with a synced .venv on that host
  python ar/run.py --seeds 42,43,44 --desc "baseline"

Environment:
  AR_PLATFORM GPU name written in the 'platform' column (e.g. rtx3090, a100-40g, h100).
              Required: with a wall-clock budget, runs only compare on the same platform.
  AR_AGENT    name written in the 'agent' column (e.g. claude, codex, grok, local-qwen)
  AR_RESULTS  results file (default results.tsv)
  AR_TRAIN_FILE  training script (default train.py; e.g. train_tpu_jax.py on a TPU)
  AR_RUN_CMD     local launcher (default "uv run"; e.g. "python3" on a Colab TPU,
                 whose preinstalled jax a fresh uv environment would not have)

Exit code 0 when every run produced a val_bpb, 1 otherwise.
"""

import argparse
import fcntl
import os
import re
import shlex
import subprocess
import sys
import time

HEADER = "commit\tseed\tval_bpb\tmemory_gb\tnum_steps\tstatus\tplatform\tagent\tdescription\n"
SUMMARY = re.compile(r"^(val_bpb|peak_vram_mb|num_steps|seed|gpu_other_procs_before|gpu_other_procs_after):\s+(\S+)", re.M)
# Other compute processes on the GPU, counted right before and after training.
GPU_PROBE = "nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | wc -l"
def train_file(env=os.environ):
    return env.get("AR_TRAIN_FILE", "train.py")


def code_files(env=os.environ):
    return [train_file(env), "prepare.py"]


def local_command(env=os.environ):
    return shlex.split(env.get("AR_RUN_CMD", "uv run")) + [train_file(env)]


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def parse_summary(log_text, seed):
    """Return (status, val_bpb, memory_gb, num_steps) from a train.py log.

    status: ok | crash | invalid (the run did not report the seed it was given,
    i.e. the seeding line was edited away) | shared (another process used the
    GPU: with a wall-clock budget the run got fewer steps). invalid and shared
    runs keep their number in the file but are never compared.
    """
    found = {}
    for key, value in SUMMARY.findall(log_text):
        found[key] = value  # last occurrence wins
    if "val_bpb" not in found:
        return "crash", 0.0, 0.0, 0
    val = float(found["val_bpb"])
    mem = float(found.get("peak_vram_mb", 0.0)) / 1024
    steps = int(found.get("num_steps", 0))
    if found.get("seed") != str(seed):
        return "invalid", val, mem, steps
    if val != val:  # NaN
        return "crash", 0.0, mem, steps
    others = [int(found.get(k, "0")) for k in ("gpu_other_procs_before", "gpu_other_procs_after")]
    if any(others):
        return "shared", val, mem, steps
    return "ok", val, mem, steps


def run_local(seed, timeout, log_path):
    lock_path = os.environ.get("AR_LOCK", os.path.expanduser("~/.cache/autoresearch/gpu.lock"))
    os.makedirs(os.path.dirname(lock_path), exist_ok=True)
    env = dict(os.environ, AR_SEED=str(seed))
    with open(lock_path, "w") as lock, open(log_path, "w") as log:
        fcntl.flock(lock, fcntl.LOCK_EX)  # waits for other agents' runs
        probe = lambda tag: subprocess.run(["sh", "-c", f'echo "{tag}: $({GPU_PROBE})"'],
                                           stdout=log, stderr=subprocess.STDOUT)
        probe("gpu_other_procs_before")
        log.flush()
        try:
            subprocess.run(local_command(), stdout=log, stderr=subprocess.STDOUT,
                           env=env, timeout=timeout)
        except subprocess.TimeoutExpired:
            log.write("\nAR: run killed after timeout\n")
        log.flush()
        probe("gpu_other_procs_after")


def run_remote(host, gpu_dir, commit, seed, timeout, log_path):
    job = f"{gpu_dir}/jobs/{commit}-s{seed}-{int(time.time())}"
    subprocess.run(["ssh", host, f"mkdir -p {shlex.quote(job)}"], check=True)
    subprocess.run(["scp", "-q", *code_files(), f"{host}:{job}/"], check=True)
    inner = (f'echo "gpu_other_procs_before: $({GPU_PROBE})"; '
             f"AR_SEED={seed} timeout {timeout} {shlex.quote(gpu_dir)}/.venv/bin/python "
             f"{shlex.quote(train_file())}; "
             f'echo "gpu_other_procs_after: $({GPU_PROBE})"')
    cmd = (f"cd {shlex.quote(job)} && flock {shlex.quote(gpu_dir)}/gpu.lock "
           f"sh -c {shlex.quote(inner)} > run.log 2>&1; cat run.log")
    with open(log_path, "w") as log:
        subprocess.run(["ssh", host, cmd], stdout=log, stderr=subprocess.STDOUT)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", default="42", help="comma-separated, e.g. 42,43,44")
    p.add_argument("--desc", required=True, help="short description of what this commit tries")
    p.add_argument("--platform", default=os.environ.get("AR_PLATFORM"))
    p.add_argument("--agent", default=os.environ.get("AR_AGENT", "unknown"))
    p.add_argument("--results", default=os.environ.get("AR_RESULTS", "results.tsv"))
    p.add_argument("--timeout", type=int, default=900, help="seconds per run, lock wait excluded")
    a = p.parse_args(argv)

    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *code_files()]).returncode != 0:
        sys.exit(f"AR: {train_file()}/prepare.py have uncommitted changes; commit first so the hash names the code")
    if not a.platform:
        sys.exit("AR: set AR_PLATFORM (or --platform), e.g. rtx3090: results only compare on one platform")
    commit = git("rev-parse", "--short=7", "HEAD")
    seeds = [int(s) for s in a.seeds.split(",") if s.strip()]
    host, gpu_dir = os.environ.get("AR_GPU_HOST"), os.environ.get("AR_GPU_DIR")
    if bool(host) != bool(gpu_dir):
        sys.exit("AR: set both AR_GPU_HOST and AR_GPU_DIR, or neither (local GPU)")

    os.makedirs("results/logs", exist_ok=True)
    if not os.path.exists(a.results):
        with open(a.results, "w") as f:
            f.write(HEADER)

    all_ok = True
    desc = a.desc.replace("\t", " ").replace("\n", " ")
    for seed in seeds:
        log_path = f"results/logs/{commit}-s{seed}-{int(time.time())}.log"
        if host:
            run_remote(host, gpu_dir, commit, seed, a.timeout, log_path)
        else:
            run_local(seed, a.timeout, log_path)
        with open(log_path) as f:
            status, val, mem, steps = parse_summary(f.read(), seed)
        all_ok &= status == "ok"
        with open(a.results, "a") as f:
            f.write(f"{commit}\t{seed}\t{val:.6f}\t{mem:.1f}\t{steps}\t{status}\t{a.platform}\t{a.agent}\t{desc}\n")
        print(f"RUN {commit} platform={a.platform} seed={seed} status={status} val_bpb={val:.6f} "
              f"memory_gb={mem:.1f} num_steps={steps} log={log_path}", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
