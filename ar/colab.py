"""Prepare a fresh Colab runtime (GPU or TPU) for ar/run.py and ar/agent.py.

    import sys; sys.path.insert(0, "ar")
    import colab; colab.setup()

Detects the accelerator, installs what the training script needs, downloads the data,
fits the batch size to the card, and sets AR_PLATFORM, AR_TRAIN_FILE and AR_RUN_CMD
in os.environ (so the runner and the agent pick them up).

GPU: compute capability 8.0 or more (L4, A100, H100); train.py needs bf16 and
FlashAttention 3, so a T4 is refused. TPU (v5e-1, v6e-1): train_tpu_jax.py with the
image's preinstalled jax. The probes run in subprocesses: the notebook kernel must
not hold the TPU, or the training run could not open it.
"""

import os
import re
import shutil
import subprocess
import sys


def sh(cmd, **kw):
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, **kw)


def platform_name(raw):
    """'NVIDIA A100-SXM4-40GB' -> 'a100-sxm4-40gb'; 'TPU v5 lite' -> 'tpu-v5-lite'."""
    name = re.sub(r"^NVIDIA ", "", raw.strip())
    return re.sub(r"\s+", "-", name).lower()


def detect():
    """Return ('gpu', name, compute_cap, mem_mib) or ('tpu', kind, None, None)."""
    if shutil.which("nvidia-smi"):
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True)
        if out.returncode == 0 and out.stdout.strip():
            name, cap, mem = [x.strip() for x in out.stdout.splitlines()[0].split(",")]
            return "gpu", name, float(cap), int(float(mem))
    probe = "import jax; d = jax.devices()[0]; print(d.platform, '|', d.device_kind)"
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    if out.returncode == 0 and out.stdout.strip().startswith("tpu"):
        return "tpu", out.stdout.strip().split("|", 1)[1].strip(), None, None
    raise SystemExit("AR: no usable accelerator. In Colab: Runtime > Change runtime type > "
                     "L4, A100, H100 or TPU v5e-1.")


def fit_batch(src, mem_mib):
    """Shrink the per-device batch so the default model fits the card (train.py text in, text out)."""
    if mem_mib < 30000:   # 24 GB cards (L4, RTX 3090): measured on an L4, 15 Dec 2026
        src = re.sub(r"^DEVICE_BATCH_SIZE = 128 .*$", "DEVICE_BATCH_SIZE = 32  # fits a 24 GB card", src, flags=re.M)
        src = re.sub(r"^TOTAL_BATCH_SIZE = 2\*\*19 .*$", "TOTAL_BATCH_SIZE = 2**17 # fits a 24 GB card", src, flags=re.M)
    elif mem_mib < 70000:  # 40 GB cards (A100 40GB)
        src = re.sub(r"^DEVICE_BATCH_SIZE = 128 .*$", "DEVICE_BATCH_SIZE = 64  # fits a 40 GB card", src, flags=re.M)
    return src


def setup(repo_dir="."):
    os.chdir(repo_dir)
    kind, name, cap, mem = detect()
    plat = os.environ.get("AR_PLATFORM") or platform_name(name)
    subprocess.run(["git", "config", "user.email", "ar@localhost"], check=True)
    subprocess.run(["git", "config", "user.name", "ar"], check=True)

    if kind == "gpu":
        print(f"GPU: {name}, compute capability {cap}, {mem} MiB", flush=True)
        if cap < 8.0:
            raise SystemExit(f"AR: {name} (compute capability {cap}) cannot run train.py (needs 8.0+: "
                             "bf16, FlashAttention 3). Disconnect this runtime to stop paying for it, "
                             "then choose L4, A100, H100 or TPU v5e-1.")
        train, run_cmd = "train.py", "uv run"
        if not shutil.which("uv"):
            sh(f"{sys.executable} -m pip install -q uv")
        sh("uv sync -q")
        sh("uv run prepare.py --num-shards 10")
        with open(train) as f:
            src = f.read()
        fitted = fit_batch(src, mem)
        if fitted != src:
            with open(train, "w") as f:
                f.write(fitted)
            subprocess.run(["git", "commit", "-q", "-am", f"batch size for {plat}"], check=True)
    else:
        print(f"TPU: {name}", flush=True)
        train, run_cmd = "train_tpu_jax.py", "python3"
        # flax 0.11.2 in the Colab TPU image of 15 Dec 2026 breaks on its jax 0.11.2
        sh(f'{sys.executable} -m pip install -q rustbpe tiktoken pyarrow requests "flax>=0.12"')
        sh("python3 prepare.py --num-shards 10")

    os.environ.update(AR_PLATFORM=plat, AR_TRAIN_FILE=train, AR_RUN_CMD=run_cmd)
    print(f"ready: AR_PLATFORM={plat} AR_TRAIN_FILE={train} AR_RUN_CMD={run_cmd}", flush=True)
    return plat
