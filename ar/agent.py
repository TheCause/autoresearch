"""Experiment loop driven by a language model, with the noise-aware decision rule.

Each experiment: the model proposes ONE change to the training file as search/replace
edits; the change is checked (applies cleanly, parses, keeps the seed lines),
committed, run on one seed (ar/run.py), then ar/decide.py confirms it on two more
seeds, keeps it, or discards it (git reset to the best commit).

Run it inside a Colab notebook (see autoresearch_colab.ipynb) so the "colab" provider
can use Colab's built-in Gemini without an API key; or from a shell:

    python ar/agent.py --provider gemini --experiments 10 --hours 4

Providers:
  colab   google.colab.ai, only in a notebook opened in the Colab UI (no key)
  gemini  Gemini API, key in GEMINI_API_KEY
  openai  OpenAI Responses API, key in OPENAI_API_KEY
Results: results.tsv (one row per run) and results/agent_history.jsonl (one line per
experiment: description, verdict, gain).
"""

import argparse
import ast
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import decide  # noqa: E402

DEFAULT_MODELS = {
    "colab": "google/gemini-3.8-flash",
    "gemini": "gemini-3.8-flash",
    "openai": "gpt-6.2-astra",
}
HISTORY = "results/agent_history.jsonl"
BASELINE_SEEDS = "42,43,44,45,46"
CONFIRM_SEEDS = "43,44"
REQUIRED_LINES = ('os.environ.get("AR_SEED"', 'print(f"seed:')

SYSTEM = """You are an ML researcher improving a small GPT pretraining script.
Goal: lower val_bpb (validation bits per byte; lower is better). Every run trains for
a fixed 5-minute wall-clock budget on the same hardware, then evaluates.

Rules:
- Change only the training file shown. prepare.py (data, tokenizer, evaluation) is fixed.
- No new packages. Do not touch the seed lines (AR_SEED) or the final summary prints.
- Propose ONE idea per reply: small, testable, different from what was already tried.
- A change is kept only if its mean over 3 seeds beats the reference by more than the
  run-to-run noise. Gains smaller than the noise are thrown away, so aim for clear effects.
- Simpler is better at equal performance; a crash or out-of-memory wastes a run.

Reply format, exactly:
DESCRIPTION: <one line: what you change and why>
<<<<<<< SEARCH
<exact lines copied from the file, enough to be unique>
=======
<replacement lines>
>>>>>>> REPLACE
(one or more SEARCH/REPLACE blocks, nothing else after them)"""

BLOCK = re.compile(r"<<<<<<< SEARCH\n(.*?)\n=======\n(.*?)\n?>>>>>>> REPLACE", re.S)


class EditError(ValueError):
    pass


# ---------------------------------------------------------------- reply handling

def parse_reply(text):
    """Return (description, [(search, replace), ...]) from a model reply."""
    m = re.search(r"^DESCRIPTION:\s*(.+)$", text, re.M)
    if not m:
        raise EditError("missing 'DESCRIPTION:' line")
    edits = [(s, r) for s, r in BLOCK.findall(text)]
    if not edits:
        raise EditError("no SEARCH/REPLACE block found")
    return m.group(1).strip(), edits


def apply_edits(source, edits):
    """Apply each edit to source; each SEARCH must occur exactly once."""
    out = source
    for i, (search, replace) in enumerate(edits, 1):
        n = out.count(search)
        if n != 1:
            raise EditError(f"block {i}: SEARCH text found {n} times (must be exactly once)")
        out = out.replace(search, replace, 1)
    if out == source:
        raise EditError("the edits change nothing")
    try:
        ast.parse(out)
    except SyntaxError as e:
        raise EditError(f"result does not parse: {e.msg} at line {e.lineno}")
    for line in REQUIRED_LINES:
        if line not in out:
            raise EditError(f"the seed lines must stay (missing {line!r})")
    return out


# ---------------------------------------------------------------- model providers

def _post(url, body, headers, timeout=600, tries=4):
    data = json.dumps(body).encode()
    for attempt in range(tries):
        req = urllib.request.Request(url, data=data, method="POST",
                                     headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < tries - 1:
                time.sleep(20 * (attempt + 1))
                continue
            raise RuntimeError(f"{url} -> HTTP {e.code}: {e.read()[:300]!r}") from None


def ask(provider, model, system, prompt):
    if provider == "colab":
        from google.colab import ai  # only inside a notebook opened in the Colab UI
        return ai.generate_text(system + "\n\n" + prompt, model_name=model)
    if provider == "gemini":
        key = os.environ["GEMINI_API_KEY"]
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        body = {"system_instruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}]}
        data = _post(url, body, {"x-goog-api-key": key})
        return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"])
    if provider == "openai":
        key = os.environ["OPENAI_API_KEY"]
        data = _post("https://api.openai.com/v1/responses",
                     {"model": model, "instructions": system, "input": prompt},
                     {"Authorization": f"Bearer {key}"})
        return "".join(c.get("text", "") for o in data.get("output", []) if o.get("type") == "message"
                       for c in o.get("content", []) if c.get("type") == "output_text")
    raise ValueError(f"unknown provider {provider!r}")


# ---------------------------------------------------------------- git, runs, history

def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def head():
    return git("rev-parse", "--short=7", "HEAD")


def run_seeds(seeds, desc, agent):
    print(f"  training on seeds {seeds} (~6-8 min per seed)...", flush=True)
    subprocess.run([sys.executable, "ar/run.py", "--seeds", seeds, "--desc", desc, "--agent", agent])


def judge(cand, ref, results, platform):
    groups = decide.read_groups(results, platform)
    sigma = decide.pooled_sigma(groups)
    return decide.verdict(groups.get(ref, []), groups.get(cand, []), sigma), sigma, groups


def load_history():
    if not os.path.exists(HISTORY):
        return []
    with open(HISTORY) as f:
        return [json.loads(line) for line in f if line.strip()]


def build_prompt(source, train_file, history, sigma, best_mean):
    lines = [f"Training file: {train_file}"]
    if sigma is not None and best_mean is not None:
        lines.append(f"Current best mean val_bpb: {best_mean:.6f}. Run-to-run noise (sigma): {sigma:.6f}; "
                     f"a 3-seed change needs a gain above about {2 * sigma * (2 / 3) ** 0.5:.4f} to be kept.")
    if history:
        lines.append("\nAlready tried (most recent last):")
        for h in history[-40:]:
            gain = "" if h.get("gain") is None else f" gain={h['gain']:+.4f}"
            lines.append(f"- [{h['verdict']}{gain}] {h['description']}")
    lines.append(f"\nCurrent {train_file}:\n```python\n{source}\n```")
    return "\n".join(lines)


def save(dest):
    if not dest:
        return
    os.makedirs(dest, exist_ok=True)
    for f in ("results.tsv", HISTORY):
        if os.path.exists(f):
            subprocess.run(["cp", f, dest])
    with open(os.path.join(dest, "kept_changes.patch"), "w") as f:
        f.write(git("log", "-p", "--reverse", "--format=%n=== %h %s", "agent-start..HEAD"))


# ---------------------------------------------------------------- the loop

def baseline(results="results.tsv", agent="none"):
    """Run the current code on 5 seeds if it has fewer than 3 successful runs."""
    platform = os.environ["AR_PLATFORM"]
    groups = decide.read_groups(results, platform) if os.path.exists(results) else {}
    if len(groups.get(head(), [])) >= decide.MIN_REF_RUNS:
        print(f"baseline already measured for {head()} on {platform}")
    else:
        run_seeds(BASELINE_SEEDS, "baseline", agent)
    subprocess.run([sys.executable, "ar/decide.py", "--noise", "--results", results])


def loop(provider="colab", model=None, experiments=10, hours=4.0, results="results.tsv", save_dir=None):
    model = model or DEFAULT_MODELS[provider]
    agent = f"{provider}:{model}"
    train_file = os.environ.get("AR_TRAIN_FILE", "train.py")
    platform = os.environ["AR_PLATFORM"]
    deadline = time.time() + hours * 3600
    subprocess.run(["git", "tag", "-f", "agent-start"], capture_output=True)
    best = head()

    for i in range(1, experiments + 1):
        if time.time() > deadline:
            print(f"time budget of {hours} h reached: stopping")
            break
        groups = decide.read_groups(results, platform)
        sigma = decide.pooled_sigma(groups)
        if sigma is None or len(groups.get(best, [])) < decide.MIN_REF_RUNS:
            raise SystemExit(f"AR: {best} has no baseline yet: run baseline() first")
        best_vals = groups[best]
        best_mean = sum(best_vals) / len(best_vals)
        with open(train_file) as f:
            source = f.read()

        print(f"\n=== experiment {i}/{experiments}: asking {agent}", flush=True)
        prompt = build_prompt(source, train_file, load_history(), sigma, best_mean)
        new_source, desc, error = None, "", ""
        for _ in range(3):
            try:
                reply = ask(provider, model, SYSTEM, prompt + error)
            except Exception as e:  # network, quota, proxy: wait and try again
                print(f"  model call failed ({type(e).__name__}: {str(e)[:200]}); retrying in 30 s", flush=True)
                time.sleep(30)
                continue
            try:
                desc, edits = parse_reply(reply)
                new_source = apply_edits(source, edits)
                break
            except EditError as e:
                print(f"  reply rejected ({e}); asking again", flush=True)
                error = f"\n\nYour previous reply was rejected: {e}. Reply again in the exact format."
        if new_source is None:
            print("  no usable change after 3 replies: skipping this experiment")
            continue

        print(f"  idea: {desc}", flush=True)
        with open(train_file, "w") as f:
            f.write(new_source)
        subprocess.run(["git", "commit", "-q", "-am", desc], check=True)
        cand = head()

        run_seeds("42", desc, agent)
        v, sigma, _ = judge(cand, best, results, platform)
        if v.action == "confirm":
            print(f"  looks better by {v.gain:.4f}: confirming on 2 more seeds", flush=True)
            run_seeds(CONFIRM_SEEDS, desc, agent)
            v, sigma, _ = judge(cand, best, results, platform)

        if v.action == "keep":
            print(f"  KEEP {cand}: gain {v.gain:.4f} > threshold {v.threshold:.4f}", flush=True)
            best = cand
        else:
            print(f"  DISCARD {cand}: {v.reason}", flush=True)
            subprocess.run(["git", "reset", "-q", "--hard", best], check=True)
        os.makedirs(os.path.dirname(HISTORY), exist_ok=True)
        with open(HISTORY, "a") as f:
            f.write(json.dumps({"commit": cand, "description": desc, "verdict": v.action,
                                "gain": None if math.isnan(v.gain) else round(v.gain, 6),
                                "agent": agent, "platform": platform}) + "\n")
        save(save_dir)

    summary()


def summary():
    hist = load_history()
    kept = [h for h in hist if h["verdict"] == "keep"]
    print(f"\n{len(hist)} experiments, {len(kept)} kept")
    for h in kept:
        print(f"  {h['commit']}  gain {h['gain']:+.4f}  {h['description']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--provider", default="gemini", choices=sorted(DEFAULT_MODELS))
    p.add_argument("--model")
    p.add_argument("--experiments", type=int, default=10)
    p.add_argument("--hours", type=float, default=4.0)
    p.add_argument("--save-dir")
    a = p.parse_args()
    baseline()
    loop(a.provider, a.model, a.experiments, a.hours, save_dir=a.save_dir)
