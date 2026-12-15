"""Tests for ar/agent.py: reply parsing, edit checks, and the keep/discard loop on a temp git repo."""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ar"))

import agent  # noqa: E402

SRC = '''import os
SEED = int(os.environ.get("AR_SEED", "42"))
LR = 0.04
print(f"seed:             {SEED}")
'''


def reply(desc, search, replace):
    return f"DESCRIPTION: {desc}\n<<<<<<< SEARCH\n{search}\n=======\n{replace}\n>>>>>>> REPLACE\n"


class Reply(unittest.TestCase):
    def test_parse_and_apply(self):
        desc, edits = agent.parse_reply("Sure.\n" + reply("raise LR", "LR = 0.04", "LR = 0.05"))
        self.assertEqual(desc, "raise LR")
        self.assertIn("LR = 0.05", agent.apply_edits(SRC, edits))

    def test_missing_description(self):
        with self.assertRaises(agent.EditError):
            agent.parse_reply("<<<<<<< SEARCH\nLR = 0.04\n=======\nLR = 1\n>>>>>>> REPLACE")

    def test_search_not_found(self):
        with self.assertRaisesRegex(agent.EditError, "0 times"):
            agent.apply_edits(SRC, [("LR = 9", "LR = 1")])

    def test_search_twice(self):
        with self.assertRaisesRegex(agent.EditError, "2 times"):
            agent.apply_edits(SRC + "LR = 0.04\n", [("LR = 0.04", "LR = 1")])

    def test_syntax_error_rejected(self):
        with self.assertRaisesRegex(agent.EditError, "does not parse"):
            agent.apply_edits(SRC, [("LR = 0.04", "LR = (0.05")])

    def test_seed_lines_must_stay(self):
        with self.assertRaisesRegex(agent.EditError, "seed lines"):
            agent.apply_edits(SRC, [('SEED = int(os.environ.get("AR_SEED", "42"))', "SEED = 0")])

    def test_no_change_rejected(self):
        with self.assertRaisesRegex(agent.EditError, "nothing"):
            agent.apply_edits(SRC, [("LR = 0.04", "LR = 0.04")])

    def test_prompt_carries_history_and_noise(self):
        hist = [{"verdict": "discard", "gain": -0.01, "description": "try GELU"}]
        p = agent.build_prompt(SRC, "train.py", hist, 0.0078, 1.25)
        self.assertIn("[discard gain=-0.0100] try GELU", p)
        self.assertIn("0.007800", p)
        self.assertIn("LR = 0.04", p)


class Loop(unittest.TestCase):
    """Two experiments on a throwaway repo: a clear gain is kept, a loss is discarded."""

    def setUp(self):
        self.old = os.getcwd()
        self.tmp = tempfile.TemporaryDirectory()
        os.chdir(self.tmp.name)
        g = lambda *a: subprocess.run(["git", *a], check=True, capture_output=True)  # noqa: E731
        g("init", "-q")
        g("config", "user.email", "t@t")
        g("config", "user.name", "t")
        with open("train.py", "w") as f:
            f.write(SRC)
        g("add", "train.py")
        g("commit", "-q", "-m", "base")
        base = agent.head()
        with open("results.tsv", "w") as f:
            f.write("commit\tseed\tval_bpb\tmemory_gb\tnum_steps\tstatus\tplatform\tagent\tdescription\n")
            for seed, v in zip(range(42, 47), (1.250, 1.260, 1.255, 1.252, 1.258)):
                f.write(f"{base}\t{seed}\t{v}\t1\t300\tok\tp\tnone\tbaseline\n")
        os.environ["AR_PLATFORM"] = "p"
        self.saved = agent.ask, agent.run_seeds

    def tearDown(self):
        agent.ask, agent.run_seeds = self.saved
        os.chdir(self.old)
        self.tmp.cleanup()

    def test_keep_then_discard(self):
        replies = iter([reply("raise LR", "LR = 0.04", "LR = 0.05"),
                        reply("raise LR more", "LR = 0.05", "LR = 0.06")])
        val = {"raise LR": 1.200, "raise LR more": 1.300}
        agent.ask = lambda *a: next(replies)

        def fake_runs(seeds, desc, who):
            with open("results.tsv", "a") as f:
                for s in seeds.split(","):
                    f.write(f"{agent.head()}\t{s}\t{val[desc]}\t1\t300\tok\tp\t{who}\t{desc}\n")
        agent.run_seeds = fake_runs

        with redirect_stdout(io.StringIO()):
            agent.loop(provider="gemini", model="m", experiments=2, hours=1)

        with open("train.py") as f:
            self.assertIn("LR = 0.05", f.read())
        with open(agent.HISTORY) as f:
            hist = [json.loads(line) for line in f]
        self.assertEqual([h["verdict"] for h in hist], ["keep", "discard"])
        self.assertEqual(agent.git("log", "-1", "--format=%s"), "raise LR")


if __name__ == "__main__":
    unittest.main()
