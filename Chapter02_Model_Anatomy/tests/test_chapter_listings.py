"""The code listings printed in Chapter 2 must print what the book shows. No model or network required.

chapter_listings/trace_tokens.py loads the Chronos-T5-Small checkpoint, so it is checked only when
CH2_TEST_CHECKPOINT=1 is set in an environment with chronos-forecasting.
"""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = importlib.util.find_spec("torch") is not None

BOOK_OUTPUT = {
    "causal_attention.py": ["torch.Size([1, 6, 16])", "True",
                            "tensor([0.1800, 0.2500, 0.5700, 0.0000, 0.0000, 0.0000])"],
    "pinball_loss.py": ["tensor(0.1500)"],
    "path_dependence.py": ["82 [ 9.682  9.906 10.077]", "67 [ 9.682  9.906 10.077]"],
    "trace_tokens.py": ["torch.Size([1, 128]) torch.Size([1, 129]) 10.159092903137207", "[2170, 1]"],
}


def run(name):
    result = subprocess.run([sys.executable, f"chapter_listings/{name}"], cwd=ROOT, check=True,
                            capture_output=True, text=True)
    return [line.rstrip() for line in result.stdout.splitlines() if line.strip()]


class ListingsPrintWhatTheBookShows(unittest.TestCase):
    def test_path_dependence(self):
        self.assertEqual(run("path_dependence.py"), BOOK_OUTPUT["path_dependence.py"])

    @unittest.skipUnless(HAS_TORCH, "needs torch (env-core)")
    def test_causal_attention(self):
        self.assertEqual(run("causal_attention.py"), BOOK_OUTPUT["causal_attention.py"])

    @unittest.skipUnless(HAS_TORCH, "needs torch (env-core)")
    def test_pinball_loss(self):
        self.assertEqual(run("pinball_loss.py"), BOOK_OUTPUT["pinball_loss.py"])

    @unittest.skipUnless(os.environ.get("CH2_TEST_CHECKPOINT") == "1", "set CH2_TEST_CHECKPOINT=1 to load Chronos")
    def test_trace_tokens(self):
        self.assertEqual(run("trace_tokens.py"), BOOK_OUTPUT["trace_tokens.py"])


if __name__ == "__main__":
    unittest.main()
