"""Chapter 4, extra example (not printed in the chapter): the leakage-safe cut, validation windows and
training rows of one dataset.

Run from the chapter folder in any Chapter 4 environment:
    .venv-ft-core/bin/python chapter_listings/leakage_safe_cut.py D3
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ch04_finetune.bridge import connect, load_config  # noqa: E402

roots = connect(ROOT)                                     # also puts Chapter 3's code on the path
from ch03_zeroshot.data import load_frame, load_manifest  # noqa: E402
from ch04_finetune.protocol import assert_no_leakage, make_protocol  # noqa: E402

dataset = sys.argv[1] if len(sys.argv) > 1 else "D1"
frame, manifest = load_frame(roots.ch3, dataset), load_manifest(roots.ch3, dataset)
prot = make_protocol(frame, manifest, load_config(ROOT))  # cut = first day of the earliest test window
assert_no_leakage(prot, frame, manifest)                  # raises if training or validation touch a test target
for k, v in prot.summary(frame).items():
    print(f"{k:22s} {v}")
