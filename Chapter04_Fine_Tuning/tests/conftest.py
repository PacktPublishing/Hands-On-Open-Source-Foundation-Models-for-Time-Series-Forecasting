import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ch04_finetune.bridge import connect  # noqa: E402

ROOTS = connect(ROOT)   # finds Chapter 3, checks its data and makes its code importable
