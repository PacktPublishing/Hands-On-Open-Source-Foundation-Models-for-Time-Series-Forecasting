"""Formulas in the notebooks must render in every viewer (Colab, Jupyter, Cursor/VS Code, GitHub).

MathJax builds a tall square root, and the braces of \\underbrace and \\overbrace, from private-use glyphs of its
size fonts. Viewers that cannot draw those glyphs show empty boxes and a broken root, so the notebooks keep every
root short (sigma = \\sqrt{sigma^2}, \\sqrt{m}) and use no horizontal braces. They also avoid commands that KaTeX
knows but plain MathJax does not, such as \\thickspace, and calligraphic, blackboard and bold letters, which some
systems draw as empty boxes. A root inside a fraction is set in the smaller text style and stays short, so it is
allowed. The same rules as Chapter 3's tests/test_notebook_maths.py."""
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted(ROOT.glob("*.ipynb"))
TALL = ("\\frac", "\\dfrac", "\\tfrac", "\\sum", "\\prod", "\\int")
MISSING = ("\\thickspace", "\\medspace")   # KaTeX knows them, plain MathJax 2 and 3 do not
SPECIAL = ("\\mathcal", "\\mathbb", "\\mathfrak", "\\mathscr", "\\mathbf", "\\boldsymbol", "\\bm", "\\imath", "\\jmath")
_CODE = re.compile(r"```.*?```|`[^`\n]*`", re.S)
_MATH = re.compile(r"\$\$(.+?)\$\$|(?<![\\$])\$(?!\$)(.+?)(?<![\\])\$", re.S)


def _argument(tex, i):
    """End index of the TeX argument that starts at i (a {...} group or a single token)."""
    while i < len(tex) and tex[i] == " ":
        i += 1
    if i >= len(tex):
        return i
    if tex[i] == "{":
        depth = 0
        for j in range(i, len(tex)):
            depth += {"{": 1, "}": -1}.get(tex[j], 0)
            if depth == 0:
                return j + 1
        return len(tex)
    m = re.match(r"\\[A-Za-z]+|\\.|.", tex[i:], re.S)
    return i + len(m.group(0))


def problems(tex):
    out = []
    if "\\underbrace" in tex or "\\overbrace" in tex:
        out.append("horizontal brace")
    out += [f"{m} is not defined in MathJax" for m in MISSING if re.search(re.escape(m) + r"(?![A-Za-z])", tex)]
    out += [f"{m} needs a special font" for m in SPECIAL if re.search(re.escape(m) + r"(?![A-Za-z])", tex)]
    inside_frac = []
    for m in re.finditer(r"\\[dt]?frac(?![A-Za-z])", tex):
        a = _argument(tex, m.end())
        inside_frac.append((m.end(), _argument(tex, a)))
    for m in re.finditer(r"\\sqrt(?![A-Za-z])", tex):
        start = m.end()
        if tex[start:start + 1] == "[":
            start = tex.index("]", start) + 1
        arg = tex[start:_argument(tex, start)]
        if any(t in arg for t in TALL) and not any(a <= m.start() < b for a, b in inside_frac):
            out.append(f"tall root \\sqrt{arg[:60]}")
    if "\\\\" in tex:
        out.append("line break \\\\ (a Markdown-first viewer turns it into one backslash)")
    return out


def math_spans(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    for k, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "markdown":
            continue
        text = _CODE.sub(" ", "".join(cell["source"]))
        for m in _MATH.finditer(text):
            yield k, m.group(1) or m.group(2)


class NotebookMaths(unittest.TestCase):
    def test_checker_flags_what_breaks(self):
        self.assertTrue(problems(r"\sigma = \sqrt{\frac{1}{n}\sum_{t=1}^{n}(x_t-\mu)^2}"))
        self.assertTrue(problems(r"H = \underbrace{a + b}_{c}"))
        self.assertTrue(problems(r"a \thickspace b"))
        self.assertTrue(problems(r"\mathbb E[x]") and problems(r"\tilde{\imath}_t"))
        self.assertFalse(problems(r"\operatorname{rms}(h) = \sqrt{m}, \qquad m = \frac{1}{d}\sum_{i=1}^{d} h_i^2"))
        self.assertFalse(problems(r"h = \frac{W_2 v + W_s v}{\sqrt{2}}"))

    def test_formulas_need_no_assembled_glyphs(self):
        for path in NOTEBOOKS:
            with self.subTest(notebook=path.name):
                bad = [(cell, p) for cell, tex in math_spans(path) for p in problems(tex)]
                self.assertEqual(bad, [])


if __name__ == "__main__":
    unittest.main()
