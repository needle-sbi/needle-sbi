"""Render the TikZ figures of the LaTeX document as SVG files for the Sphinx pages.

    python make_diagrams.py            # writes ../diagrams/pseudo_model/*.svg

The figures are taken from the section sources, so the web pages and the PDF show the same
diagrams. Needs ``pdflatex`` (with the ``standalone`` class) and ``pdftocairo``.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
OUTPUT = HERE.parent / "diagrams" / "pseudo_model"

# name of the SVG -> (section file, index of the tikzpicture in that file)
FIGURES = {
    "dag_inversion": ("design.tex", 0),
    "stages": ("design.tex", 1),
    "task_hierarchy": ("design.tex", 2),
    "execution_methods": ("design.tex", 3),
    "three_body_dag": ("walkthrough.tex", 0),
    "weight_samples": ("uncertainty.tex", 0),
}

TEMPLATE = r"""\documentclass[border=4pt]{standalone}
%s
\begin{document}
%s
\end{document}
"""


def preamble() -> str:
    """Packages, colours and macros of the main document that the figures rely on."""
    main = (HERE / "pseudo_model.tex").read_text()
    wanted = (
        r"\usepackage[T1]",
        r"\usepackage{lmodern}",
        r"\usepackage[scaled",
        r"\usepackage{amsmath",
        r"\usepackage{xcolor}",
    )
    lines = [line for line in main.splitlines() if line.startswith(wanted)]
    lines += [
        line
        for line in main.splitlines()
        if line.startswith((r"\usepackage{tikz}", r"\usetikzlibrary", r"\definecolor"))
    ]
    lines += [r"\newcommand{\code}[1]{\texttt{#1}}", r"\newcommand{\needle}{\textsc{needle}}"]
    return "\n".join(lines)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    header = preamble()
    for name, (section, index) in FIGURES.items():
        source = (HERE / "sections" / section).read_text()
        picture = re.findall(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", source, flags=re.DOTALL)[index]
        with tempfile.TemporaryDirectory() as work:
            (Path(work) / "figure.tex").write_text(TEMPLATE % (header, picture))
            subprocess.run(
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "figure.tex"],
                cwd=work,
                check=True,
                capture_output=True,
            )
            subprocess.run(["pdftocairo", "-svg", "figure.pdf", str(OUTPUT / f"{name}.svg")], cwd=work, check=True)
        print(OUTPUT / f"{name}.svg")


if __name__ == "__main__":
    main()
