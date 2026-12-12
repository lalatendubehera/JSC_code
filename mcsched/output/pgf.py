# created by Dr. Lalatendu Behera
"""pgfplots figure code in the style of the paper's Section 8 figures.

Every function returns a complete LaTeX ``figure`` (or ``figure*``)
environment that can be pasted into sn-article.tex; it only needs the
packages already loaded there (tikz, pgfplots, adjustbox, subcaption).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

Series = Dict[str, List[Tuple[float, float]]]

STYLE = {
    "EVD": "color=blue, mark=*",
    "MC-Flex": "color=red, mark=square*",
    "EDF-AD": "color=orange, mark=triangle*",
    "EDF-VD": "color=green!60!black, mark=diamond*",
    "EDF-AD-E": "color=violet, mark=o",
    "Ekberg-Yi": "color=violet, mark=pentagon*",
}
_FALLBACK = ["color=blue", "color=red", "color=orange", "color=green!60!black",
             "color=violet", "color=brown", "color=gray", "color=cyan", "color=magenta"]


def _fmt(v: float) -> str:
    return f"{v:.4g}"


def _coords(pts: Sequence[Tuple[float, float]]) -> str:
    return " ".join(f"({_fmt(x)},{_fmt(y)})" for x, y in pts)


def axis(series: Series, xlabel: str, ylabel: str, xtick: Optional[Sequence] = None,
         ymin=0, ymax=None, xmin=None, xmax=None, legend_pos: str = "south west",
         extra: str = "") -> str:
    if legend_pos.startswith("at="):
        lp = f"legend style={{at={{{legend_pos[3:]}}},anchor=west,font=\\scriptsize}}"
    else:
        lp = f"legend pos={legend_pos},legend style={{font=\\scriptsize}}"
    opts = [f"xlabel={{{xlabel}}}", f"ylabel={{{ylabel}}}", lp,
            "grid=major", "grid style={draw=black!10}"]
    for k, v in (("ymin", ymin), ("ymax", ymax), ("xmin", xmin), ("xmax", xmax)):
        if v is not None:
            opts.append(f"{k}={_fmt(v)}")
    if xtick is not None:
        opts.append("xtick={" + ",".join(_fmt(x) for x in xtick) + "}")
    if extra:
        opts.append(extra)
    lines = ["\\begin{tikzpicture}", "  \\begin{axis}[", "    " + ",\n    ".join(opts), "  ]"]
    names = list(series)
    for i, name in enumerate(names):
        st = STYLE.get(name, _FALLBACK[i % len(_FALLBACK)])
        lines.append(f"    \\addplot+[{st}] coordinates {{{_coords(series[name])}}};")
    lines.append("    \\legend{" + ",".join("{" + n + "}" for n in names) + "}")
    lines += ["  \\end{axis}", "\\end{tikzpicture}"]
    return "\n".join(lines)


def figure(series: Series, caption: str, label: str, width: str = "0.6\\linewidth",
           **axis_kw) -> str:
    return "\n".join([
        "\\begin{figure}[!htbp]",
        "\\centering",
        f"\\begin{{adjustbox}}{{width={width}}}",
        axis(series, **axis_kw),
        "\\end{adjustbox}",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\end{figure}",
    ])


def subfigures(panels: List[Tuple[str, Series]], caption: str, label: str,
               per_row: int = 3, **axis_kw) -> str:
    w = {2: "0.45", 3: "0.31", 4: "0.24"}.get(per_row, "0.31")
    out = ["\\begin{figure*}[!htbp]", "\\centering"]
    for i, panel in enumerate(panels):
        sub, series = panel[0], panel[1]
        kw = {**axis_kw, **(panel[2] if len(panel) > 2 else {})}
        out += [f"\\begin{{subfigure}}[b]{{{w}\\textwidth}}",
                "\\begin{adjustbox}{width=\\linewidth}",
                axis(series, **kw),
                "\\end{adjustbox}",
                f"\\caption{{{sub}}}",
                f"\\label{{{label}:{i}}}",
                "\\end{subfigure}"]
        out.append("\\hfill" if (i + 1) % per_row else "\\\\[2mm]")
    out += [f"\\caption{{{caption}}}", f"\\label{{{label}}}", "\\end{figure*}"]
    return "\n".join(out)


def table(header: Sequence[str], rows: Sequence[Sequence], caption: str, label: str,
          align: Optional[str] = None) -> str:
    align = align or ("l" + "c" * (len(header) - 1))
    body = [" & ".join(str(c) for c in header) + " \\\\", "\\midrule"]
    def cell(c):
        c = str(c)
        return "{" + c + "}" if c.startswith("[") else c
    body += [" & ".join(cell(c) for c in r) + " \\\\" for r in rows]
    return "\n".join(["\\begin{table}[!htbp]", "\\centering",
                      f"\\caption{{{caption}}}", f"\\label{{{label}}}",
                      f"\\begin{{tabular}}{{{align}}}", "\\toprule", *body,
                      "\\botrule", "\\end{tabular}", "\\end{table}"])
