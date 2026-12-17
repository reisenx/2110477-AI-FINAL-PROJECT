"""Render slide formulas as transparent PNGs (real LaTeX via latex + dvipng).

Writes <name>.png (dark text on a transparent background, for light slides)
to ../slide/figures/formulas/. Needs a LaTeX install with latex and dvipng on PATH.
"""

import subprocess
import tempfile
from pathlib import Path

from PIL import Image

OUT = Path(__file__).resolve().parent.parent / "slide" / "figures" / "formulas"
FONT = 28  # pt, relative to the 12pt LaTeX base
DPI = 600
PAD = 0.05
RES = round(DPI * FONT / 12)

THEMES = {
    "dark": {"tx": "222222", "hl": "1B6B3A"},
}

NL = chr(92) * 2
SMALL = r"{\fontsize{8.5}{10}\selectfont %s}"


def small(s):
    return SMALL % s


def wrap(*lines, gap="6pt"):
    """Stack centered lines in a tabular."""
    return r"\begin{tabular}{c}" + (NL + "[" + gap + "]").join(lines) + r"\end{tabular}"


def txt(s):
    return r"\text{" + s + "}"


def frac(a, b):
    return r"\frac{" + a + "}{" + b + "}"


def diff_frac(what, den=None, neg=False):
    top = txt(f"my {what}") + "-" + txt(f"their {what}")
    if den is None:
        bottom = txt(f"my {what}") + "+" + txt(f"their {what}")
    else:
        bottom = den
    return ("-" if neg else "") + frac(top, bottom)


def fname(n):
    return r"f_{\text{" + n + "}}"


def feat(n, rhs):
    return fname(n) + " = " + rhs


F_PIECES = ("pieces", diff_frac("discs"))
F_MOB = ("mobility", diff_frac("legal moves"))
F_COR = ("corners", diff_frac("corners", "4"))
F_XC = ("xc", diff_frac("X/C squares", "12", neg=True))
F_EDGE = ("edges", diff_frac("edge discs", "24"))


def build(theme_name):
    def hl(s):
        return r"{\color{hl}" + s + "}"

    f = {}
    f["eval_sum"] = wrap(
        r"$\displaystyle \text{score}(\text{board}) = \sum_{i=1}^{5} "
        + hl("w_i")
        + r"\, f_i(\text{board})$"
    )
    terms = [
        ("1", "pieces"),
        ("6", "mobility"),
        ("30", "corners"),
        ("10", "xc"),
        ("4", "edges"),
    ]
    f["eval_weights"] = wrap(
        r"$\text{score} = "
        + " + ".join(hl(w) + r"\cdot " + fname(n) for w, n in terms)
        + "$"
    )
    f["f_pieces"] = wrap(r"$\displaystyle " + feat(*F_PIECES) + "$")
    f["f_mobility"] = wrap(r"$\displaystyle " + feat(*F_MOB) + "$")
    f["f_corners"] = wrap(r"$\displaystyle " + feat(*F_COR) + "$")
    f["f_xc"] = wrap(
        r"$\displaystyle " + feat(*F_XC) + "$",
        small(r"(only squares next to an empty corner)"),
    )
    f["f_edges"] = wrap(
        r"$\displaystyle " + feat(*F_EDGE) + "$",
        small(r"(24 edge squares, corners excluded)"),
    )
    rows = [F_PIECES, F_MOB, F_COR, F_XC, F_EDGE]
    body = (NL + "[14pt] ").join(fname(n) + " &= " + rhs for n, rhs in rows)
    f["features_all"] = wrap(
        r"$\displaystyle \begin{aligned}" + body + r"\end{aligned}$"
    )
    f["terminal"] = wrap(
        r"$\displaystyle \text{score (game over)} = \begin{cases}"
        r"+1{,}000{,}000 + \text{disc difference} & \text{(win)}" + NL + "[4pt]"
        r"-1{,}000{,}000 - |\text{disc difference}| & \text{(loss)}" + NL + "[4pt]"
        r"0 & \text{(draw)}\end{cases}$"
    )
    f["ucb1"] = wrap(
        r"$\displaystyle \text{UCB1}(\text{move}) = "
        r"\underbrace{\frac{w}{n}}_{\text{exploit}} + "
        r"\underbrace{c\,\sqrt{\frac{\ln N}{n}}}_{\text{explore}}$",
        small(
            r"$w$ = wins, $n$ = visits of this move, $N$ = visits of the parent, "
            r"$c = \sqrt{2} \approx 1.414$"
        ),
        gap="10pt",
    )
    f["alphabeta_prune"] = wrap(
        r"\textbf{MIN} node: stop when value $\le \alpha$",
        r"\textbf{MAX} node: stop when value $\ge \beta$",
        small(
            r"$\alpha$ = best score MAX is already guaranteed, "
            r"$\beta$ = best score MIN is already guaranteed"
        ),
    )
    return f


def render(name, body, theme_name):
    th = THEMES[theme_name]
    tex = (
        r"\documentclass[12pt]{article}"
        r"\usepackage{amsmath}\usepackage{amssymb}\usepackage{xcolor}"
        rf"\definecolor{{tx}}{{HTML}}{{{th['tx']}}}"
        rf"\definecolor{{hl}}{{HTML}}{{{th['hl']}}}"
        r"\pagestyle{empty}\begin{document}"
        r"\color{tx}" + body + r"\end{document}"
    )
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "f.tex").write_text(tex, encoding="utf-8")
        run = {"cwd": tmp, "capture_output": True}
        subprocess.run(
            ["latex", "-interaction=nonstopmode", "f.tex"], check=True, **run
        )
        cmd = ["dvipng", "-T", "tight", "-bg", "Transparent", "-D", str(RES)]
        subprocess.run([*cmd, "-o", "f.png", "f.dvi"], check=True, **run)
        img = Image.open(tmp / "f.png").convert("RGBA")
        pad = round(PAD * DPI)
        size = (img.width + 2 * pad, img.height + 2 * pad)
        out = Image.new("RGBA", size, (0, 0, 0, 0))
        out.alpha_composite(img, (pad, pad))
        out.save(OUT / f"{name}.png", dpi=(DPI, DPI))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for theme in THEMES:
        for name, body in build(theme).items():
            render(name, body, theme)
            print("wrote", f"{name}.png")


if __name__ == "__main__":
    main()
