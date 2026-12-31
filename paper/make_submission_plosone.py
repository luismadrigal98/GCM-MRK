#!/usr/bin/env python3
"""Build the PLOS ONE submission files in paper/submission_plosone/.

PLOS ONE takes a manuscript PDF without figures, each figure as a TIFF, and
supporting files with their own names, and asks for a single .tex source once a
paper is accepted.  This script makes all of them from the working sources:

    manuscript.pdf               upload as the manuscript
    Fig1.tif ... FigN.tif        upload as figures (300 dpi, RGB, LZW)
    S1_Appendix.pdf, S1_Data.zip upload as supporting information
    cover_letter.pdf             upload as the cover letter (if the .tex exists)
    manuscript.tex               flattened source, for the acceptance stage
    reading_copy_with_figures.pdf  for the authors; not for upload
    MANIFEST.txt

Run from anywhere, after the analyses:

    python3 paper/make_submission_plosone.py

It stops if a generated value is missing, if LaTeX reports an error or an
undefined reference, or if the limits PLOS ONE states are exceeded.  It warns
while any passage is still marked \\confirm{...} for the authors.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageOps

import make_submission as M     # shared flattening helpers

PAPER = Path(__file__).resolve().parent
OUT = PAPER / "submission_plosone"
WRAPPER = "gcmrk_paper_plosone"
PARTS = ("gcmrk_macros", "gcmrk_abstract", "gcmrk_body", "gcmrk_si_captions")
DPI = 300


def run(cmd, cwd):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True,
                          errors="replace")


def latex(name: str, cwd: Path, bibtex: bool = False) -> None:
    """Compile and stop on any error or unresolved reference."""
    tex = ["pdflatex", "-interaction=nonstopmode", f"{name}.tex"]
    run(tex, cwd)
    if bibtex:
        run(["bibtex", name], cwd)
        run(tex, cwd)
    run(tex, cwd)
    run(tex, cwd)
    log = (cwd / f"{name}.log").read_text(errors="replace")
    bad = [ln for ln in log.splitlines()
           if ln.startswith("!") or "undefined" in ln.lower()]
    if bad:
        raise RuntimeError(f"{name} did not compile cleanly:\n" + "\n".join(bad[:8]))


def flatten() -> str:
    text = M.read(f"{WRAPPER}.tex")
    for part in PARTS:
        marker = "\\input{%s}" % part
        if marker not in text:
            raise RuntimeError(f"{marker} not found in {WRAPPER}.tex")
        text = text.replace(marker, M.read(part + ".tex").rstrip())
    text, _ = M.inline_macro_files(text)
    text, _ = M.inline_tables(text)
    bare = "\n".join(re.sub(r"(?<!\\)%.*$", "", ln) for ln in text.splitlines())
    left = re.findall(r"results/[^}\s]+", bare)
    if left:
        raise RuntimeError(f"unresolved results references: {sorted(set(left))}")
    return text


def write_tiff(pdf: Path, dst: Path) -> tuple[int, int, float]:
    """Rasterize one figure to PLOS's TIFF specification."""
    with tempfile.TemporaryDirectory() as tmp:
        run(["pdftoppm", "-r", str(DPI), "-png", "-singlefile", str(pdf.resolve()),
             f"{tmp}/f"], PAPER)
        im = Image.open(f"{tmp}/f.png").convert("RGB")
    # crop to the drawing, then put back a 2-pt white border
    box = ImageOps.invert(im).getbbox()
    im = ImageOps.expand(im.crop(box), border=round(2 * DPI / 72), fill="white")
    im.save(dst, format="TIFF", compression="tiff_lzw", dpi=(DPI, DPI))
    w, h = im.size
    mb = dst.stat().st_size / 1e6
    if not 789 <= w <= 2250 or h > 2625 or mb > 10:
        raise RuntimeError(f"{dst.name}: {w}x{h} px, {mb:.1f} MB is outside PLOS limits")
    return w, h, mb


def detex_words(text: str) -> int:
    text = re.sub(r"(?<!\\)%.*", "", text)
    text = re.sub(r"\\[a-zA-Z]+\*?(\{\})?", " x ", text)
    return len(re.findall(r"[A-Za-z0-9][\w.\-/]*", re.sub(r"[{}$~\\]", " ", text)))


def build() -> None:
    OUT.mkdir(exist_ok=True)
    flat = flatten()

    # 1. manuscript PDF (from the flattened source, so the two cannot differ)
    latex(WRAPPER, PAPER, bibtex=True)
    bbl = M.read(f"{WRAPPER}.bbl").rstrip()
    flat = flat.replace("\\bibliography{references}", bbl)
    order = [src for src, _ in M.renumber_figures(flat)]
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        (t / "manuscript.tex").write_text(flat)
        latex("manuscript", t)
        shutil.copyfile(t / "manuscript.pdf", OUT / "manuscript.pdf")
        (OUT / "manuscript.tex").write_text(flat)
        # a copy for the authors, with the figures in place
        (t / "figures").mkdir()
        for f in order:
            shutil.copyfile(PAPER / "figures" / f, t / "figures" / f)
        (t / "reading.tex").write_text(flat.replace("\\showfigsfalse", "\\showfigstrue"))
        latex("reading", t)
        shutil.copyfile(t / "reading.pdf", OUT / "reading_copy_with_figures.pdf")

    # 2. figures
    lines = ["Figures, in order of first citation:", ""]
    for i, src in enumerate(order, 1):
        w, h, mb = write_tiff(PAPER / "figures" / src, OUT / f"Fig{i}.tif")
        lines.append(f"  Fig{i}.tif{'' if i > 9 else ' '}  {w} x {h} px  {mb:4.1f} MB  "
                     f"(figures/{src})")
    for old in OUT.glob("Fig*.tif"):         # this script's own earlier output
        if int(re.search(r"\d+", old.name).group()) > len(order):
            old.unlink()

    # 3. supporting information and cover letter
    latex("gcmrk_s1_appendix", PAPER)
    shutil.copyfile(PAPER / "gcmrk_s1_appendix.pdf", OUT / "S1_Appendix.pdf")
    zip_src = PAPER / "results" / "S1_Data.zip"
    if not zip_src.exists():
        raise M.MissingResult("results/S1_Data.zip is missing; run "
                              "experiments/export_s1_data.py")
    shutil.copyfile(zip_src, OUT / "S1_Data.zip")
    if (PAPER / "cover_letter_plosone.tex").exists():
        latex("cover_letter_plosone", PAPER)
        shutil.copyfile(PAPER / "cover_letter_plosone.pdf", OUT / "cover_letter.pdf")

    # 4. checks against the journal's stated limits
    n_abs = detex_words(M.read("gcmrk_abstract.tex"))
    if n_abs > 300:
        raise RuntimeError(f"abstract is {n_abs} words; PLOS ONE allows 300")
    labels = re.findall(r"\\label\{(fig:\w+)\}", flat)
    cited = list(dict.fromkeys(re.findall(r"\\ref\{(fig:\w+)\}", flat)))
    if cited != labels:
        raise RuntimeError(f"figures are not cited in order: {cited} vs {labels}")
    tl = re.findall(r"\\label\{(tab:\w+)\}", flat)
    tc = list(dict.fromkeys(re.findall(r"\\ref\{(tab:\w+)\}", flat)))
    if tc != tl:
        raise RuntimeError(f"tables are not cited in order: {tc} vs {tl}")
    letter = PAPER / "cover_letter_plosone.tex"
    to_check = flat + (letter.read_text() if letter.exists() else "")
    open_items = len(re.findall(
        r"\\confirm\{", re.sub(r"\\(new|provide)command\{\\confirm\}.*", "", to_check)))

    lines += ["", "Upload as the manuscript:  manuscript.pdf",
              "Supporting information:    S1_Appendix.pdf, S1_Data.zip",
              "Cover letter:              cover_letter.pdf",
              "",
              "Keep for later:            manuscript.tex (PLOS asks for it at acceptance)",
              "Do not upload:             reading_copy_with_figures.pdf",
              "", f"Abstract: {n_abs} words (limit 300).", ""]
    if open_items:
        lines += [f"NOT READY: {open_items} passage(s) still marked for author "
                  "confirmation (highlighted in the PDF).", ""]
    (OUT / "MANIFEST.txt").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    try:
        build()
    except (M.MissingResult, RuntimeError) as exc:
        sys.exit(f"error: {exc}")
