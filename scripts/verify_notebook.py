#!/usr/bin/env python3
"""Re-execute a notebook from scratch and compare its outputs with the committed version.

    python scripts/verify_notebook.py appendix/analysis.ipynb [--timeout 3600] [--keep]

The committed notebook is never modified: it is executed into a temporary copy, and every
code cell's text output (printed text and table/text representations) is compared with the
committed output after light normalisation (whitespace, memory addresses, timings).
Figures cannot be compared byte for byte across library versions, so the report only checks
that each cell still produces the same NUMBER of figures; inspect figures by eye.

A Markdown report is written to verification/<notebook>.md with one row per code cell:
identical / differs (with both versions shown) / error.
"""
import argparse
import difflib
import re
import sys
import tempfile
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def text_of(cell) -> str:
    parts = []
    for o in cell.get("outputs", []):
        if o.output_type == "stream":
            if parts and isinstance(parts[-1], tuple):      # consecutive print() chunks belong together
                parts[-1] = (parts[-1][0] + o.text,)
            else:
                parts.append((o.text,))
        elif o.output_type in ("execute_result", "display_data"):
            d = o.get("data", {})
            if "text/plain" in d and "image/png" not in d:
                parts.append(d["text/plain"])
        elif o.output_type == "error":
            parts.append(f"ERROR {o.ename}: {o.evalue}")
    s = "\n".join(p[0] if isinstance(p, tuple) else p for p in parts)
    s = re.sub(r"0x[0-9a-f]+", "0x…", s)
    # absolute paths differ between machines: keep only the part from the repo folder down
    s = re.sub(r"(?:[A-Za-z]:\\|/)[^\n]*?[\\/](?=(?:data|models|figures|src)[\\/])", "<repo>/", s)
    s = s.replace("\\", "/")                       # object addresses
    s = re.sub(r"<Figure size [^>]*>", "<Figure>", s)
    s = re.sub(r"[ \t]+\n", "\n", s)
    return s.strip()


def n_images(cell) -> int:
    return sum("image/png" in o.get("data", {}) for o in cell.get("outputs", []))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("notebook")
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--keep", action="store_true", help="also save the re-executed copy next to the report")
    ap.add_argument("--compare", help="skip execution and compare with this already re-executed copy")
    args = ap.parse_args()
    path = (ROOT / args.notebook).resolve()
    committed = nbformat.read(path, 4)
    t0 = time.time()
    if args.compare:
        fresh = nbformat.read(ROOT / args.compare, 4)
    else:
        fresh = nbformat.read(path, 4)
        with tempfile.TemporaryDirectory():
            NotebookClient(fresh, timeout=args.timeout, kernel_name="python3",
                           resources={"metadata": {"path": str(path.parent)}}, allow_errors=True).execute()
    secs = time.time() - t0

    rows, details = [], []
    n_same = n_diff = n_err = 0
    code_idx = 0
    for i, (a, b) in enumerate(zip(committed.cells, fresh.cells)):
        if a.cell_type != "code":
            continue
        code_idx += 1
        ta, tb = text_of(a), text_of(b)
        ia, ib = n_images(a), n_images(b)
        if tb.startswith("ERROR") or "\nERROR " in tb:
            status = "error"; n_err += 1
        elif ta == tb and ia == ib:
            status = "identical"; n_same += 1
        else:
            status = "differs"; n_diff += 1
        first = a.source.strip().splitlines()[0][:70] if a.source.strip() else ""
        rows.append(f"| {i} | {status} | {ia} → {ib} | `{first}` |")
        if status != "identical":
            diff = "\n".join(difflib.unified_diff(ta.splitlines(), tb.splitlines(), "committed", "re-run", lineterm="", n=1))
            details.append(f"### Cell {i}: {status}\n\n```diff\n{diff[:6000]}\n```\n")

    out = ROOT / "verification"
    out.mkdir(exist_ok=True)
    rep = out / f"{path.stem}.md"
    rep.write_text(
        f"# Re-execution check: `{path.name}`\n\n"
        + (f"Compared with the re-executed copy `{args.compare}`. " if args.compare else f"Re-executed from raw data in {secs:.0f} s. ") +
        f"Code cells: {code_idx}. "
        f"**Identical: {n_same}; differ: {n_diff}; errors: {n_err}.**\n\n"
        "Text outputs are compared exactly after normalising whitespace and memory addresses. "
        "Figures are compared by count only (column 3: committed → re-run); check them by eye.\n\n"
        "| cell | status | figures | first line of code |\n|---|---|---|---|\n" + "\n".join(rows) + "\n\n"
        + ("## Differences\n\n" + "\n".join(details) if details else "No differences.\n"))
    if args.keep and not args.compare:
        nbformat.write(fresh, out / f"{path.stem}.rerun.ipynb")
    print(f"{path.name}: identical {n_same}, differs {n_diff}, errors {n_err} ({secs:.0f} s) -> {rep.relative_to(ROOT)}")
    sys.exit(1 if n_err else 0)


if __name__ == "__main__":
    main()
