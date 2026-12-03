"""Run one Fig. 2a combination with the shared v096 comparison and rendering code."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

SHARED = Path(__file__).resolve().parent


def run_group(location, cases, include_imports):
    group_dir = Path(location).resolve().parent
    parser = argparse.ArgumentParser(description=f"Render {group_dir.name} with the v096 per-GO evaluator outputs.")
    parser.add_argument("--data", type=Path, default=SHARED / "data")
    parser.add_argument("--out", type=Path, default=group_dir / "outputs")
    parser.add_argument("--formats", choices=("svg","pdf","png"), nargs="+", default=["svg","pdf","png"])
    parser.add_argument("--methods", nargs="+", help="Optional method IDs in display order")
    if include_imports:
        parser.add_argument("--imports", type=Path, help="Root containing validated per_go.tsv files (default: shared imports/, when present)")
        parser.add_argument("--extra-per-go", type=Path, action="append", default=[])
    args = parser.parse_args()
    plot = SHARED / "src" / "plot_fig2a.py"
    if not plot.is_file():
        parser.exit(2, f"Missing {plot}. Extract LATENCE_v096_Fig2a_notebooks_full.zip into the project root.\n")
    for filename in ("per_go.tsv.gz", "summary.tsv"):
        if not (args.data / filename).is_file():
            parser.error(f"Missing plotting input: {args.data / filename}")
    cmd = [sys.executable, str(plot), "--data", str(args.data), "--out", str(args.out),
           "--formats", *args.formats]
    if args.methods:
        cmd.extend(["--methods", *args.methods])
    if include_imports:
        imports = args.imports
        if imports is None and (SHARED / "imports").is_dir():
            imports = SHARED / "imports"
        if imports is not None:
            cmd.extend(["--imports", str(imports)])
        for path in args.extra_per_go:
            cmd.extend(["--extra-per-go", str(path)])
    for protocol, group in cases:
        subprocess.run([*cmd, "--protocol", protocol, "--group", group], check=True)
