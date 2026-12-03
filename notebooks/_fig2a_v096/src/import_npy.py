#!/usr/bin/env python3
"""Evaluate one existing score matrix on the frozen Ind GO22 v096 protein/GO axes."""
import argparse
import csv
import gzip
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def open_text(path):
    return (gzip.open if Path(path).suffix == ".gz" else open)(
        path, "rt", encoding="utf-8-sig", newline=""
    )


def canonical_go(value):
    match = re.fullmatch(r"GO[:_](\d{7})", value, re.I)
    if not match:
        raise ValueError(f"Invalid GO ID: {value!r} (map ontology aliases explicitly)")
    return "GO:" + match[1]


def read_ids(path, kind, column=None):
    if path.suffix == ".npy":
        if column:
            raise ValueError("A TSV column selector cannot be used with an NPY ID array")
        ids = np.load(path, allow_pickle=False)
        if ids.ndim != 1 or ids.dtype.kind not in "SU":
            raise ValueError(f"{path}: expected a one-dimensional string ID array")
        values = [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in ids]
    else:
        with open_text(path) as stream:
            if column:
                reader = csv.DictReader(stream, delimiter="\t")
                if column not in (reader.fieldnames or []):
                    raise ValueError(f"{path}: no TSV column {column!r}")
                values = [row[column] for row in reader]
            else:
                values = [line.rstrip("\r\n") for line in stream]
    ids = []
    for value in values:
        value = (value or "").strip()
        if not value or any(c in value for c in "\t\r\n"):
            raise ValueError(f"{path}: empty or ambiguous {kind} ID. For TSV, select an ID column.")
        ids.append(canonical_go(value) if kind == "go" else value)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"{path}: empty or duplicate {kind} axis")
    return ids


def numbers(path, *, labels=False):
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    if not isinstance(arr, np.ndarray) or arr.ndim != 2 or arr.dtype.kind not in (
        "biuf" if labels else "iuf"
    ):
        raise ValueError(f"{path}: expected a numeric, two-dimensional .npy matrix")
    return arr


def checked_reference(folder, table, task):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("task"), manifest.get("cohort"), manifest.get("label_field")) != (
        task, "ind_test", "prop_annotations"
    ):
        raise ValueError(f"{folder}: reference task/cohort/label_field mismatch")
    for filename in ("labels.npy", "protein_ids.txt", "go_ids.txt"):
        if sha256(folder / filename) != manifest["hashes"].get(filename):
            raise ValueError(f"{folder / filename}: frozen reference hash mismatch")
    proteins = read_ids(folder / "protein_ids.txt", "protein")
    terms = read_ids(folder / "go_ids.txt", "go")
    gold = numbers(folder / "labels.npy", labels=True)
    if gold.shape != (len(proteins), len(terms)):
        raise ValueError(f"Canonical gold {gold.shape} differs from its ID axes")
    with open_text(table) as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        records = [r for r in reader if r["task"].lower() == task
                   and r.get("protocol", "full_fixed") == "full_fixed"
                   and r.get("cohort", "ind_test") == "ind_test"]
    records.sort(key=lambda r: int(r["go_idx"]))
    if ([int(r["go_idx"]) for r in records] != list(range(len(terms)))
            or [canonical_go(r["go_id"]) for r in records] != terms):
        raise ValueError("Frozen GO IDs or indices differ from the full handoff table")
    counts = np.asarray([int(r["train_core_count"]) for r in records], dtype=np.int64)
    expected = np.asarray([int(r["test_positive_count"]) for r in records], dtype=np.int64)
    if np.any(counts < 0):
        raise ValueError("Negative training support in reference GO table")
    for start in range(0, len(terms), 128):
        part = slice(start, start + 128)
        y = gold[:, part]
        if (np.any((y != 0) & (y != 1))
                or not np.array_equal(y.sum(axis=0, dtype=np.int64), expected[part])):
            raise ValueError("Canonical labels must be binary and match every handoff GO count")
    return manifest, proteins, terms, gold, counts, expected


def validate_scores(scores, probability):
    rows = max(1, (8 << 20) // (scores.shape[1] * scores.dtype.itemsize))
    for start in range(0, scores.shape[0], rows):
        block = scores[start:start + rows]
        if not np.isfinite(block).all():
            raise ValueError("Scores contain NaN or infinity")
        if probability and (block.min() < 0 or block.max() > 1):
            raise ValueError("Probability scores must lie in [0,1]")


def term_ap(labels, scores):
    """Native v096 AP in percent. All tied scores enter the ranking together."""
    order = np.argsort(scores, kind="stable")[::-1]
    sorted_scores = scores[order]
    ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(order) - 1]
    positives = np.cumsum(labels[order], dtype=np.int64)[ends]
    gains = np.diff(np.r_[0, positives])
    return float(100 * np.sum(gains * (positives / (ends + 1))) / positives[-1])


def write_table(path, fields, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def evaluate(args):
    if not args.method.strip() or args.method.strip() != args.method or any(
        c in args.method for c in "\t\r\n"
    ):
        raise ValueError("Expected a nonempty, single-line method name")
    if args.out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.out_dir}")
    if args.missing_go == "zero" and args.score_kind != "probability":
        raise ValueError("Zero fill is defined only for probability exports")

    manifest, proteins, terms, labels, counts, positives = checked_reference(
        args.reference_dir, args.reference_go_table, args.task
    )
    source_proteins = read_ids(args.protein_ids, "protein", args.protein_column)
    source_terms = read_ids(args.go_ids, "go", args.go_column)
    source_rows = {p: i for i, p in enumerate(source_proteins)}
    source_cols = {g: j for j, g in enumerate(source_terms)}
    missing_proteins = set(proteins).difference(source_rows)
    extra_proteins = set(source_rows).difference(proteins)
    if missing_proteins or extra_proteins:
        raise ValueError(f"Protein cohort differs: missing={len(missing_proteins)}, "
                         f"extra={len(extra_proteins)}. Confirm split/IDs first.")
    row_order = np.array([source_rows[p] for p in proteins])
    col_order = np.array([source_cols.get(g, -1) for g in terms])
    missing = [g for j, g in enumerate(terms) if col_order[j] < 0]
    extra = sorted(set(source_terms).difference(terms))
    if np.all(col_order < 0):
        raise ValueError("The score export has no GO in common with the requested branch")
    if (missing and args.missing_go == "error") or (extra and args.extra_go == "error"):
        raise ValueError(f"GO coverage differs: missing={len(missing)}, extra={len(extra)}; "
                         "review task/ontology and declare an explicit coverage policy")
    scores = numbers(args.scores)
    native_gold = numbers(args.prediction_labels, labels=True) if args.prediction_labels else None
    if args.score_layout == "go-protein":
        scores = scores.T
        if native_gold is not None:
            native_gold = native_gold.T
    if scores.shape != (len(source_proteins), len(source_terms)):
        raise ValueError(f"Score shape {scores.shape} conflicts with the supplied axes")
    if native_gold is not None and native_gold.shape != scores.shape:
        raise ValueError("Prediction-side labels must have the score matrix layout and shape")
    validate_scores(scores, args.score_kind == "probability")

    positive_indices = np.flatnonzero(positives > 0)
    ap = np.full(len(terms), np.nan)
    for start in range(0, len(terms), 128):
        indices = np.arange(start, min(start + 128, len(terms)))
        covered = indices[col_order[indices] >= 0]
        if native_gold is not None and len(covered):
            source_y = native_gold[np.ix_(row_order, col_order[covered])]
            if not np.array_equal(source_y, labels[:, covered]):
                raise ValueError(f"Prediction-side gold differs from frozen labels on covered GO "
                                 f"within reference columns {indices[0]}–{indices[-1]}")
        eligible = covered[positives[covered] > 0]
        aligned = scores[np.ix_(row_order, col_order[eligible])]
        y = labels[:, eligible]
        for j, go_index in enumerate(eligible):
            ap[go_index] = term_ap(y[:, j], aligned[:, j])
    # A missing GO under the declared policy receives a constant zero score;
    # all proteins tie, so its AP equals prevalence (it is not set to 0% AP).
    zero_filled = (col_order < 0) & (positives > 0)
    ap[zero_filled] = 100.0 * positives[zero_filled] / len(proteins)
    prefix = dict(protocol="full_fixed", cohort="ind_test", task=args.task, method=args.method)
    per_go = [dict(**prefix, go_idx=int(j), go_id=terms[j], train_core_count=int(counts[j]),
                   test_positive_count=int(positives[j]), ap_pct=float(ap[j]),
                   go_in_prediction_axis=int(col_order[j] >= 0)) for j in positive_indices]

    bins = (("all", 0, None), ("zero", 0, 0), ("rare_le5", 1, 5), ("rare", 1, 9),
            ("medium", 10, 99), ("high", 100, 999), ("very_high", 1000, None))
    summary = []
    for group, lo, hi in bins:
        eligible = (positives > 0) & (counts >= lo)
        if hi is not None:
            eligible &= counts <= hi
        values = ap[eligible]
        summary.append(dict(**prefix, group=group, n_proteins=len(proteins), n_positive_go=len(values),
                            n_native_positive_go=int(np.count_nonzero(eligible & (col_order >= 0))),
                            macro_ap_pct=float(values.mean()) if len(values) else "",
                            median_per_go_ap_pct=float(np.median(values)) if len(values) else ""))
    paths = dict(scores=args.scores, protein_ids=args.protein_ids, go_ids=args.go_ids,
                 reference_go_table=args.reference_go_table,
                 reference_manifest=args.reference_dir / "manifest.json")
    if args.prediction_labels:
        paths["prediction_labels"] = args.prediction_labels
    provenance = dict(
        **prefix, source_run=args.source_run, label_field=manifest["label_field"],
        score_kind=args.score_kind, score_layout=args.score_layout, protein_column=args.protein_column,
        go_column=args.go_column, n_proteins=len(proteins), n_go_fixed=len(terms),
        n_go_source=len(source_terms), n_positive_go=len(per_go),
        missing_go_policy=args.missing_go, extra_go_policy=args.extra_go,
        missing_go=missing, extra_go=extra, n_zero_filled_positive_go=int(sum(zero_filled)),
        prediction_gold_checked_on_covered_go=native_gold is not None,
        reference_hashes=manifest["hashes"],
        inputs={name: {"path": str(path.resolve()), "sha256": sha256(path)}
                for name, path in paths.items()}
    )
    args.out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out_dir.parent) as tmp:
        stage = Path(tmp) / "evaluated"
        stage.mkdir()
        write_table(stage / "per_go.tsv", [*prefix, "go_idx", "go_id", "train_core_count",
                    "test_positive_count", "ap_pct", "go_in_prediction_axis"], per_go)
        write_table(stage / "summary.tsv", list(summary[0]), summary)
        (stage / "provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False)
                                               + "\n", encoding="utf-8")
        stage.rename(args.out_dir)
    print(f"{args.task} / {args.method}: {len(per_go)} positive GO, {sum(zero_filled)} "
          f"zero-filled positive GO. Wrote {args.out_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=["mf", "bp", "cc"])
    parser.add_argument("--method", required=True, help="Method label, e.g. DeepGOZero or ProGO-PSL")
    parser.add_argument("--scores", type=Path, required=True, help="Saved numeric score matrix (.npy)")
    parser.add_argument("--protein-ids", type=Path, required=True, help="Prediction row IDs in actual matrix order")
    parser.add_argument("--go-ids", type=Path, required=True, help="Prediction GO IDs in actual matrix order")
    parser.add_argument("--protein-column", help="Column for a headered prediction protein-ID TSV")
    parser.add_argument("--go-column", help="Column for a headered prediction GO-ID TSV")
    parser.add_argument("--prediction-labels", type=Path, help="Optional method-side binary truth NPY; "
                        "must exactly match independent gold on every covered canonical pair")
    parser.add_argument("--score-kind", choices=["probability", "logit", "ranking"], required=True,
                        help="Higher means more likely; tied values are evaluated together")
    parser.add_argument("--score-layout", choices=["protein-go", "go-protein"], default="protein-go")
    parser.add_argument("--missing-go", choices=["error", "zero"], default="error",
                        help="Only declare 'zero' if unsupported GO should receive zero probability")
    parser.add_argument("--extra-go", choices=["error", "drop"], default="error",
                        help="Only declare 'drop' for documented GO outside the frozen axis")
    parser.add_argument("--reference-dir", type=Path, required=True, help="Frozen task reference from export_reference.py")
    parser.add_argument("--reference-go-table", type=Path, required=True,
                        help="Bundled data/reference_go.tsv.gz or handoff results/per_go_full_paired.tsv.gz")
    parser.add_argument("--source-run", help="Prediction checkpoint/run ID and relevant output stage")
    parser.add_argument("--out-dir", type=Path, required=True, help="New directory for per_go.tsv, summary.tsv, provenance.json")
    args = parser.parse_args()
    try:
        evaluate(args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{Path(sys.argv[0]).name}: {error}\n")


if __name__ == "__main__":
    main()
