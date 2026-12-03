"""Rebuild Fig. 2a input tables from the LATENCE v096 v004 handoff archive."""

import argparse
import csv
import gzip
import hashlib
import io
import math
import statistics
import tempfile
from pathlib import Path
from zipfile import ZipFile


TASKS = ("mf", "bp", "cc")
MAIN_METHODS = ("LATENCE", "InterLabelGO_preprop", "ENGINE", "MZSGO")
COSMOS_PROTOCOLS = ("cosmos_fewshot_all_candidates", "cosmos_fewshot_exclude_direct")
REGISTRY = ("task", "go_idx", "go_id", "train_core_count", "test_positive_count")
EVIDENCE = {
    "full_v096_1129": "evidence/v096_latence_engine_interlabelgo_metrics_results.zip",
    "cosmos_fewshot_1130": "evidence/v096_cosmos_fewshot_metrics_results_with_fmax.zip",
}
KEY = ("protocol", "task", "method")
ORIGIN = ("model_step", "eval_reference_step", "source_id", "source_member")
SUMMARY_FIELDS = KEY + (
    "group", "n_proteins", "n_go", "n_positive_go", "n_positive_pairs",
    "n_candidate_pairs", "macro_ap_pct", "median_ap_pct", "metric_status",
) + ORIGIN
TERM_FIELDS = KEY + REGISTRY[1:] + ("ap_pct", "candidate_pairs") + ORIGIN


def read_tsv(archive, member):
    data = archive.read(member)
    if member.endswith(".gz"):
        data = gzip.decompress(data)
    return list(csv.DictReader(io.StringIO(data.decode("utf-8")), delimiter="\t"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(x, y):
    return math.isclose(float(x), float(y), rel_tol=1e-10, abs_tol=1e-9)


def keep(row, fields):
    return {f: row[f] for f in fields}


def write_rows(path, fields, rows):
    # Stable gzip timestamps make reproductions byte-for-byte comparable.
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields, delimiter="\t", lineterminator="\n",
                            extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    data = buffer.getvalue().encode("utf-8")
    path.write_bytes(gzip.compress(data, mtime=0) if path.suffix == ".gz" else data)


def read_registry(handoff):
    canonical = read_tsv(handoff, "results/per_go_full_paired.tsv.gz")
    index = {}
    seen_ids = set()
    for row in canonical:
        key = (row["task"], row["go_idx"])
        go_key = (row["task"], row["go_id"])
        require(row["cohort"] == "ind_test" and row["protocol"] == "full_fixed" and
                key not in index and go_key not in seen_ids, f"Unexpected registry row {key}")
        index[key] = row
        seen_ids.add(go_key)
    for task in TASKS:
        indices = [int(i) for t, i in index if t == task]
        require(indices == list(range(len(indices))) and indices, f"Unordered GO axis for {task}")
    return canonical, index


def read_summaries(handoff):
    groups = {}
    for row in read_tsv(handoff, "results/metrics_long.tsv"):
        protocol, task, method = (row[f] for f in KEY)
        if row["cohort"] != "ind_test" or row["metric"] != "macro_ap_pct":
            continue
        if row["group"] not in ("all", "rare_le5"):
            continue
        if not (protocol == "full_fixed" and method in MAIN_METHODS or
                protocol in COSMOS_PROTOCOLS and method in ("LATENCE", "COSMOS")):
            continue
        k = (protocol, task, method, row["group"])
        require(k not in groups, f"Duplicate scalar {k}")
        groups[k] = {**row, "macro_ap_pct": row["value"], "median_ap_pct": "NA"}
    expected = {(p, t, m, g) for p in ("full_fixed", *COSMOS_PROTOCOLS) for t in TASKS
                for m in (MAIN_METHODS if p == "full_fixed" else ("LATENCE", "COSMOS"))
                for g in ("all", "rare_le5")}
    require(set(groups) == expected, "Missing or unexpected scalar report")
    return groups


def from_native(native, summary, axis):
    """Read the actual native per-term report, including unscorable registry rows."""
    task = summary["task"]
    method = summary["method"]
    protocol = summary["protocol"]
    main = protocol == "full_fixed"
    n_proteins = int(summary["n_proteins"])
    member = summary["source_member"].replace("_metrics.tsv", "_per_go_ap.tsv")
    require(member != summary["source_member"], f"Missing per-GO source for {method}")
    column = ({"LATENCE": "ap_nbs_final", "InterLabelGO_preprop": "ap", "ENGINE": "ap"}[method]
              if main else {"LATENCE": "NBS_final_ap_pct", "COSMOS": "COSMOS_ap_pct"}[method])
    paired_col = {"LATENCE": "latence_ap_pct", "InterLabelGO_preprop": "interlabel_ap_pct",
                  "ENGINE": "engine_ap_pct"}
    selected = []
    terms = set()
    for r in read_tsv(native, member):
        if not main and protocol != "cosmos_fewshot_" + r["protocol"]:
            continue
        go_key = (task, r["go_idx"])
        ref = axis[go_key]
        require(r["task"] == task and r["go_id"] == ref["go_id"] and
                r["train_core_count"] == ref["train_core_count"] and go_key not in terms,
                f"GO identity mismatch: {member} {go_key}")
        terms.add(go_key)
        positives = int(r["test_positive_count" if main else "positive_pairs"])
        candidates = n_proteins if main else int(r["candidate_pairs"])
        require(0 <= positives <= candidates <= n_proteins, f"Invalid denominator: {member}")
        if main:
            require(positives == int(ref["test_positive_count"]), f"Truth mismatch: {go_key}")
        ap = r[column]
        if positives:
            value = float(ap)
            require(-1e-10 <= value <= 100 + 1e-10, f"Invalid AP: {member} {go_key}")
            # Native COSMOS tables contain four floating-point overshoots < 3e-14.
            if value < 0 or value > 100:
                ap = str(min(100.0, max(0.0, value)))
            if main:
                require(close(ref[paired_col[method]], ap), f"Paired AP mismatch: {go_key}")
        else:
            require(ap in ("", "NA"), f"Unexpected AP without positives: {member} {go_key}")
        selected.append({**keep(summary, KEY + ORIGIN), **keep(r, REGISTRY[1:4]),
                         "source_member": member, "test_positive_count": positives,
                         "ap_pct": ap, "candidate_pairs": candidates})
    return selected


def crosscheck(summary, rows):
    group = summary["group"]
    selected = rows if group == "all" else [r for r in rows if 1 <= int(r["train_core_count"]) <= 5]
    positive = [r for r in selected if r["test_positive_count"] > 0]
    n = (len(selected), len(positive), sum(r["test_positive_count"] for r in positive),
         sum(r["candidate_pairs"] for r in selected))
    expected = tuple(int(summary[f]) for f in ("n_go", "n_positive_go", "n_positive_pairs",
                                               "n_candidate_pairs"))
    label = tuple(summary[f] for f in KEY) + (group,)
    require(n == expected, f"Denominators mismatch for {label}: {n} vs {expected}")
    ap = [float(r["ap_pct"]) for r in positive]
    require(ap and close(statistics.mean(ap), summary["macro_ap_pct"]),
            f"Macro-AP mismatch for {label}")
    summary["median_ap_pct"] = statistics.median(ap)


def prepare(handoff_path, out):
    with ZipFile(handoff_path) as handoff:
        registry, axis = read_registry(handoff)
        summaries = read_summaries(handoff)
        hashes = {r["source_id"]: r["sha256"]
                  for r in read_tsv(handoff, "results/metric_sources.tsv")}
        per_go = []
        for source_id, filename in EVIDENCE.items():
            raw = handoff.read(filename)
            require(hashlib.sha256(raw).hexdigest() == hashes[source_id],
                    f"Archived evidence hash mismatch: {filename}")
            with ZipFile(io.BytesIO(raw)) as native:
                for key, summary in summaries.items():
                    protocol, task, method, group = key
                    if summary["source_id"] != source_id or group != "all":
                        continue
                    rows = from_native(native, summary, axis)
                    for g in ("all", "rare_le5"):
                        subgroup = summaries[protocol, task, method, g]
                        require(subgroup["metric_status"] == "verified_file",
                                f"Unexpected source status for {key}")
                        crosscheck(subgroup, rows)
                    per_go.extend(r for r in rows if r["test_positive_count"] > 0)
        for task in TASKS:
            for g in ("all", "rare_le5"):
                main = summaries["full_fixed", task, "LATENCE", g]
                mzsgo = summaries["full_fixed", task, "MZSGO", g]
                require(mzsgo["metric_status"] == "reported_log" and
                        mzsgo["source_id"] == "mzsgo_server_log", "Unexpected MZSGO status")
                for f in ("n_go", "n_positive_go", "n_positive_pairs", "n_candidate_pairs",
                          "n_proteins"):
                    require(main[f] == mzsgo[f], f"MZSGO denominator mismatch: {task}/{g}/{f}")
        require(all(r["method"] == "MZSGO" or r["median_ap_pct"] != "NA"
                    for r in summaries.values()), "Missing verified distribution")

    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        write_rows(stage / "per_go.tsv.gz", TERM_FIELDS, per_go)
        write_rows(stage / "summary.tsv", SUMMARY_FIELDS, summaries.values())
        write_rows(stage / "reference_go.tsv.gz", REGISTRY, registry)
        for path in stage.iterdir():
            path.replace(out / path.name)
    print(f"{len(per_go):,} positive method–GO rows, {len(summaries)} Macro-AP groups, "
          f"{len(registry):,} reference columns -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", type=Path, required=True, help="v004 code/experiments handoff ZIP")
    parser.add_argument("--out", type=Path, default=Path("data"), help="Output directory (default: data)")
    args = parser.parse_args()
    prepare(args.handoff, args.out)
