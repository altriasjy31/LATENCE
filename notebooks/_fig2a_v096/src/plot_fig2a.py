#!/usr/bin/env python3
"""Plot term-wise AP from the frozen v096 comparisons and compatible new exports."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("mf", "bp", "cc")
PROTOCOLS = {
    "full_fixed": "Ind GO22  ·  Fixed GO vocabulary",
    "cosmos_fewshot_all_candidates": "COSMOS few-shot  ·  All mapped candidates",
    "cosmos_fewshot_exclude_direct": "COSMOS few-shot  ·  Direct context edges excluded",
}
GROUPS = {"all": "All evaluable GO terms", "rare_le5": "Training core support 1–5"}
LABELS = {
    "LATENCE": "LATENCE",
    "InterLabelGO_preprop": "InterLabelGO (pre-prop)",
    "ENGINE": "ENGINE",
    "MZSGO": "MZSGO",
    "DeepGOZero": "DeepGOZero",
    "DeepGO-SE": "DeepGO-SE",
    "DPFunc": "DPFunc",
    "ProGO-PSL": "ProGO-PSL",
    "COSMOS": "COSMOS",
}
COLORS = {
    "LATENCE": "#257772", "ENGINE": "#728BA4", "InterLabelGO_preprop": "#A384B1",
    "COSMOS": "#9B813B", "MZSGO": "#A46C48", "DeepGOZero": "#577EB5",
    "DeepGO-SE": "#728F60", "DPFunc": "#AE7587", "ProGO-PSL": "#9A865F",
}
KEY = ["protocol", "task", "method"]
GO_AXIS = ["go_id", "train_core_count", "test_positive_count"]
PER_GO = KEY + GO_AXIS + ["ap_pct"]


def read_per_go(path):
    frame = pd.read_csv(path, sep="\t", keep_default_na=False)
    for field, expected in (("cohort", "ind_test"), ("label_field", "prop_annotations")):
        if field in frame and not frame[field].eq(expected).all():
            raise ValueError(f"{path}: unexpected {field} for this evaluation")
    frame = frame[PER_GO].copy()
    if frame.empty or frame.duplicated(KEY + ["go_id"]).any():
        raise ValueError(f"{path}: empty file or duplicate method/GO rows")
    if not frame["task"].isin(TASKS).all() or not frame["protocol"].isin(PROTOCOLS).all():
        raise ValueError(f"{path}: unknown task or candidate protocol")
    for col in ("train_core_count", "test_positive_count", "ap_pct"):
        frame[col] = pd.to_numeric(frame[col], errors="raise")
    if (frame.method.str.strip().eq("").any() or frame.go_id.str.strip().eq("").any()
            or not np.isfinite(frame["ap_pct"]).all() or not frame["ap_pct"].between(0, 100).all()):
        raise ValueError(f"{path}: missing ID/method or AP outside 0–100")
    for col, lower in (("train_core_count", 0), ("test_positive_count", 1)):
        numbers = frame[col].to_numpy(dtype=float)
        if not (np.isfinite(numbers) & (numbers >= lower) & (numbers == np.floor(numbers))).all():
            raise ValueError(f"{path}: invalid {col} for a positive-only per-GO table")
    return frame


def select_group(frame, group):
    if group == "rare_le5":
        return frame[frame.train_core_count.between(1, 5)]
    return frame


def load_data(data_dir, extra_paths):
    base = read_per_go(data_dir / "per_go.tsv.gz")
    summary = pd.read_csv(data_dir / "summary.tsv", sep="\t")
    if summary.duplicated(KEY + ["group"]).any():
        raise ValueError("Duplicated archive summary key")
    origins = {tuple(key): "archived_per_go" for key in base[KEY].itertuples(index=False, name=None)}
    portions = [base]
    for path in dict.fromkeys(p.resolve() for p in extra_paths):
        frame = read_per_go(path)
        for key, sub in frame.groupby(KEY, sort=False):
            protocol, task, method = key
            if protocol != "full_fixed":
                raise ValueError(f"{path}: external imports require a full_fixed Ind GO22 table")
            ref = base[(base.protocol == protocol) & (base.task == task) & (base.method == "LATENCE")]
            try:
                pd.testing.assert_frame_equal(
                    sub[GO_AXIS].sort_values("go_id").reset_index(drop=True),
                    ref[GO_AXIS].sort_values("go_id").reset_index(drop=True),
                    check_dtype=False, check_exact=True,
                )
            except AssertionError as error:
                raise ValueError(f"{path}: eligible GO IDs or counts differ from {task} frozen reference") from error
            if key in origins:
                raise ValueError(f"{path}: a per-GO table for {task}/{method} was already loaded")
            origins[key] = str(path)
        portions.append(frame)
    return pd.concat(portions, ignore_index=True), summary, origins


def gather(per_go, summary, origins, protocol, group, requested):
    measured = select_group(per_go[per_go.protocol == protocol], group)
    summaries = summary[(summary.protocol == protocol) & (summary.group == group)]
    available = set(measured.method) | set(summaries.method)
    if requested:
        methods = [m for m in requested if m in available]
    else:
        methods = [m for m in LABELS if m in available] + sorted(available - LABELS.keys())
    if not methods:
        return [], {}, []
    observations = {}
    records = []
    for task in TASKS:
        ref = summaries[(summaries.task == task) & (summaries.method == "LATENCE")]
        if len(ref) != 1:
            raise ValueError(f"{protocol}/{task}/{group}: missing LATENCE reference denominator")
        for method in methods:
            key = (protocol, task, method)
            part = measured[(measured.task == task) & (measured.method == method)]
            row = summaries[(summaries.task == task) & (summaries.method == method)]
            values = part.ap_pct.to_numpy(dtype=float)
            n_go = int(ref.iloc[0].n_positive_go)
            n_proteins = int(ref.iloc[0].n_proteins)
            mean = median = np.nan
            if values.size:
                mean, median = float(np.mean(values)), float(np.median(values))
                if len(values) != n_go:
                    raise ValueError(f"{key}: expected {n_go} eligible GO terms, received {len(values)}")
                if not row.empty and not np.isclose(row.iloc[0].macro_ap_pct, mean, atol=1e-6, rtol=0):
                    raise ValueError(f"{key}: mean per-GO AP differs from archived {group} scalar")
                kind, source = "per_go", origins[key]
            elif not row.empty and pd.notna(row.iloc[0].macro_ap_pct):
                if int(row.iloc[0].n_positive_go) != n_go:
                    raise ValueError(f"{key}: reported denominator differs from paired reference")
                if row.iloc[0].metric_status != "reported_log":
                    raise ValueError(f"{key}: missing archived per-GO observations")
                mean = float(row.iloc[0].macro_ap_pct)
                kind, source = "mean_only", row.iloc[0].source_member
            else:
                kind, source = ("no_eligible_go" if n_go == 0 else "no_result"), ""
            observations[task, method] = values
            records.append(dict(protocol=protocol, group=group, task=task, method=method,
                                n_reference_proteins=n_proteins, n_reference_positive_go=n_go,
                                n_per_go_rows=len(values), macro_ap_pct=mean, median_ap_pct=median,
                                display=kind, source=source))
    return methods, observations, records


def draw_density(ax, values, y, color):
    # AP is bounded. Smooth a fine histogram with reflection at both endpoints.
    # Width is normalized separately per violin; point masses stay visible.
    if len(values) < 2 or np.ptp(values) < 1e-10:
        return
    edges = np.linspace(0, 100, 401)
    centers = (edges[:-1] + edges[1:]) / 2
    counts, _ = np.histogram(values, bins=edges)
    bw = max(0.5, 1.06 * np.std(values, ddof=1) * len(values) ** (-0.2))
    density = gaussian_filter1d(counts.astype(float), sigma=bw / (edges[1] - edges[0]), mode="reflect")
    # Clip the outline to the observed range so a thin tail cannot imply
    # observations beyond the largest or smallest AP in this group.
    low, high = float(np.min(values)), float(np.max(values))
    xs = np.r_[low, centers[(centers > low) & (centers < high)], high]
    density_at_x = np.interp(xs, centers, density)
    shape = 0.32 * density_at_x / density_at_x.max()
    ax.fill_between(xs, y - shape, y + shape, color=color, alpha=0.36, linewidth=0)
    ax.plot(xs, y - shape, color=color, linewidth=0.78)
    ax.plot(xs, y + shape, color=color, linewidth=0.78)


def render(out_dir, formats, protocol, group, methods, observations, records):
    result = pd.DataFrame(records)
    lookup = result.set_index(["task", "method"])
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{protocol}_{group}"
    fig, axes = plt.subplots(1, 3, sharex=True, sharey=True,
                             figsize=(10.2, 1.95 + 0.53 * len(methods)))
    fig.subplots_adjust(left=.18, right=.985, bottom=.22 if len(methods) < 6 else .16,
                        top=1 - .93/fig.get_figheight(), wspace=.12)
    fig.text(.028, 1-.22/fig.get_figheight(), PROTOCOLS[protocol], ha="left", va="top",
             fontsize=15, fontweight="bold", color="#213339")
    fig.text(.029, 1-.50/fig.get_figheight(), GROUPS[group], va="top", fontsize=9.5, color="#516268")
    for ax, task in zip(axes, TASKS):
        domain = lookup.xs(task, level="task")
        n_proteins, n_go = domain.iloc[0][["n_reference_proteins", "n_reference_positive_go"]]
        ax.set_title(f"{task.upper()}   ·   {int(n_proteins):,} proteins / {int(n_go):,} GO",
                     loc="left", fontsize=9.1, color="#213339", pad=6, fontweight="semibold")
        for y, method in enumerate(methods):
            row = domain.loc[method]
            color = COLORS.get(method, "#657887")
            if row.display == "per_go":
                draw_density(ax, observations[task, method], y, color)
                ax.vlines(row.median_ap_pct, y-.16, y+.16, linewidth=1.6, color="#24353B", zorder=3)
                ax.plot(row.macro_ap_pct, y, marker="D", markersize=4.8, markeredgewidth=.5,
                        markeredgecolor="white", markerfacecolor="#24353B", zorder=4)
            elif row.display == "mean_only":
                ax.plot(row.macro_ap_pct, y, marker="D", markersize=5.8, markeredgewidth=1.4,
                        markeredgecolor=color, markerfacecolor="white", zorder=4)
            else:
                ax.text(50, y, "No eligible GO" if row.display == "no_eligible_go" else "No result",
                        ha="center", va="center", fontsize=8, color="#68767A")
        ax.set_xlim(-2, 102)
        ax.set_ylim(len(methods)-.52, -.52)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_yticks(range(len(methods)), [LABELS.get(m, m) for m in methods], fontsize=9.1)
        ax.set_xlabel("Per-GO AP (%)", fontsize=9, labelpad=3)
        ax.grid(axis="x", color="#DEE4E5", lw=.65)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=0, labelcolor="#273B40", pad=4)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#B4C0C3")
    marker = dict(color="#24353B", linestyle="None")
    handles = [Line2D([], [], marker="D", markersize=5, **marker, label="Macro-AP (equal GO weights)"),
               Line2D([], [], marker="|", markersize=10, markeredgewidth=1.5, **marker, label="Median")]
    if (result.display == "mean_only").any():
        handles.append(Line2D([], [], marker="D", markersize=5.5, markerfacecolor="white",
                              **marker, label="Log-reported mean only"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.56, .005), ncol=len(handles),
               frameon=False, handlelength=1, columnspacing=2, fontsize=8)
    for fmt in formats:
        fig.savefig(out_dir / f"{name}.{fmt}", dpi=200, facecolor="white", bbox_inches="tight", pad_inches=.12)
    plt.close(fig)
    result.to_csv(out_dir / f"{name}.tsv", sep="\t", index=False, na_rep="NA", float_format="%.12g")
    print(f"{name}: {len(methods)} methods; {len(records)} displayed task/method entries")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT/"data", help="Prepared handoff tables")
    parser.add_argument("--imports", type=Path, default=None, help="Find imported */per_go.tsv recursively")
    parser.add_argument("--extra-per-go", type=Path, action="append", default=[], help="Additional positive-only TSV; repeatable")
    parser.add_argument("--protocol", choices=["all", *PROTOCOLS], default="full_fixed")
    parser.add_argument("--group", choices=[*GROUPS], default="all")
    parser.add_argument("--methods", nargs="+", help="Optional method IDs in requested display order")
    parser.add_argument("--formats", nargs="+", choices=["svg", "pdf", "png"], default=["svg","pdf","png"])
    parser.add_argument("--out", type=Path, default=ROOT/"figures")
    args = parser.parse_args()
    if args.imports and not args.imports.is_dir():
        parser.error(f"Missing --imports directory {args.imports}")
    extra = args.extra_per_go + (sorted(args.imports.rglob("per_go.tsv")) if args.imports else [])
    frame, summary, origins = load_data(args.data, extra)
    if args.methods:
        unknown = set(args.methods) - (set(frame.method) | set(summary.method))
        if unknown or len(set(args.methods)) != len(args.methods):
            parser.error(f"Unknown or duplicate method selection: {args.methods}")
    plt.rcParams.update({"font.family":"DejaVu Sans", "svg.fonttype":"none", "pdf.fonttype":42,
                         "axes.unicode_minus":False, "font.size":9})
    rendered = False
    for protocol in (PROTOCOLS if args.protocol == "all" else [args.protocol]):
        methods, observations, records = gather(frame, summary, origins, protocol, args.group, args.methods)
        if methods:
            render(args.out, args.formats, protocol, args.group, methods, observations, records)
            rendered = True
    if not rendered:
        parser.error("No results for the requested selection")


if __name__ == "__main__":
    main()
