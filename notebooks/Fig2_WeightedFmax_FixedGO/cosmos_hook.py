"""Weighted Fmax on the two frozen COSMOS few-shot conditional candidate sets."""
import hashlib
from pathlib import Path

import numpy as np
from scipy.special import logit

from . import eval_common as common


def si100_logit_anchors(logits):
    """Preserve exactly the calls at sigmoid(logit) >= each si100 threshold."""
    thresholds, _ = common.threshold_grid("si100")
    values = np.asarray(logits)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("COSMOS requires the finite, two-dimensional native logit matrix")
    # logit(1) is +inf, so even the largest finite model output cannot call at t=1.
    # A tie at logit(t) must call at t. Keep all anchors in float64.
    borders = logit(thresholds)
    anchors = np.concatenate(([0.0], thresholds))
    result = np.empty(values.shape, dtype=np.float64)
    for start in range(0, len(values), 64):
        block = values[start:start + 64]
        result[start:start + 64] = anchors[np.searchsorted(borders, block, side="right")]
    return result


def _axis_hash(ids):
    return hashlib.sha256(("\n".join(ids) + "\n").encode("utf-8")).hexdigest()


def write_weighted_report(output, ia_file, task, proteins, go_ids, go_indices, counts,
                          labels, methods, direct, source):
    """Write below the native evaluator's temporary output directory before publication."""
    proteins, go_ids = list(proteins), list(go_ids)
    labels, direct, counts = np.asarray(labels), np.asarray(direct), np.asarray(counts)
    expected = (len(proteins), len(go_ids))
    if (len(set(proteins)) != len(proteins) or len(set(go_ids)) != len(go_ids)
            or len(go_indices) != len(go_ids) or counts.shape != (len(go_ids),)
            or labels.shape != expected or not np.isin(labels, (0, 1)).all()
            or direct.shape != expected or direct.dtype != np.bool_):
        raise ValueError("COSMOS paired protein, GO, label, direct-edge and train-count axes disagree")
    labels = labels.astype(bool, copy=False)
    if "COSMOS" not in methods or set(methods) - {"COSMOS", "NBS_final"}:
        raise ValueError("Expected COSMOS logits and optional paired NBS_final probabilities")
    by_method = {"COSMOS":si100_logit_anchors(methods["COSMOS"])}
    if "NBS_final" in methods:
        v = np.asarray(methods["NBS_final"])
        if not np.isfinite(v).all() or np.any((v < 0) | (v > 1)):
            raise ValueError("Invalid native LATENCE probabilities")
        by_method["LATENCE"] = v
    if any(v.shape != expected for v in by_method.values()):
        raise ValueError("Both models must provide the complete paired COSMOS rectangle")
    ia, ia_sha = common.read_ia(ia_file)
    w, known = common.read_weights(go_ids, ia, "report")
    all_stats, all_curves, axes = [], [], []
    for protocol in ("cosmos_fewshot_all_candidates", "cosmos_fewshot_exclude_direct"):
        keep = None if protocol == "cosmos_fewshot_all_candidates" else ~direct
        gold = labels if keep is None else labels & keep
        per_go_candidates = (np.full(len(go_ids), len(proteins), dtype=np.int64)
                             if keep is None else keep.sum(axis=0))
        positive = gold.sum(axis=0, dtype=np.int64)
        for i, row in enumerate(common.ia_axis_rows(go_ids, w, known, counts, positive)):
            axes.append(dict(protocol=protocol, **row, full_go_idx=int(go_indices[i]),
                             n_candidate_pairs=int(per_go_candidates[i])))
        group_denominators = {}
        for group in common.GROUPS:
            slots = common.group_mask(group, counts)
            n_proteins = (len(proteins) if slots.any() else 0) if keep is None else int(keep[:, slots].any(axis=1).sum())
            group_denominators[group] = dict(n_mapped_proteins=len(proteins),
                    n_proteins_with_candidates=n_proteins,
                    n_go_with_candidates=int((per_go_candidates[slots] > 0).sum()),
                    n_candidate_pairs=int(per_go_candidates[slots].sum()),
                    n_positive_pairs=int(positive[slots].sum()))
        for method, matrix in by_method.items():
            # si100 begins at 0.01; masked zero entries are never predicted.
            scores = matrix if keep is None else np.where(keep, matrix, 0)
            stats, curves = common.evaluate(task, method, gold, scores, go_ids, counts, w, known, "si100")
            for row in stats:
                all_stats.append(dict(protocol=protocol, **row, **group_denominators[row["group"]]))
            all_curves.extend(dict(protocol=protocol, **r) for r in curves)
    output = Path(output)
    output.mkdir()
    context_keys = ("n_mapped_proteins", "n_proteins_with_candidates", "n_go_with_candidates",
                    "n_candidate_pairs", "n_positive_pairs")
    common.write_tsv(output / "wfmax.tsv", ("protocol", *common.STAT_KEYS, *context_keys), all_stats)
    common.write_tsv(output / "threshold_curves.tsv", ("protocol", *common.CURVE_KEYS), all_curves)
    common.write_tsv(output / "ia_axis.tsv", ("protocol", *common.IA_KEYS, "full_go_idx", "n_candidate_pairs"), axes)
    common.write_tsv(output / "protein_axis.tsv", ("mapped_row", "protein_id"),
                     (dict(mapped_row=i, protein_id=p) for i, p in enumerate(proteins)))
    common.write_json(output / "run.json", dict(
        schema="cosmos_conditional_v096_weighted_fmax_v1", task=task,
        protocols=["cosmos_fewshot_all_candidates","cosmos_fewshot_exclude_direct"],
        methods=list(by_method), grid="si100", comparator=">=", propagation="as_exported",
        cohort="ind_test", reference="prop_annotations", ia_file=str(Path(ia_file).resolve()),
        ia_sha256=ia_sha, missing_ia="report", shape=list(expected), ordered_proteins_sha256=_axis_hash(proteins),
        ordered_go_sha256=_axis_hash(go_ids), direct_mask_sha256=hashlib.sha256(np.ascontiguousarray(direct)).hexdigest(),
        labels_bool_sha256=hashlib.sha256(np.ascontiguousarray(labels)).hexdigest(),
        n_direct_pairs=int(direct.sum()), source=source,
        score_policy={"COSMOS":"finite logit compared with logit(si100 threshold), inclusive",
                      "LATENCE":"native stored probability compared with si100 threshold, inclusive"},
        candidate_policy="exclude_direct removes direct pairs from both labels and predictions for every method",
    ))
