"""Read existing v096 scores and frozen independent-test gold on explicit ID axes."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import pickle
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np


ARCHIVE = Path(__file__).resolve().parent / "archived"
NATIVE_DATA = Path("/home/dataset-assist-0/datafile/latence-dataset")
BUNDLED_HASHES = {
    "eval_nbs_ind_test_predictions.py": "7bd9104a4527c629ae0a229e88b98c0bb5af312211b2d3f189d4b2b72e41c99e",
    "evaluate_engine_v096.py": "589966dce4e9913f5e0cf84760144143d9664d4d7c02ab7f6eaaf505cbc33c14",
    "evaluate_interlabel_v096.py": "7cc88ece9af9f3c8268763cbffcddc66905867c7330b8757cede860a6941ca07",
    "evaluate_mzsgo_v096.py": "5461d219676d6022a63512abb235e8b00f9ddb20065513b7211ec1008427a2fc",
    "full_task_metrics_v085.py": "d056ecb578f59ace9cf06c9aeb7e287d0b0657d77fd1961ab25c396d1dc0d314",
    "reference_go.tsv.gz": "69040957d44b000e7c1f27a7571f36856d91da194117d82a868d665bf1d6d821",
    "reference_sources.json": "e723b69d396dd0f93ac13f7d7a47e2e021be9bdef566fb020bbfd4c240b5eb4d",
}
for _name, _sha in BUNDLED_HASHES.items():
    if hashlib.sha256((ARCHIVE / _name).read_bytes()).hexdigest() != _sha:
        raise ValueError(f"Bundled v096 input contract checksum mismatch: {ARCHIVE / _name}")

sys.path.insert(0, str(ARCHIVE))
import eval_nbs_ind_test_predictions as decoder
import evaluate_engine_v096 as engine
import evaluate_interlabel_v096 as interlabel
import evaluate_mzsgo_v096 as mzsgo
import full_task_metrics_v085 as metrics

for _module in (decoder, engine, interlabel, mzsgo, metrics):
    if Path(_module.__file__).resolve().parent != ARCHIVE:
        raise ImportError(f"Unexpected v096 helper imported: {_module.__file__}")
SOURCES = json.loads((ARCHIVE / "reference_sources.json").read_text())


@dataclass
class Reference:
    labels: np.ndarray
    proteins: list[str]
    go_ids: list[str]
    train_counts: np.ndarray
    provenance: dict


def add_arguments(parser):
    parser.add_argument("--project-root", type=Path, default=Path.cwd(), help="LATENCE project root")
    parser.add_argument("--data-root", type=Path, default=NATIVE_DATA, help="latence-dataset root")
    parser.add_argument("--metadata-file", type=Path, help="Relocated trusted unidata_with_exp_train_pseudo.pkl")
    parser.add_argument("--reference-dir", type=Path, help="Existing export_reference.py root with <task>/manifest.json, labels.npy and both ID lists")
    parser.add_argument("--mzsgo-export-dir", type=Path, help="Closed-export parent containing <task>/manifest.json; default PROJECT/outputs/latence_nbs_eval/mzsgo_v096_exports")
    for option, description in (
        ("protein-axis", "Native LATENCE protein_ids.txt"),
        ("latence-score", "Archived LATENCE nbs_ind_test_prob.f32.npy"),
        ("engine-pkl", "Archived trusted ENGINE predictions_<task>.pkl"),
        ("interlabel-tsv", "Archived raw InterLabelGO pre-propagation TSV"),
    ):
        parser.add_argument("--" + option, action="append", default=[], metavar="TASK=PATH", help=description + " override; repeat by task")
    for option, description in (("aligned-npy", "Unthresholded probability matrix"), ("aligned-proteins", "Matrix row IDs"), ("aligned-go", "Matrix column IDs")):
        parser.add_argument("--" + option, action="append", default=[], metavar="METHOD:TASK=PATH", help=description + " for an additional full-axis method")


def override(items, key):
    values = {}
    for item in items:
        field, sep, path = item.partition("=")
        if not sep or not path or not field or field in values:
            raise ValueError(f"Invalid or repeated assignment: {item!r}")
        values[field] = Path(path).expanduser()
    return values.get(key)


def locate(path, args, explicit=None):
    if explicit is not None:
        return Path(explicit).resolve()
    source = Path(path)
    if source.is_relative_to(NATIVE_DATA):
        relative = source.relative_to(NATIVE_DATA)
        data = args.data_root / relative
        project = args.project_root / relative
        if data.is_file() or not (relative.parts[0] == "outputs" and project.is_file()):
            return data.resolve()
        return project.resolve()
    return (args.data_root.parent / source.relative_to(NATIVE_DATA.parent)).resolve()


def read_ids(path, go=False):
    items = path.read_text(encoding="utf-8-sig").splitlines()
    items = [engine.normalize_go(x) if go else x.strip() for x in items]
    if not items or not all(items) or len(set(items)) != len(items):
        raise ValueError(f"Empty or duplicate ID in {path}")
    return items


def ordered_indices(expected, actual, label):
    if len(actual) != len(set(actual)) or len(actual) != len(expected) or set(actual) != set(expected):
        missing = set(expected) - set(actual)
        extra = set(actual) - set(expected)
        raise ValueError(f"{label} IDs differ: missing={len(missing)}, extra={len(extra)}, duplicates={len(actual)-len(set(actual))}")
    index = {x: i for i, x in enumerate(actual)}
    return np.fromiter((index[x] for x in expected), dtype=np.intp, count=len(expected))


def checked(path, expected):
    return engine.checked_file(path, expected)


@lru_cache(maxsize=1)
def frozen_metadata(path, sha, file_size, mtime_ns):
    checked(path, sha)
    with path.open("rb") as stream:
        return pickle.load(stream)


def protein_path(args, task, src):
    return locate(Path(src["input_dir"]) / "protein_ids.txt", args, override(args.protein_axis, task))


def reference_cache(args, task, src, go_ids):
    folder = args.reference_dir / task
    m = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    required = {"task":task, "cohort":"ind_test", "label_field":"prop_annotations",
                "per_go_source_sha256":src["paired_go_ap_sha256"],
                "decoder_sha256":BUNDLED_HASHES["eval_nbs_ind_test_predictions.py"],
                "num_proteins":src["num_proteins"], "num_GO_columns":src["num_GO_columns"],
                "test_positive_pairs":src["test_positive_pairs"]}
    if any(m.get(k) != v for k,v in required.items()):
        raise ValueError(f"Wrong frozen export_reference.py contract: {folder}/manifest.json")
    for role, key in (("labels", "metadata_sha256"), ("protein_id_axis", "protein_ids_file_sha256"),
                      ("go_registry", "go_registry_sha256"), ("vocabulary", "task_vocabulary_sha256")):
        if m["inputs"][role]["sha256"] != src[key]:
            raise ValueError(f"Wrong source digest for {role}: {folder}/manifest.json")
    for name in ("protein_ids.txt", "go_ids.txt", "labels.npy"):
        checked(folder / name, m["hashes"][name])
    checked(folder / "protein_ids.txt", src["protein_ids_file_sha256"])
    if read_ids(folder / "go_ids.txt", go=True) != go_ids:
        raise ValueError(f"GO order differs in cached reference: {folder}")
    labels = np.load(folder / "labels.npy", mmap_mode="r", allow_pickle=False)
    return labels, read_ids(folder / "protein_ids.txt"), {
        "reference_manifest": str(folder / "manifest.json"), "reference_manifest_sha256": engine.sha256(folder / "manifest.json"),
        "labels_sha256": m["hashes"]["labels.npy"], "row_order":"native LATENCE export",
    }


def load_reference(args, task):
    src = SOURCES[task]
    with gzip.open(ARCHIVE / "reference_go.tsv.gz", "rt", encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream, delimiter="\t") if r["task"] == task]
    go_ids = [r["go_id"] for r in rows]
    counts = np.asarray([int(r["train_core_count"]) for r in rows], dtype="<i8")
    n_go = len(rows)
    if (n_go != src["num_GO_columns"] or len(set(go_ids)) != n_go or
            any(int(r["go_idx"]) != i for i, r in enumerate(rows)) or
            hashlib.sha256(counts.tobytes()).hexdigest() != src["core_frequency_sha256"]):
        raise ValueError(f"Bundled GO registry differs from frozen counts or axis: {task}")
    if args.reference_dir is not None:
        labels, ids, info = reference_cache(args, task, src, go_ids)
    else:
        path = locate(src["metadata_file"], args, args.metadata_file)
        st = path.stat()
        metadata = frozen_metadata(path, src["metadata_sha256"], st.st_size, st.st_mtime_ns)
        block = decoder._task_dict(metadata, "ind_test", task)
        ids = [str(x) for x in block["proteins"]]
        labels = decoder._dense_labels(block["prop_annotations"], n_go, len(ids))
        info = {"metadata_file":str(path), "row_order":"ind_test metadata"}
        axis_file = protein_path(args, task, src)
        if axis_file.is_file() or override(args.protein_axis, task) is not None:
            checked(axis_file, src["protein_ids_file_sha256"])
            canonical = read_ids(axis_file)
            order = ordered_indices(canonical, ids, task + " frozen protein")
            if ids != canonical:
                labels = labels[order]
            ids = canonical
            info.update(row_order="native LATENCE export", native_axis=str(axis_file))
    if (labels.dtype != np.bool_ or len(set(ids)) != len(ids) or not all(ids)
            or len(ids) != src["num_proteins"] or labels.shape != (len(ids), n_go)):
        raise ValueError(f"Reference shape, protein IDs or binary label dtype mismatch: {task}")
    expected = np.asarray([int(r["test_positive_count"]) for r in rows])
    if not np.array_equal(labels.sum(axis=0, dtype=np.int64), expected) or expected.sum() != src["test_positive_pairs"]:
        raise ValueError(f"Test-positive counts differ from the frozen per-GO reports: {task}")
    info.update(task=task, cohort="ind_test", label_field="prop_annotations", metadata_sha256=src["metadata_sha256"],
                registry_sha256=src["go_registry_sha256"], core_frequency_sha256=src["core_frequency_sha256"],
                bundled_registry_sha256=BUNDLED_HASHES["reference_go.tsv.gz"], task_vocabulary_sha256=src["task_vocabulary_sha256"],
                ordered_proteins_sha256=hashlib.sha256(("\n".join(ids)+"\n").encode()).hexdigest(),
                ordered_go_sha256=hashlib.sha256(("\n".join(go_ids)+"\n").encode()).hexdigest(),
                labels_bool_c_order_sha256=hashlib.sha256(np.ascontiguousarray(labels)).hexdigest())
    return Reference(labels, ids, go_ids, counts, info)


def extra_method(args, task, method, ref):
    key = f"{method}:{task}"
    paths = {}
    for opt in ("aligned_npy", "aligned_proteins", "aligned_go"):
        p = override(getattr(args, opt), key)
        if p is None:
            raise FileNotFoundError(f"{key} requires --{opt.replace('_','-')} {key}=PATH")
        paths[opt] = p
    values = np.load(paths["aligned_npy"], mmap_mode="r", allow_pickle=False)
    proteins = read_ids(paths["aligned_proteins"])
    terms = read_ids(paths["aligned_go"], go=True)
    order = ordered_indices(ref.proteins, proteins, key+" proteins")
    cols = ordered_indices(ref.go_ids, terms, key+" GO")
    if values.shape != (len(proteins), len(terms)):
        raise ValueError(f"{paths['aligned_npy']}: matrix/IDs shape mismatch")
    if proteins != ref.proteins or terms != ref.go_ids:
        values = values[np.ix_(order, cols)]
    return values, {"score_policy":"full source probabilities on supplied native axes",
                    "sources":{k:{"path":str(v),"sha256":engine.sha256(v)} for k,v in paths.items()}}


def load_method(args, task, method, ref):
    src = SOURCES[task]
    if method == "LATENCE":
        path = locate(src["prediction_source"], args, override(args.latence_score, task))
        checked(path, src["probability_sha256"])
        scores = np.load(path, mmap_mode="r", allow_pickle=False)
        if ref.provenance["row_order"] != "native LATENCE export":
            ax = checked(protein_path(args, task, src), src["protein_ids_file_sha256"])
            scores = scores[ordered_indices(ref.proteins, read_ids(ax), "LATENCE proteins")]
        info = {"path":str(path), "prediction_sha256":src["probability_sha256"],
                "checkpoint_step":src["checkpoint_step"], "checkpoint_sha256":src["checkpoint_sha256"],
                "protein_ids_file_sha256":src["protein_ids_file_sha256"], "score_policy":"native frozen NBS_final"}
    elif method in ("ENGINE", "InterLabelGO"):
        entry = src[method]
        opt = args.engine_pkl if method == "ENGINE" else args.interlabel_tsv
        path = locate(entry["prediction_source"], args, override(opt, task))
        checked(path, entry["prediction_sha256"])
        info = {"path":str(path), "prediction_sha256":entry["prediction_sha256"]}
        if method == "ENGINE":
            block = {"proteins":ref.proteins, "prop_annotations":ref.labels}
            _, _, scores, _ = engine.load_aligned_predictions(path, block, len(ref.go_ids), decoder, metrics)
            info.update(score_policy="archived retrained ENGINE sigmoid probabilities; every embedded gold row verified",
                        engine_training_split_status="not_yet_verified")
        else:
            scores, coverage, _ = interlabel.read_raw_tsv(path, ref.proteins, ref.go_ids, ref.labels)
            info.update(coverage=coverage, score_policy="raw pre-prop TSV; absent pairs zero")
    elif method == "MZSGO":
        root = args.mzsgo_export_dir or args.project_root / "outputs/latence_nbs_eval/mzsgo_v096_exports"
        folder = root / task
        manifest = folder / "manifest.json"
        if not manifest.is_file():
            raise FileNotFoundError(f"Missing completed MZSGO closed-export manifest: {manifest}")
        source_ids = read_ids(folder / "protein_ids.txt")
        order = ordered_indices(ref.proteins, source_ids, "MZSGO proteins")
        scores, supported, m = mzsgo.load_scores(folder, task, source_ids, ref.go_ids, src["metadata_sha256"], src)
        if ref.proteins != source_ids:
            scores = scores[order]
        info = {"manifest":str(manifest), "manifest_sha256":engine.sha256(manifest),
                "prediction_sha256":m["sha256"]["probabilities.npy"], "supported_go":int(supported.sum()),
                "unsupported_go":int((~supported).sum()), "support_mask_sha256":m["sha256"]["go_supported.npy"],
                "method":m["method"], "training_overlap_status":m.get("training_overlap_status"),
                "score_policy":"full closed-export axis with verified zero probabilities in unsupported GO"}
    else:
        scores, info = extra_method(args, task, method, ref)
    metrics._validate(ref.labels, scores)
    info.update(method=method, task=task, shape=list(scores.shape), dtype=str(scores.dtype))
    return scores, info
