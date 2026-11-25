#!/usr/bin/env bash
set -euo pipefail
if [[ ${1:-} == --help || ${1:-} == -h || $# -lt 2 ]]; then
    echo "Usage: bash scripts/nbs/start_v096_aspect.sh {mf|cc} PHYSICAL_GPU [--prepare-eval] [ESM options]"
    echo "Use the same BP v096 scratch protocol. The original BP configuration supplies the paths."
    [[ ${1:-} == --help || ${1:-} == -h ]] && exit 0
    exit 2
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
exec "${PYTHON:-python}" - "$@" <<'PY'
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from scripts.nbs import prepare_v096_aspect_inputs as upstream
from scripts.nbs.configure_nbs_v096_aspect import validate_reference
from scripts.nbs.resolve_v096_aspect_inputs import local

task, gpu, *esm_options = sys.argv[1:]
if task not in ("mf", "cc") or not re.fullmatch(r"[0-9]+", gpu):
    raise SystemExit("Choose mf or cc and one physical GPU index (e.g. mf 1).")
eval_only = esm_options[:1] == ["--prepare-eval"]
if eval_only:
    esm_options.pop(0)

root = Path.cwd()
experiments = root / "outputs/latence_nbs_experiments/v096"
scripts = root / "scripts/nbs"
work = experiments / f"{task}_esm_penultimate_single12800_scratch"
env = os.environ.copy()
env["CUDA_VISIBLE_DEVICES"] = gpu
env["PYTHON"] = sys.executable
for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
    env.pop(key, None)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run(name, *args):
    command = [sys.executable, scripts / name, *args]
    subprocess.run(list(map(str, command)), env=env, check=True)


def reference_path():
    explicit = os.getenv("V096_REFERENCE_CONFIG")
    default = experiments / "esm_penultimate_single12800_scratch/resolved_config.json"
    if explicit or default.is_file():
        path = Path(explicit or default).resolve()
        if not path.is_file():
            raise SystemExit(f"BP reference configuration missing: {path}")
        return path
    matches = []
    for path in sorted(experiments.glob("*/resolved_config.json")):
        try:
            validate_reference(read(path))
        except (ValueError, KeyError, TypeError):
            continue
        matches.append(path)
    if len(matches) != 1:
        raise SystemExit(f"Choose the BP scratch run using V096_REFERENCE_CONFIG=/path/to/resolved_config.json (found {matches}).")
    return matches[0]


def encoding(manifest):
    data = read(manifest)
    return data.get("cache_signature", {}).get("sequence_encoding") or data.get("sequence_encoding", {}).get("mode")


def external_ready(config, external, recipe, required):
    expected = recipe.get("evaluation_sequence_encoding")
    def defer(message):
        if required:
            raise SystemExit(message)
        print(message + " Independent-test export deferred; training can proceed.", flush=True)
        return False
    manifest = external / "ind_test_input_manifest.json"
    if not manifest.exists():
        # Build external inputs directly against the real selected graph. An existing
        # v094/v095 source may store its manifest in a nonstandard subdirectory.
        graph = Path(config["data"]["root"]).resolve()
        external_recipe = {**recipe, "graph_root": str(graph), "external_input_dir": str(external)}
        step = next(step for step in upstream.plan_commands(external_recipe, root)
                    if step["name"] == "external_inputs")
        command = step["command"]
        for flag, key in (("--representation-manifest", "representation_manifest"),
                          ("--weak-graph-manifest", "weak_graph_predictions_manifest")):
            command[command.index(flag) + 1] = str((graph / config["data"][key]).resolve())
        # The native test exporter only needs an MSA index for ID-only metadata.
        # Omitting a missing hint lets its native sequence/ID coverage check decide.
        msa = command.index("--msa-index")
        if not Path(command[msa + 1]).is_file():
            del command[msa:msa + 2]
        required_flags = ["--representation-manifest", "--weak-graph-manifest", "--go-registry",
                          "--stage1-checkpoint", "--stage1-model-config", "--metadata-file"]
        if command[command.index("--train-args-json") + 1] != "auto":
            required_flags.append("--train-args-json")
        missing = [command[command.index(flag) + 1] for flag in required_flags
                   if not Path(command[command.index(flag) + 1]).is_file()]
        if missing:
            if required:
                raise SystemExit("ind_test preparation needs: " + ", ".join(missing))
            print("Deferring independent-test export (training can proceed). Missing: " + ", ".join(missing), flush=True)
            return False
        if expected:
            from scripts.nbs.prepare_nbs_ind_test_inputs import parse_pickle
            metadata_path = Path(command[command.index("--metadata-file") + 1])
            try:
                _, sequences = parse_pickle(metadata_path, task=task, mode="ind_test", protein_key=None, sequence_key=None)
            except (KeyError, ValueError) as error:
                return defer(f"{metadata_path} cannot supply the {task} independent-test split: {error}.")
            actual = "metadata_msa_binary" if sequences is None else "singleton_msa"
            if actual != expected:
                return defer(f"{metadata_path} selects {actual}; BP recorded {expected}. Select a {task} ind_test cache with {expected} via V096_INPUT_DIR.")
        result = subprocess.run(command, cwd=root, env=env)
        if result.returncode:
            if required:
                raise SystemExit(result.returncode)
            print(f"Independent-test export failed (exit {result.returncode}); training will use the target registry and available metadata.", flush=True)
            return False
    if expected and encoding(manifest) != expected:
        return defer(f"Independent-test encoding at {external} differs from BP ({expected}). Use V096_INPUT_DIR for a compatible {task} input.")
    report = upstream.check_external(external, task, config=config, root=root)
    if not report["complete"]:
        raise SystemExit("Independent-test input validation failed: " + str(report["issues"] + report["missing"]))
    return True


def prepare_esm(source, output_dir, bp_esm, metadata, external=None, *, head_args=()):
    args = ["--bp-manifest", bp_esm]
    dtype = read(bp_esm).get("dtype") if bp_esm.is_file() else None
    if dtype:
        args += ["--dtype", dtype]
    if "--no-inference" not in esm_options:
        if external:
            args += ["--input-dir", external]
        if metadata.is_file():
            args += ["--evaluation-metadata", metadata]
        elif not external:
            args += ["--no-inference"]
    subprocess.run(list(map(str, ["bash", scripts / "prepare_v096_aspect_esm.sh", *args, *esm_options,
                    *head_args, "--task", task, "--gpu", gpu, "--config", source,
                    "--output-dir", output_dir])), env=env, check=True)


def eval_esm(source, bp_esm, metadata, external, main_cache):
    """Complete external rows without changing the feature manifest bound to training."""
    import numpy as np
    frozen = read(main_cache)
    supplement = external / "esm_penultimate"
    supplement_manifest = supplement / "manifest.json"
    def covers(manifest, path):
        artifact = manifest["files"]["protein_ids"]
        ids_file = path.parent / artifact["path"]
        if upstream.digest(ids_file) != artifact["sha256"]:
            raise ValueError(f"Frozen protein ID hash mismatch: {ids_file}")
        cache_ids = set(np.load(ids_file, allow_pickle=False).tolist())
        query = (external / "protein_ids.txt").read_text(encoding="utf-8").splitlines()
        return cache_ids.issuperset(query)
    if not supplement_manifest.is_file() and covers(frozen, main_cache):
        return
    if "--no-inference" in esm_options:
        raise ValueError("--prepare-eval requires inference proteins.")
    head_args = ["--dtype", frozen["dtype"], "--esm-source-dir", Path(frozen["source_model_path"]).parent]
    for segment in frozen["segments"]:
        head_args.extend(["--checkpoint", segment["checkpoint"]])
    for raw in frozen["plm_cache_dirs"]:
        if Path(raw).is_dir():
            head_args.extend(["--features-dir", raw])
    if not supplement_manifest.is_file():
        prepare_esm(source, supplement, bp_esm, metadata, external, head_args=head_args)
    supplemental = read(supplement_manifest)
    if supplemental["representation_identity"] != frozen["representation_identity"] or not covers(supplemental, supplement_manifest):
        raise ValueError(f"Supplemental ESM cache differs from training or lacks independent-test IDs: {supplement}")


def main():
    reference = reference_path()
    bp = read(reference)
    bp_protocol = validate_reference(bp)
    if not eval_only and work.is_dir() and any(work.iterdir()):
        raise SystemExit(f"Fresh run directory is occupied. Resume with: python scripts/nbs/run_nbs_v096_aspect.py resume --task {task} --gpu {gpu}")
    print(f"{task.upper()} on physical GPU {gpu}; BP reference: {reference}", flush=True)
    with tempfile.TemporaryDirectory(prefix=f".{task}_auto_", dir=experiments) as temporary:
        if os.getenv("V096_RECIPE"):
            recipe_path = Path(os.environ["V096_RECIPE"])
        else:
            recipe_path = Path(temporary) / "inputs.json"
            run("resolve_v096_aspect_inputs.py", "--task", task, "--reference-config", reference, "--output", recipe_path)
        recipe = upstream.load_recipe(recipe_path, task)
        source = Path(os.getenv("V096_SOURCE_CONFIG") or recipe["source_config"]).resolve()
        external = Path(os.getenv("V096_INPUT_DIR") or recipe["external_input_dir"]).resolve()
        metadata = Path(os.getenv("V096_METADATA_FILE") or recipe["inputs"]["metadata_file"]).resolve()
        expected = recipe.get("evaluation_sequence_encoding")
        existing_eval = external / "ind_test_input_manifest.json"
        if expected and existing_eval.is_file() and encoding(existing_eval) != expected:
            if os.getenv("V096_INPUT_DIR"):
                raise SystemExit(f"Explicit V096_INPUT_DIR uses {encoding(existing_eval)}; BP used {expected}.")
            print(f"Leaving {external} ({encoding(existing_eval)}) in place. BP used {expected}.", flush=True)
            external = external.with_name(external.name + "_" + expected)
        if not source.is_file():
            if os.getenv("V096_SOURCE_CONFIG"):
                raise SystemExit(f"Explicit target source configuration missing: {source}")
            run("prepare_v096_aspect_inputs.py", "build", "--task", task, "--gpu", gpu,
                "--recipe", recipe_path, "--training-only")
        config = read(source)
        if config.get("task") != task:
            raise SystemExit(f"Expected a {task} source: {source}")
        embedded = config["data"].get("unified_dataset_manifest")
        if not embedded:
            report = upstream.check_source(source, task, root)
            if not report["complete"]:
                raise SystemExit("Target graph verification failed: " + str(report["missing"] + report["issues"]))

        esm = root / "outputs/latence_esm_v096" / f"{task}_penultimate"
        bp_esm = local(root, bp["data"]["esm_features_manifest"])
        if eval_only:
            external_ready(config, external, recipe, required=True)
            main_cache = esm / "manifest.json"
            if (work / "resolved_config.json").is_file():
                main_cache = Path(read(work / "resolved_config.json")["data"]["esm_features_manifest"])
            if main_cache.is_file():
                eval_esm(source, bp_esm, metadata, external, main_cache)
            print(f"{task.upper()} independent-test inputs ready: {external}", flush=True)
            return
        dataset = Path(os.getenv("V096_DATASET_DIR") or (Path(embedded).parent if embedded else recipe.get("dataset_dir"))
                       or experiments / f"{task}_dataset").resolve()
        target_manifest = dataset / "unified_dataset_manifest.json"
        bp_data = read(local(root, bp["data"]["unified_dataset_manifest"]))
        policy = bp_data.get("policies", bp_data.get("identity", {}).get("policies", {}))
        split = {key: policy[key] for key in ("label_holdout_fraction", "label_holdout_seed") if key in policy}
        if not target_manifest.is_file():
            if embedded:
                raise SystemExit(f"Target source points to an unavailable unified dataset: {embedded}")
            # Native v094 keys calibration by the contents of resolved_config.json.
            calibration_dir = source.parent
            if source.name != "resolved_config.json":
                calibration_dir = experiments / f"{task}_calibration_source"
                calibration_dir.mkdir(parents=True, exist_ok=True)
                target = calibration_dir / "resolved_config.json"
                if target.exists() and target.read_bytes() != source.read_bytes():
                    raise SystemExit(f"An incompatible calibration source already exists: {target}")
                if not target.exists():
                    shutil.copyfile(source, target)
            options = []
            for key, flag in (("label_holdout_fraction", "--label-holdout-fraction"), ("label_holdout_seed", "--seed")):
                if key in split:
                    options.extend([flag, split[key]])
            run("run_nbs_v094.py", "build", "--gpu", gpu, "--source-work-dir", calibration_dir,
                "--dataset-dir", dataset, "--epochs", bp_protocol["epochs"], *options)
        target_data = read(target_manifest)
        if target_data.get("task") != task or target_data.get("complete") is not True:
            raise SystemExit(f"Invalid target dataset: {target_manifest}")
        target_policy = target_data.get("policies", target_data.get("identity", {}).get("policies", {}))
        for key, value in split.items():
            if key in target_policy and target_policy[key] != value:
                raise SystemExit(f"Target dataset split disagrees with the BP reference: {key}")

        ready = external_ready(config, external, recipe, required=False)
        prepare_esm(source, esm, bp_esm, metadata, external if ready else None)
        # Native training takes its own per-run lock. Allow a subsequent eval-only
        # launch on a free GPU while the long-lived training subprocess runs.
        fcntl.flock(lock, fcntl.LOCK_UN)
        run("run_nbs_v096_aspect.py", "train", "--task", task, "--gpu", gpu, "--source-config", source,
            "--dataset-dir", dataset, "--esm-manifest", esm / "manifest.json",
            "--reference-config", reference, "--input-dir", external, "--metadata-file", metadata)


experiments.mkdir(parents=True, exist_ok=True)
with (experiments / f".{task}_v096_start.lock").open("a") as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"Another {task} launch is active.") from None
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode) from None
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        raise SystemExit(str(error)) from None
PY
