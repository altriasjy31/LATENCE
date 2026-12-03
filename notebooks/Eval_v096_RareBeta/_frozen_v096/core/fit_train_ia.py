"""Fit ontology-conditional IA using only archived v096 training-core gold proteins."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import tempfile
from collections import Counter, deque
from pathlib import Path

import numpy as np

from .weighted.propagation import NAMESPACE, go_id, read_obo

ORIGINAL_DATA = Path("/home/dataset-assist-0/datafile/latence-dataset")
ORIGINAL_PROJECT = Path("/home/dataset-local/data_local/shaojiangyi/latence-project")
# SHA-256 from the archived v096 independent-test reports; no test annotations enter the fit.
FROZEN = {
    "bp": ("v094/backbone_hard_modelout_soft", "c0cfd68e3f5d9e64bbce512bd92a9ff4d17d12ccde39a774716729b9be0e08e4"),
    "mf": ("v096/mf_dataset", "fccde0bb72a16a2c09ea390e78c9db58831f0560c8714983c5b91121bec46532"),
    "cc": ("v096/cc_dataset", "f5ff8bc4ef80e162d6223e67e55beadad68f7c480a0223cdaaf15ce0807b3990"),
}
ASPECT_ROOT = {"bp":"GO:0008150", "mf":"GO:0003674", "cc":"GO:0005575"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path, expected):
    if not path.is_file():
        raise FileNotFoundError(path)
    require(sha(path) == expected, f"SHA-256 mismatch: {path}")
    return path


def ordered_sha(ids):
    return hashlib.sha256(("\n".join(ids)+"\n").encode()).hexdigest()


def paths_for(path, args, relative_to=None):
    """Recognize the two recorded server mounts and their project/data outputs mirrors."""
    raw = Path(path)
    choices = []
    roots = (args.data_root, args.project_root)
    if raw.is_absolute():
        for old, new in ((ORIGINAL_DATA, args.data_root), (ORIGINAL_PROJECT, args.project_root)):
            if raw.is_relative_to(old):
                choices.append(new / raw.relative_to(old))
        choices.append(raw)
        for anchor in ("outputs", "esm_models"):
            if anchor in raw.parts:
                suffix = Path(*raw.parts[raw.parts.index(anchor):])
                choices.extend(root / suffix for root in roots)
                break
    else:
        if relative_to is not None:
            choices.append(relative_to / raw)
        choices.extend(root / raw for root in (args.project_root, args.data_root))
    return list(dict.fromkeys(x.absolute() for x in choices))


def select_matching(candidates, expected, description):
    """Pick a known location by content; do not silently select a conflicting mirror."""
    checked = {}
    attempted = list(dict.fromkeys(candidates))
    for file in attempted:
        if file.is_file():
            real = file.resolve()
            if real not in checked:
                checked[real] = sha(real)
            if checked[real] == expected:
                return real
    listing = "\n  ".join(str(p) for p in attempted)
    if checked:
        differences = ", ".join(f"{p}={s}" for p,s in checked.items())
        raise ValueError(f"{description}: need SHA-256 {expected}; available files differ: {differences}")
    raise FileNotFoundError(f"{description} unavailable; checked:\n  {listing}")


def native_manifest(args):
    relative, source_sha = FROZEN[args.task]
    if args.manifest is not None:
        return verify(Path(args.manifest).resolve(), source_sha)
    base = Path("outputs/latence_nbs_experiments")
    default = ORIGINAL_DATA / base / relative / "unified_dataset_manifest.json"
    files = paths_for(default, args)
    for candidate in files:
        if candidate.is_file() and sha(candidate)==source_sha:
            return candidate.resolve()
    prefix = "" if args.task == "bp" else args.task + "_"
    experiment = base / "v096" / (prefix + "esm_penultimate_single12800_scratch") / "resolved_config.json"
    # Configs are location hints. Only an archived manifest digest can establish identity.
    for candidate in paths_for(experiment, args):
        if candidate.is_file():
            try:
                cfg = json.loads(candidate.read_text(encoding="utf-8"))
            except (UnicodeError, json.JSONDecodeError):
                continue
            hint = cfg.get("data", {}).get("unified_dataset_manifest")
            if cfg.get("task") == args.task and hint:
                files.extend(paths_for(hint, args, candidate.parent))
    return select_matching(files, source_sha, args.task+" frozen training unified manifest")


def native_npy_digest(array):
    """Hash the NPY byte stream without persisting derived arrays."""
    digest = hashlib.sha256()
    class Sink:
        def write(self, data):
            digest.update(data)
            return len(data)
    np.lib.format.write_array(Sink(), np.ascontiguousarray(array), allow_pickle=False)
    return digest.hexdigest()


def read_gold(args, manifest, sources, source):
    try:
        paths = [source(name) for name in ("gold_indptr", "gold_go_idx")]
    except (FileNotFoundError, ValueError) as missing:
        # The frozen v094 builder records the upstream gold COO in the hash-pinned
        # inverted-index manifest. Only accept it if both reconstructed NPY files
        # reproduce the exact archived CSR digests, including row and GO order.
        if "inverted_manifest" not in manifest["sources"]:
            raise
        try:
            inverted = source("inverted_manifest")
            gold_file = json.loads(inverted.read_text(encoding="utf-8"))["indices"]["gold"]["source_edge_index"]
            coo_file = next((p for p in paths_for(gold_file,args,inverted.parent) if p.is_file()), None)
            if coo_file is None:
                raise FileNotFoundError(f"Original gold edge list: {gold_file}")
        except (FileNotFoundError, KeyError) as error:
            raise FileNotFoundError(f"{missing}; gold-COO recovery unavailable: {error}") from error
        coo = np.load(coo_file, mmap_mode="r", allow_pickle=False)
        require(coo.ndim==2 and coo.shape[0]==2 and coo.dtype.kind in "iu",
                f"{coo_file}: expected native 2 x E integer gold COO")
        protein, term = coo
        n = int(manifest["num_registry_proteins"])
        require(protein.size and int(protein.min())>=0 and int(protein.max())<n
                and int(term.min())>=0 and int(term.max())<int(manifest["num_task_go"]),
                f"{coo_file}: gold index outside frozen axes")
        ptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(np.bincount(np.asarray(protein,dtype=np.intp),minlength=n),out=ptr[1:])
        if np.any(protein[1:] < protein[:-1]):
            term = term[np.argsort(protein,kind="stable")]
        idx = np.asarray(term,dtype=np.int32)
        for key, array in (("gold_indptr",ptr),("gold_go_idx",idx)):
            expected = manifest["sources"][key]["sha256"]
            require(native_npy_digest(array)==expected,
                    f"{coo_file}: reconstructed {key} does not match the archived CSR SHA-256")
            sources[key] = {"path":str(coo_file), "sha256":expected, "reconstructed_from":"original_gold_coo"}
        sources["gold_edge_index"] = {"path":str(coo_file), "sha256":sha(coo_file)}
        return ptr,idx
    return tuple(np.load(f,mmap_mode="r",allow_pickle=False) for f in paths)


def load_native(args):
    _, source_sha = FROZEN[args.task]
    manifest_path = native_manifest(args)
    m = json.loads(manifest_path.read_text())
    require(m["task"] == args.task and m["complete"] is True and m["schema"]=="nbs-weak-dataset-v094-r1",
            f"Wrong v096 training manifest: {manifest_path}")
    sources = {"unified_manifest":{"path":str(manifest_path),"sha256":source_sha}}
    def source(name):
        spec = m["sources"][name]
        file = select_matching(paths_for(spec["path"], args, manifest_path.parent), spec["sha256"], name)
        sources[name] = {"path":str(file),"sha256":spec["sha256"]}
        return file
    def saved(name):
        name_on_disk = m["files"][name]
        file = select_matching(paths_for(manifest_path.parent / name_on_disk, args),
                               m["hashes"][name_on_disk], name)
        sources[name] = {"path":str(file),"sha256":m["hashes"][name_on_disk]}
        return np.load(file, allow_pickle=False, mmap_mode="r")
    train, val, weak = (saved(k) for k in ("training_core_ids","validation_ids","training_weak_ids"))
    counts, seen = saved("core_counts"), saved("seen_task_mask")
    n_go = int(m["num_task_go"])
    require(counts.shape==(n_go,) and counts.dtype.kind in "iu" and seen.shape==(n_go,)
            and seen.dtype==np.bool_, "Invalid frozen count/seen arrays")
    require(not np.any((counts>0) & (~seen)), "Held-out labels with positive core counts found; define the training-label exposure before fitting IA")
    ptr, idx = read_gold(args, m, sources, source)
    n = m["num_registry_proteins"]
    require(ptr.shape==(n+1,) and ptr.dtype.kind in "iu" and idx.ndim==1 and idx.dtype.kind in "iu" and
            ptr[0]==0 and ptr[-1]==len(idx) and np.all(ptr[1:]>=ptr[:-1]), "Invalid global protein-major gold CSR")
    for a, name, size in ((train,"training_core_ids","num_training_core_proteins"),(val,"validation_ids","num_validation_proteins"),
                          (weak,"training_weak_ids","num_training_weak_proteins")):
        require(a.ndim==1 and a.dtype.kind in "iu" and len(a)==m[size] and len(np.unique(a))==len(a)
                and (not len(a) or (a.min()>=0 and a.max()<n)), f"Invalid {name}")
    require(len(train)>0 and not np.intersect1d(train,val).size and not np.intersect1d(train,weak).size
            and not np.intersect1d(val,weak).size,
            "Frozen training core IDs overlap validation/weak IDs or are empty")
    protein_path = source("protein_registry")
    by_global = {int(v):i for i,v in enumerate(train)}
    accessions = {}
    eval_proteins = set()
    val_set = set(map(int,val))
    role_counts = Counter()
    with protein_path.open(encoding="utf-8-sig",newline="") as stream:
        total = 0
        for i,r in enumerate(csv.DictReader(stream)):
            require(int(r["protein_idx"])==i, "Protein registry is not in global-ID order")
            total += 1
            role_counts[r["role"]] += 1
            if i in val_set:
                require(r["role"]=="core", f"Held-out core row {i} has role {r['role']}")
            if i in val_set or r["role"] in ("valid", "ind_test"):
                eval_proteins.add(r["protein_id"])
            if i in by_global:
                require(r["role"]=="core" and r["protein_id"] and r["protein_id"] not in accessions,
                        f"Non-core/empty/duplicate protein at global index {i}")
                if "dataset_mode" in r:
                    require(r["dataset_mode"]=="train", f"Core registry row is not train: {i}")
                accessions[r["protein_id"]] = by_global[i]
    require(total==n and len(accessions)==len(train), "Protein registry does not cover every training core row")
    overlap = set(accessions).intersection(eval_proteins)
    # This is an ID-level property of the archived corpus; even if IDs collide,
    # only distinct, verified training-source rows contribute gold here.
    split_info = {"training_core_global_ids":len(train), "validation_global_ids":len(val),
                  "training_weak_global_ids":len(weak), "registry_role_counts":dict(role_counts),
                  "test_or_validation_ids_present_in_registry":len(eval_proteins),
                  "train_overlap_with_evaluation_ids_in_registry":len(overlap),
                  "registry_overlap_scope":"exact protein IDs only for roles present in training registry; not a sequence-homology or global train/test audit",
                  "seen_mask_with_positive_core_support":int(np.count_nonzero(seen & (counts>0))),
                  "seen_mask_with_zero_core_support":int(np.count_nonzero(seen & (counts==0))),
                  "unseen_mask_with_zero_core_support":int(np.count_nonzero((~seen) & (counts==0)))}
    gp = source("task_registry")
    with gp.open(encoding="utf-8-sig",newline="") as stream:
        go_rows=list(csv.DictReader(stream,delimiter="\t"))
    require(len(go_rows)==n_go and all(int(row["go_idx"])==i for i,row in enumerate(go_rows)), "GO registry order differs")
    inputs = [go_id(r.get("input_go_id") or r["go_id"]) for r in go_rows]
    canonical = [go_id(r["go_id"]) for r in go_rows]
    require(len(set(inputs))==n_go, "Duplicate raw classifier GO ID")
    return (train, ptr, idx, counts, inputs, canonical, accessions, gp, sources, split_info)


def frozen_ontology(args, registry_path, inputs, canonical, sources):
    gg = args.gg_manifest or next((p for p in paths_for(registry_path.with_name("gg_relations_manifest.json"), args)
                                    if p.is_file()), registry_path.with_name("gg_relations_manifest.json"))
    if gg.is_file():
        info = json.loads(gg.read_text())
        require(info.get("task")==args.task and info.get("num_go_terms")==len(inputs),
                f"{gg}: build manifest does not describe the frozen GO axes")
        present_axes = {}
        for field, axis in (("input_go_ids_sha256", inputs), ("go_ids_sha256", canonical)):
            if field in info:
                require(info[field]==ordered_sha(axis), f"{gg}: wrong {field}")
                present_axes[field] = info[field]
        if not present_axes and not args.obo:
            raise ValueError(f"{gg}: no ordered GO IDs recorded; identify the historical --obo explicitly")
        if not info.get("ontology_sha256") and not args.obo:
            raise ValueError(f"{gg}: missing ontology_sha256; identify the historical --obo explicitly")
        if args.obo is None and not info.get("ontology_source"):
            raise ValueError(f"{gg}: missing ontology_source; supply --obo to locate the recorded OBO")
        original_hash = info.get("ontology_sha256")
        if args.obo is not None:
            obo = args.obo
        else:
            hint = Path(info["ontology_source"])
            locations = paths_for(hint, args, gg.parent)
            # Some old GG builds saved a path relative to the build-time working directory.
            for root in (args.project_root, args.data_root):
                locations.extend([root / "esm_models" / hint.name, root / hint.name])
            obo = select_matching(locations, original_hash, "graph builder's historical OBO")
        if args.obo_sha256 and original_hash:
            require(original_hash==args.obo_sha256,"Provided OBO hash conflicts with the original build")
        if original_hash or args.obo_sha256:
            verify(obo, original_hash or args.obo_sha256)
        sources["gg_relations_manifest"]={"path":str(gg.resolve()),"sha256":sha(gg),
                                          "verified_ordered_axis_digests":present_axes}
        status = ("matched_original_graph_builder_ontology_hash_and_ordered_registry" if original_hash and present_axes
                  else "external_snapshot_with_partial_original_graph_builder_identity")
    else:
        if args.gg_manifest or not args.obo:
            raise FileNotFoundError(f"{gg}; without the original relation manifest, explicitly identify the historical --obo")
        obo = args.obo
        if args.obo_sha256:
            verify(obo,args.obo_sha256)
        status = "explicit_snapshot_without_original_graph_builder_manifest"
    sources["obo"]={"path":str(obo.resolve()),"sha256":sha(obo),"verification":status}
    return obo


def build_dag(obo, task):
    records, aliases = read_obo(obo)
    namespace = NAMESPACE[task]
    names = sorted(t for t,x in records.items() if t.startswith("GO:") and x.namespace==namespace and not x.obsolete)
    require(ASPECT_ROOT[task] in names, f"{obo} does not contain the active {task} ontology root")
    id_for = {t:i for i,t in enumerate(names)}
    parents = []
    children_remaining = np.zeros(len(names), dtype=np.int64)
    cross = 0
    for term in names:
        direct = set()
        for raw in records[term].parents:
            pid = aliases.get(raw,raw)
            if not pid.startswith("GO:"):
                cross += 1
                continue
            require(pid in records, f"{obo}: absent parent {pid} of {term}; a complete ontology is required")
            rec = records[pid]
            require(bool(rec.namespace), f"{obo}: cannot establish namespace of parent {pid} of {term}")
            if rec.namespace!=namespace:
                cross += 1
                continue
            require(not rec.obsolete and pid in id_for, f"{obo}: obsolete/unusable parent {pid} of {term}")
            direct.add(id_for[pid])
        pp = tuple(sorted(direct))
        parents.append(pp)
        for parent in pp: children_remaining[parent] += 1
    leaves = deque(i for i,n in enumerate(children_remaining) if n==0)
    order = []
    while leaves:
        node = leaves.popleft()
        order.append(node)
        for parent in parents[node]:
            children_remaining[parent] -= 1
            if not children_remaining[parent]: leaves.append(parent)
    require(len(order)==len(names), f"{obo}: within-aspect is_a/part_of graph has a cycle")
    require(not parents[id_for[ASPECT_ROOT[task]]], "Unexpected within-aspect parents of GO root")
    return names, id_for, records, aliases, parents, order, cross


def registry_targets(raw_ids, canonical_ids, node_index, records, aliases, task):
    logical, missing = [], []
    for raw, frozen in zip(raw_ids, canonical_ids):
        raw_primary = aliases.get(raw, raw)
        term = aliases.get(frozen, frozen)
        candidate = records.get(term)
        status = None
        if candidate is None:
            status = "absent_from_obo"
        elif candidate.obsolete:
            status = "obsolete_without_active_frozen_mapping"
        elif candidate.namespace != NAMESPACE[task]:
            status = "wrong_namespace"
        elif raw_primary != term:
            # build_gg_relations can replace an obsolete raw term by its unique
            # active replacement. Check the original OBO relation for this case.
            original = records.get(raw_primary)
            if original is None:
                status = "raw_id_absent_from_obo"
            elif not original.obsolete or term not in {aliases.get(g,g) for g in original.replacements}:
                status = "registry_obo_mapping_conflict"
        logical.append(term)
        missing.append(status)
    targets = np.asarray([node_index[g] if reason is None else -1
                          for g, reason in zip(logical, missing)], dtype=np.int64)
    return logical, missing, targets


def derive(bits, parents, order, task_root):
    """Propagate distinct proteins on the whole ontology, then intersect all direct parents."""
    for q in order:
        for parent in parents[q]:
            bits[parent] |= bits[q]
    counts = [b.bit_count() for b in bits]
    fitted = []
    for q,pp in enumerate(parents):
        n = counts[q]
        if not pp:
            status = "aspect_root" if q==task_root else "no_in_scope_parents"
            fitted.append((n,None,0.0 if q==task_root else None,status))
            continue
        # Intersect the actual sets. Neither parent minimum nor union is equivalent.
        intersection = bits[pp[0]]
        for parent in pp[1:]:
            intersection &= bits[parent]
        d = intersection.bit_count()
        require(n<=d, "Gold closure violates direct-parent conjunction")
        ia = math.log2((d+1)/(n+1))
        status = ("unobserved_parent_context" if d==0 else
                  "unobserved_term_given_observed_parents" if n==0 else "observed")
        fitted.append((n,d,ia,status))
    return fitted


def fit(args):
    train, ptr, idx, raw_counts, inputs, canonical, accessions, registry_path, sources, split_info = load_native(args)
    obo = frozen_ontology(args,registry_path,inputs,canonical,sources)
    if args.extra_train_annotations:
        tsv = args.extra_train_annotations
        sources["extra_train_annotations"] = {
            "path": str(tsv.resolve()), "sha256": sha(tsv),
            "scope": "supplied historical annotations restricted to verified training-core IDs; date and evidence supplied by caller"}
    out = args.out_dir.resolve()
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():
        return reuse_fit(out, args.task, sources)
    names, node, records, aliases, parents, order, cross = build_dag(obo,args.task)
    logical, missing, targets = registry_targets(inputs,canonical,node,records,aliases,args.task)
    # Approx. 1 bit per protein x ontology term, rather than a dense one-byte matrix.
    packed = np.zeros((len(names),(len(train)+7)//8), dtype=np.uint8)
    observed = np.zeros(len(inputs),dtype=np.int64)
    for local, global_idx in enumerate(train):
        lo, hi = ptr[int(global_idx):int(global_idx)+2]
        raw = np.unique(idx[int(lo):int(hi)])
        require(len(raw)>0 and raw.min()>=0 and raw.max()<len(inputs),f"Invalid training gold row {global_idx}")
        observed[raw] += 1
        cols = targets[raw]
        valid = cols[cols>=0]
        packed[valid,local//8] |= np.uint8(1 << (local%8))
    require(np.array_equal(raw_counts,observed), "Recounted training CSR disagrees with frozen core_counts")
    extra_rows = 0
    if args.extra_train_annotations:
        tsv = args.extra_train_annotations
        with tsv.open(encoding="utf-8-sig",newline="") as f:
            reader = csv.DictReader(f,delimiter="\t")
            require({"protein_id","go_id"}<=set(reader.fieldnames or []), f"{tsv}: expected protein_id and go_id TSV headers")
            for r in reader:
                protein, raw = r["protein_id"].strip(), go_id(r["go_id"])
                require(protein in accessions, f"{tsv}:{reader.line_num}: protein absent from frozen training-core IDs")
                go = aliases.get(raw,raw)
                require(go in node, f"{tsv}:{reader.line_num}: GO term absent, obsolete or outside {args.task}: {raw}")
                local = accessions[protein]
                packed[node[go],local//8] |= np.uint8(1 << (local%8))
                extra_rows += 1
    sets = [int.from_bytes(memoryview(row),"little") for row in packed]
    del packed
    estimates=derive(sets,parents,order,node[ASPECT_ROOT[args.task]])
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/"fit"
        stage.mkdir()
        statuses = Counter()
        with (stage/"ia.tsv").open("w") as w, (stage/"ia_audit.tsv").open("w",newline="") as a:
            writer=csv.writer(a,delimiter="\t",lineterminator="\n")
            writer.writerow(("task","go_idx","go_id","canonical_go_id","raw_core_count","propagated_core_count",
                             "all_direct_parents_core_count","n_direct_parents","direct_parents","ia_bits","status"))
            for j,(raw,g,k) in enumerate(zip(inputs,logical,targets)):
                if k<0:
                    n,d,value,status=(None,None,None,missing[j])
                    pp=()
                else:
                    n,d,value,status=estimates[k]
                    pp=[names[p] for p in parents[k]]
                statuses[status]+=1
                if value is not None: w.write(f"{raw}\t{value:.17g}\n")
                row=(args.task,j,raw,g,observed[j],n,d,len(pp),"|".join(pp),value,status)
                writer.writerow("NA" if x is None else x for x in row)
        require(sum(1 for k in targets if k>=0)>0,"No frozen task GO mapped to the ontology")
        audit={"schema":"v096_frozen_core_conditional_ia_v2","task":args.task,"source_files":sources,
               "training_split":split_info,"ordered_raw_go_sha256":ordered_sha(inputs),
               "ordered_canonical_go_sha256":ordered_sha(canonical),
               "ordered_training_core_protein_ids_sha256":ordered_sha(sorted(accessions, key=accessions.__getitem__)),
               "n_training_core":len(train),"n_task_go":len(inputs),"n_active_go_in_aspect_obo":len(names),
               "n_training_positives_in_unmapped_raw_columns":int(observed[targets<0].sum()),
               "n_mapped_raw_go_columns":int(np.count_nonzero(targets>=0)),
               "n_distinct_mapped_active_terms":len(set(targets[targets>=0].tolist())),
               "n_extra_input_rows":extra_rows,"n_cross_namespace_edges_excluded":cross,"status_counts":dict(statuses),
               "scope":"frozen training-core fixed-task prop_annotations, plus any supplied historical extra train memberships",
               "coverage_limitation":"Ancestor closure includes off-axis parents. Gold in off-axis subtrees absent from the source labels cannot be recovered; otherwise-unobserved parent memberships may change fitted IA.",
               "formula":"log2((count(intersection of all direct-parent protein sets)+1)/(count(term protein set)+1))",
               "unit":"bits","pseudocount":1,"relations":["is_a","part_of"],"namespace":NAMESPACE[args.task],
               "root_policy":"canonical aspect root=0; unrelated parentless nodes and unavailable/obsolete IDs omitted",
               "zero_context_policy":"no observed parent conjunction gives prior-only IA=0; retained in ia.tsv and flagged in audit",
               "alias_policy":"pool memberships by canonical live term; export IA keyed by immutable raw task IDs",
               "test_labels_used":False,"weak_labels_used":False,"frequency_check":"raw train-only CSR count equals manifested core_counts for every column"}
        audit["ia_sha256"]=sha(stage/"ia.tsv")
        audit["audit_sha256"]=sha(stage/"ia_audit.tsv")
        (stage/"manifest.json").write_text(json.dumps(audit,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
        try:
            stage.rename(out)
        except OSError:
            if not out.exists():
                raise
            return reuse_fit(out, args.task, sources)
    print(f"{args.task}: {len(train):,} training proteins, {len(inputs):,} GO columns; {dict(statuses)} -> {out}")
    return out / "ia.tsv"


def reuse_fit(out, task, sources):
    """Reuse only a completed, same-input training fit, even across relocated file trees."""
    file = out / "manifest.json"
    if not file.is_file():
        raise FileExistsError(f"{out}: missing completed training IA manifest; select a fresh IA directory")
    m = json.loads(file.read_text(encoding="utf-8"))
    require(m.get("schema") in {"v096_frozen_core_conditional_ia_v1", "v096_frozen_core_conditional_ia_v2"}
            and m.get("task") == task and m.get("pseudocount") == 1
            and m.get("relations") == ["is_a","part_of"] and m.get("unit") == "bits"
            and m.get("test_labels_used") is False and m.get("weak_labels_used") is False,
            f"{out}: existing weights are from another task, fit definition or annotation corpus")
    if m["schema"].endswith("_v1"):
        require(sources["obo"]["verification"] == "matched_original_graph_builder_ontology_hash_and_ordered_registry",
                f"{out}: refit legacy weights with an uncertified OBO in a fresh directory to recheck raw-to-canonical aliases")
    # A byte-identical CSR recovered from the original COO has the same gold.
    diagnostic_sources = {"gold_edge_index", "inverted_manifest"}
    current = {k:v["sha256"] for k,v in sources.items() if k not in diagnostic_sources}
    saved = {k:v.get("sha256") for k,v in m.get("source_files",{}).items() if k not in diagnostic_sources}
    require(current==saved, f"{out}: source hashes of existing IA differ; select a fresh IA directory")
    verify(out / "ia_audit.tsv", m["audit_sha256"])
    result = verify(out / "ia.tsv", m["ia_sha256"])
    print(f"{task}: reused verified train-only IA at {result}")
    return result


def fit_for_task(task, output_dir, project_root, data_root, manifest=None, obo=None,
                 gg_manifest=None, extra_train_annotations=None):
    """Return ia.tsv after fitting or checking a matching completed train-only fit."""
    if task not in FROZEN:
        raise ValueError(f"Unknown task {task!r}")
    def optional(p):
        return Path(p).expanduser().resolve() if p is not None else None
    opts = argparse.Namespace(task=task, out_dir=Path(output_dir),
        project_root=Path(project_root).expanduser().resolve(), data_root=Path(data_root).expanduser().resolve(),
        manifest=optional(manifest), obo=optional(obo), gg_manifest=optional(gg_manifest),
        obo_sha256=None, extra_train_annotations=optional(extra_train_annotations))
    return fit(opts)



def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task",choices=tuple(FROZEN),required=True)
    p.add_argument("--out-dir",type=Path,required=True,help="New directory for ia.tsv, ia_audit.tsv and manifest.json")
    p.add_argument("--project-root",type=Path,default=Path.cwd())
    p.add_argument("--data-root",type=Path,default=ORIGINAL_DATA)
    p.add_argument("--manifest",type=Path,help="Relocated copy of the archived v096 unified dataset manifest")
    p.add_argument("--gg-manifest",type=Path,help="Relocated gg_relations_manifest.json (default beside frozen task registry)")
    p.add_argument("--obo",type=Path,help="Historical GO OBO; by default use the original graph build manifest's ontology_source")
    p.add_argument("--obo-sha256",help="Optional expected file digest for --obo")
    p.add_argument("--extra-train-annotations",type=Path,help="Optional historical, within-aspect protein_id/go_id TSV on archived training-core proteins, including off-axis labels")
    fit(p.parse_args(argv))


if __name__=="__main__":
    main()
