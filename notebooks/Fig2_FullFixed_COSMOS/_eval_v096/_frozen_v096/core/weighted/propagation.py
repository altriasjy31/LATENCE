"""Optional max propagation of scores through a frozen, namespace-specific GO DAG.

The output keeps the original fixed columns. Off-axis terms may connect them,
but cannot introduce a predicted column or a positive label.
"""
from __future__ import annotations

import gzip
import hashlib
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


NAMESPACE = {"mf": "molecular_function", "bp": "biological_process", "cc": "cellular_component"}
GO = re.compile(r"GO[:_](\d{7})", re.I)


def go_id(value):
    if isinstance(value, bytes):
        value = value.decode("ascii")
    match = GO.fullmatch(str(value).strip())
    if not match:
        raise ValueError(f"Invalid GO ID: {value!r}")
    return "GO:" + match[1]


def obo_identifier(value):
    """Allow identifiers from imported, out-of-scope OBO ontologies."""
    if value.upper().startswith(("GO:", "GO_")):
        return go_id(value)
    if not re.fullmatch(r"[a-zA-Z][\w.-]*:[^\s!{}]+", value):
        raise ValueError(f"Invalid OBO identifier: {value!r}")
    return value


@dataclass
class Term:
    id: str = ""
    namespace: str = ""
    aliases: list[str] = field(default_factory=list)
    parents: list[str] = field(default_factory=list)
    replacements: list[str] = field(default_factory=list)
    obsolete: bool = False


def read_obo(path):
    terms = {}
    aliases = {}
    term = None

    def record():
        if term is None:
            return
        if not term.id or term.id in terms:
            raise ValueError(f"{path}: missing or duplicate [Term] ID {term.id!r}")
        terms[term.id] = term
        for alt in term.aliases:
            if alt in aliases and aliases[alt] != term.id:
                raise ValueError(f"{path}: alt_id {alt} occurs on both {aliases[alt]} and {term.id}")
            aliases[alt] = term.id

    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        for index, raw in enumerate(stream, 1):
            line = raw.strip()
            if line.startswith("[") and line.endswith("]"):
                record()
                term = Term() if line == "[Term]" else None
                continue
            if term is None or not line or line.startswith("!"):
                continue
            key, sep, payload = line.partition(":")
            if not sep or key not in {"id", "namespace", "alt_id", "is_a", "relationship",
                                      "is_obsolete", "replaced_by"}:
                continue
            fields = payload.split("!", 1)[0].split("{", 1)[0].split()
            if not fields:
                raise ValueError(f"{path}:{index}: empty {key}")
            if key == "id":
                if term.id:
                    raise ValueError(f"{path}:{index}: multiple id fields in a term")
                term.id = obo_identifier(fields[0])
            elif key == "namespace":
                term.namespace = fields[0]
            elif key == "alt_id":
                term.aliases.append(obo_identifier(fields[0]))
            elif key == "is_obsolete":
                term.obsolete = fields[0] == "true"
            elif key == "replaced_by":
                term.replacements.append(obo_identifier(fields[0]))
            elif key == "is_a":
                term.parents.append(obo_identifier(fields[0]))
            elif fields[0] in {"part_of", "BFO:0000050"}:
                if len(fields) < 2:
                    raise ValueError(f"{path}:{index}: missing part_of target")
                term.parents.append(obo_identifier(fields[1]))
    record()
    overlap = set(terms).intersection(aliases)
    if overlap:
        raise ValueError(f"{path}: a primary GO ID also appears as an alt_id: {min(overlap)}")
    if not terms:
        raise ValueError(f"{path}: no GO [Term] stanzas")
    return terms, aliases


@dataclass
class OntologyPlan:
    axis: tuple[str, ...]
    edges: tuple[tuple[int, int], ...]  # (child, parent), leaves before ancestors
    provenance: dict

    def _matrix(self, values, name):
        arr = np.asarray(values)
        if arr.ndim != 2 or arr.shape[1] != len(self.axis):
            raise ValueError(f"{name}: expected protein × {len(self.axis)} fixed GO columns; got {arr.shape}")
        return arr

    def validate_gold(self, labels):
        gold = self._matrix(labels, "labels")
        if gold.dtype != np.bool_:
            if gold.dtype.kind not in "iuf":
                raise ValueError("Frozen labels must be binary")
            for start in range(0, len(gold), 128):
                block = gold[start:start+128]
                if not np.all((block == 0) | (block == 1)):
                    raise ValueError("Frozen labels must be binary")
        if not self.edges:
            return
        # F order makes each subsequent per-term scan contiguous.
        by_term = np.asfortranarray(gold, dtype=bool)
        for child, parent in self.edges:
            violation = by_term[:, child] > by_term[:, parent]
            if np.any(violation):
                row = int(np.argmax(violation))
                raise ValueError(
                    f"Frozen prop_annotations violate the requested ontology closure: "
                    f"protein row {row} has {self.axis[child]} but lacks ancestor {self.axis[parent]}. "
                    "Check the OBO snapshot, is_a/part_of policy, and frozen labels. "
                    "Gold was not modified."
                )

    def apply(self, scores):
        arr = self._matrix(scores, "scores")
        if not self.edges:
            return arr
        if arr.dtype.kind not in "iuf":
            raise ValueError("Scores must be numeric")
        result = np.array(arr, copy=True, order="F")
        for child, parent in self.edges:
            np.maximum(result[:, parent], result[:, child], out=result[:, parent])
        return result


def ontology_plan(obo_path, task, go_ids):
    """Build the frozen plan once per task. None selects native (unpropagated) scores."""
    key = str(task).lower()
    if key not in NAMESPACE:
        raise ValueError(f"Unknown GO task {task!r}")
    ns = NAMESPACE[key]
    axis = tuple(go_id(v) for v in go_ids)
    if not axis or len(set(axis)) != len(axis):
        raise ValueError("Frozen GO axis is empty or contains duplicate IDs")
    provenance = {"policy": "none", "task": key, "namespace": ns, "n_fixed_columns": len(axis)}
    if obo_path is None:
        return OntologyPlan(axis, (), provenance)
    path = Path(obo_path)
    terms, aliases = read_obo(path)
    axis_idx = {}
    alias_map = {}
    for idx, raw in enumerate(axis):
        primary = aliases.get(raw, raw)
        term = terms.get(primary)
        if not term:
            raise ValueError(f"{path}: frozen column {idx}, {raw} is absent from the OBO. "
                             "Use the OBO corresponding to the frozen GO axis. All columns "
                             "must resolve, including zero-weight and zero-positive columns.")
        if term.obsolete:
            hint = ", ".join(term.replacements) or "unspecified"
            raise ValueError(f"{path}: frozen {raw} resolves to obsolete {primary} "
                             f"(replaced_by: {hint}); check the ontology snapshot and mapping")
        if term.namespace != ns:
            raise ValueError(f"{path}: frozen {raw} has namespace {term.namespace!r}, expected {ns!r}")
        if primary in axis_idx:
            raise ValueError(f"Frozen columns {axis[axis_idx[primary]]} and {raw} both resolve "
                             f"to {primary}. Check duplicate aliases before evaluating.")
        axis_idx[primary] = idx
        if primary != raw:
            alias_map[raw] = primary

    # Only the ancestor subgraph of the fixed columns can influence them.
    parents = {}
    skipped_cross = set()
    todo = list(axis_idx)
    while todo:
        node = todo.pop()
        if node in parents:
            continue
        selected = set()
        for raw in terms[node].parents:
            parent = aliases.get(raw, raw)
            if not parent.startswith("GO:"):
                skipped_cross.add((node, parent))
                continue
            term = terms.get(parent)
            if term is None:
                raise ValueError(f"{path}: ancestor {raw} referenced by {node} has no [Term] record")
            if not term.namespace and not term.obsolete:
                raise ValueError(f"{path}: ancestor {parent} of {node} is missing its namespace")
            if term.namespace and term.namespace != ns:
                skipped_cross.add((node, parent))
                continue
            if term.obsolete:
                raise ValueError(f"{path}: active term {node} refers to obsolete ancestor {parent}")
            selected.add(parent)
        parents[node] = selected
        todo.extend(selected.difference(parents))

    children = {node: [] for node in parents}
    degree = {node: len(values) for node, values in parents.items()}
    for child, values in parents.items():
        for parent in values:
            children[parent].append(child)
    order = []
    queue = deque(sorted(node for node, n in degree.items() if not n))
    while queue:
        node = queue.popleft()
        order.append(node)
        for child in sorted(children[node]):
            degree[child] -= 1
            if not degree[child]:
                queue.append(child)
    if len(order) != len(parents):
        example = next(n for n, d in degree.items() if d)
        raise ValueError(f"{path}: cyclic is_a/part_of ancestor subgraph near {example}")

    # The nearest fixed columns along each upward path are sufficient. Further
    # fixed ancestors receive the value when that intermediate column is visited.
    frontier = {}
    incoming_edges = {}
    for node in order:
        projected = set()
        for parent in parents[node]:
            projected.update(frontier[parent])
        if node in axis_idx:
            col = axis_idx[node]
            incoming_edges[col] = tuple(sorted(projected))
            frontier[node] = (col,)
        else:
            frontier[node] = tuple(sorted(projected))
    edges = tuple((axis_idx[node], parent) for node in reversed(order) if node in axis_idx
                  for parent in incoming_edges[axis_idx[node]])
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    provenance.update(policy="max_descendant_score", relations=["is_a", "part_of"],
                      obo_path=str(path.resolve()), obo_sha256=h.hexdigest(),
                      n_off_axis_ancestors=len(order)-len(axis), n_projected_edges=len(edges),
                      n_excluded_cross_namespace_edges=len(skipped_cross), axis_aliases=alias_map)
    return OntologyPlan(axis, edges, provenance)
