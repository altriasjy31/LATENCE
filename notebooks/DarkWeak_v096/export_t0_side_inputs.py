#!/usr/bin/env python3
"""Export InterPro and accession lookup tables from the original trusted T0 protein pickle."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from dw_io import (NS, Settings, file_record, ids_valid, jsonwrite, publish_dir, read_tsv,
                   sequence_hash, table_writer)


def tokens(value):
    if isinstance(value, str):
        return re.findall(r'[A-Za-z0-9._-]+', value)
    if value is None or pd.api.types.is_scalar(value) and pd.isna(value):
        return []
    return [str(item) for item in value]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--table', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--tasks', nargs='+', choices=tuple(NS), default=list(NS))
    parser.add_argument('--protein-field', default='proteins')
    parser.add_argument('--sequence-field', default='sequences')
    parser.add_argument('--ipr-field', default='interpros')
    parser.add_argument('--accession-field', default='accessions')
    args = parser.parse_args()
    settings = Settings(args.config)
    hashes = {}
    seen_tasks = []
    for task in args.tasks:
        path = settings.input_dir(task) / 'sequence_sha256.tsv'
        if path.is_file():
            hashes.update({r['protein_id']: r['sequence_sha256'] for r in read_tsv(path)})
            seen_tasks.append(task)
    if not hashes:
        raise ValueError('Run dark_weak.py prepare for the requested domains first')
    table = pd.read_pickle(args.table)
    keys = [args.protein_field, args.sequence_field, args.ipr_field, args.accession_field]
    if not all(k in table for k in keys):
        raise KeyError(f'{args.table}: expected T0 table fields {keys}')
    picked = table.loc[table[args.protein_field].astype(str).isin(hashes), keys]
    ids = ids_valid(picked[args.protein_field].astype(str).tolist(), args.table)
    if set(ids) != set(hashes):
        raise ValueError(f'T0 protein table missing query IDs: {sorted(set(hashes) - set(ids))[:8]}')
    with publish_dir(args.out) as dest:
        domain, accession = dest/'domains.tsv', dest/'accessions.tsv'
        with domain.open('w', encoding='utf-8', newline='') as fd, accession.open(
                'w', encoding='utf-8', newline='') as fa:
            domains = table_writer(fd, ('protein_id', 'interpros'))
            accessions = table_writer(fa, ('protein_id', 'accession'))
            for p, seq, ipr, acc in picked.itertuples(index=False, name=None):
                p = str(p)
                if sequence_hash(str(seq).strip().upper()) != hashes[p]:
                    raise ValueError(f'{p}: input table sequence differs from T0 query')
                if ipr is None or pd.api.types.is_scalar(ipr) and pd.isna(ipr):
                    raise ValueError(f'{p}: unknown InterPro coverage, supply an explicit empty record if verified')
                values = tokens(ipr)
                if any(not re.fullmatch(r'IPR\d{6}', v) for v in values):
                    raise ValueError(f'{p}: invalid InterPro IDs in {values}')
                domains.writerow({'protein_id': p, 'interpros': ';'.join(dict.fromkeys(values))})
                for a in dict.fromkeys(tokens(acc)):
                    accessions.writerow({'protein_id': p, 'accession': a})
        jsonwrite(dest / 't0_feature_manifest.json', {
            'schema': 'latence-dark-weak-t0-feature-tables-v1', 'query_tasks': seen_tasks,
            'historical_source': file_record(args.table), 'n_query_ids': len(hashes),
            'files': {p.name: file_record(p)['sha256'] for p in (domain, accession)},
        })
    print(args.out)


if __name__ == '__main__':
    main()
