#!/usr/bin/env python3
"""Prepare, check, predict and evaluate the frozen LATENCE v096 Dark–Weak benchmark."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from dw_io import METHODS, NS, Settings, load_input, open_tsv, prepare, score_info, table_writer
from predict_adapters import predict, preflight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    sub = parser.add_subparsers(dest='command', required=True)
    for command in ('prepare', 'preflight', 'predict', 'evaluate'):
        p = sub.add_parser(command)
        p.add_argument('--tasks', nargs='+', choices=tuple(NS), default=list(NS))
        if command != 'prepare':
            p.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
        if command == 'preflight':
            p.add_argument('--out', type=Path)
        if command == 'evaluate':
            p.add_argument('--out', type=Path)
            p.add_argument('--ks', nargs='+', type=int, default=[10, 50, 100])
            p.add_argument('--min-test-positive', nargs='+', type=int, default=[1, 3])
            p.add_argument('--retrieval-only', action='store_true')
            p.add_argument('--allow-partial', action='store_true')
            p.add_argument('--common-scored', action='store_true')
            p.add_argument('--full-cohort', action='store_true',
                           help='Rank all frozen T0 candidates per GO and evaluate the broader IPR references')
            p.add_argument('--max-macro-cells', type=int, default=20_000_000)
    args = parser.parse_args()
    args.config = args.config.resolve()
    config = Settings(args.config)
    tasks = tuple(dict.fromkeys(args.tasks))
    if args.command == 'prepare':
        prepare(config, tasks)
        return 0
    methods = tuple(dict.fromkeys(args.methods))
    if args.command == 'evaluate':
        from dw_evaluate import run
        out = args.out.resolve() if args.out else config.run / 'evaluation'
        run(config, tasks, methods, out, tuple(sorted(set(args.ks))),
            tuple(sorted(set(args.min_test_positive))), args.retrieval_only, args.allow_partial,
            args.common_scored, args.max_macro_cells, full_cohort=args.full_cohort)
        return 0
    if args.command == 'predict':
        failures = 0
        for task in tasks:
            for method in methods:
                try:
                    predict(args.config, config, task, method)
                except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
                    print(f'{task}\t{method}\tNOT_EXPORTED\t{exc}', file=sys.stderr, flush=True)
                    failures += 1
        return int(failures > 0)
    output = args.out or config.run / 'preflight.tsv'
    output.parent.mkdir(parents=True, exist_ok=True)
    with open_tsv(output, 'wt') as stream:
        writer = table_writer(stream, ('task', 'method', 'query_status', 'status', 'detail'))
        for task in tasks:
            try:
                load_input(config, task)
                query_status = 'prepared'
            except (OSError, ValueError, KeyError) as exc:
                query_status = f'not_prepared: {exc}'
            for method in methods:
                dest = config.pred_dir(task, method)
                if dest.exists():
                    try:
                        score_info(config, task, method, dest)
                        status, detail = 'existing_export', [str(dest)]
                    except (OSError, ValueError, KeyError) as exc:
                        status, detail = 'incompatible_export', [str(exc)]
                else:
                    status, detail = preflight(config, task, method)
                message = ' | '.join(detail)
                writer.writerow(dict(task=task, method=method, query_status=query_status,
                                     status=status, detail=message))
                print(f'{task}\t{method}\t{query_status}\t{status}\t{message}', flush=True)
    print(output)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(1)
