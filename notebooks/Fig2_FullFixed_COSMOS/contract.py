import csv
import gzip
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
sys.path.insert(0, str(HERE / '_eval_v096'))
TASKS = ('mf', 'bp', 'cc')
METHODS = ('LATENCE', 'InterLabelGO', 'MZSGO', 'ENGINE', 'COSMOS')
DATA_ROOT = Path('/home/dataset-assist-0/datafile/latence-dataset')
BASE_RUNS = {'mf': ('run_20261203T061248Z_0c0dceaa', 8160),
             'bp': ('run_20261202T143941Z_209cb400', 9600),
             'cc': ('run_20261203T061605Z_11bf00c1', 4080)}


def rows(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as stream:
        yield from csv.DictReader(stream, delimiter='\t')


def write_rows(path, records):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'wt', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys(), delimiter='\t', lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)
