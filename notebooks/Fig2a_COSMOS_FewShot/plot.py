"""Render Fig2a_COSMOS_FewShot and place the figures and the audit table alongside this script."""
from pathlib import Path
import sys

if __name__ == "__main__":
    shared = Path(__file__).resolve().parents[1] / "_fig2a_v096"
    sys.path.insert(0, str(shared))
    from run_group import run_group

    run_group(__file__, [('cosmos_fewshot_all_candidates', 'all'), ('cosmos_fewshot_exclude_direct', 'all')], include_imports=False)
