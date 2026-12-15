"""Scoring reuses the paper's own functions from src/experiments/gate2_c3_equivalence.py (paired_boot, best_col, clamp, tag)."""
import importlib
import sys


def load_paper_scoring(project_root):
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    return importlib.import_module("src.experiments.gate2_c3_equivalence")
