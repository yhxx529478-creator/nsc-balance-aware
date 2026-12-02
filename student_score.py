"""Primary course interface: permutation-referenced excess penalty, lambda=0.5."""
import importlib.util
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"course_starter"))
_SPEC=importlib.util.spec_from_file_location("primary_excess_implementation",ROOT/"src/excess_score.py")
_METHOD=importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_METHOD)
SELECTED_LAMBDA=0.5

def score(config):
    """Return the unchanged, development-selected excess-adjacency score."""
    return _METHOD.excess_score(config,SELECTED_LAMBDA)

def ablation(config):
    """Remove the random-order reference at the same fixed coefficient."""
    return _METHOD.adjacent_score(config,SELECTED_LAMBDA)
