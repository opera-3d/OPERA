"""Seed filter of the run directories <runs>/<obj>/in0_s<seed>: export, preflight and the 2D evaluation of one task must
only touch the runs of the seeds that task's GPU model is bound to (TRELLIS.2 output differs between GPU models).

parse_seeds('2') / parse_seeds('0,1') / parse_seeds('0 1') -> {2} / {0, 1}; '' or None -> None (all runs, the default).
"""
import os
import re


def parse_seeds(spec):
    if spec is None or not str(spec).strip():
        return None
    return {int(x) for x in re.split(r'[,\s]+', str(spec).strip()) if x}


def run_seed(run_dir):
    m = re.search(r'_s(\d+)$', os.path.basename(os.path.normpath(run_dir)))
    return int(m.group(1)) if m else None


def selected(run_dir, seeds):
    """True when no filter is set, or the run directory name ends in _s<seed> with seed in `seeds`."""
    return seeds is None or run_seed(run_dir) in seeds
