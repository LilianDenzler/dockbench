"""dockbench — a small TCR-pMHC docking benchmark on top of kinapse.

Modules:
  datasets.py             ATLAS loaders (positives/negatives) + co-folding sequence extraction
  make_atlas_negatives.py 3-tier shuffled-negative generator + binder filter
  build_dataset.py        assemble positives + negatives (+ splits, + sequences) -> manifest.csv
  metrics.py              all metrics + a tiny registry (@complex_metric / @dataset_metric)
  evaluate.py             manifest IO + runner + CLI

See plan.md and docs/datasets.md.
"""
__version__ = "0.2.0"
