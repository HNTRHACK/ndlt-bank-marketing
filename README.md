# NDLT + Quantum Kernel Alignment on Imbalanced Data

From-scratch implementation of the **Next-Depth Lookahead Tree (NDLT)**, tested on the UCI Bank Marketing dataset (~12% positive class), plus a quantum kernel analysis of class separation.

## Problem
Decision trees are greedy: they pick the best split now, without looking ahead. On imbalanced data this favours the majority class. NDLT scores each split by its own quality **and** how well its children can be split next.

## Results (F1, mean of 3 seeds, `duration` removed)

| Model | F1 |
|---|---|
| ExtraTrees | 0.345 |
| Random Forest | 0.342 |
| **NDLT (w2 = 0.7)** | **0.330** |
| Decision Tree | 0.322 |
| NDLT (no lookahead, w2 = 1) | 0.312 |

- NDLT beats a single decision tree, but not ensembles.
- Lookahead gives a small, inconsistent gain.
- The simulated 6-qubit quantum kernel shows no advantage over classical kernels.

![results](results.png)

## Run
```
pip install -r requirements.txt
python run_experiment.py              # downloads the dataset from UCI
python run_experiment.py --synthetic  # quick smoke test
```

## Files
- `ndlt.py` - NDLT tree (lookahead split scoring)
- `quantum_kernel.py` - NumPy-simulated ZZ feature map kernel + kernel alignment
- `run_experiment.py` - benchmark + quantum analysis; writes CSVs and `results.png`

## Limitations
- Lookahead scores unsplittable child nodes as perfectly pure, which can favour bad splits.
- Only 3 seeds; no class weighting or threshold tuning yet.
- `duration` is dropped because it leaks the outcome.

## References
- Lee, Kim & Lee, *Next-Depth Lookahead Tree*, arXiv:2509.15143
- UCI Bank Marketing dataset (id 222)
