# NDLT + Quantum Kernel Alignment on Bank Marketing

Task 5: Non-greedy tree partitioning on imbalanced data
Paper: Next-Depth Lookahead Tree (Lee, Kim, Lee; arXiv 2509.15143) | Data: UCI Bank Marketing (id 222)

## Run
    pip install -r requirements.txt           # add xgboost lightgbm for the paper's baselines
    python run_experiment.py                  # downloads dataset; quick settings (3 seeds)
    python run_experiment.py --csv bank-full.csv
    python run_experiment.py --synthetic      # smoke test
    # full paper grid (slow, pure-Python tree):
    python run_experiment.py --seeds 10 --w2 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 --beta 1 3 --gamma 3 5

## Files
- `ndlt.py` - faithful NDLT: G_upper (Eq.1), G_lower = min(GL,GR)+0.5(GL+GR) (Eq.2),
  E_total = G_upper*w1*w2 + (G_lower+eps)*(1-w1)*(1-w2), w1 = (1-e_bar)*delta^depth (Eq.3), argmin split (Eq.4).
  Parameters: max_depth, min_samples_leaf, r_t, gamma (thresholds/feature), beta (top features), delta, w2, eps.
- `quantum_kernel.py` - NumPy statevector ZZ-feature-map fidelity kernel, centered kernel-target alignment,
  MMD, and QKA training (learn per-feature scaling that maximizes alignment).
- `run_experiment.py` - Part 1: paper protocol (70/30 split, default-parameter DT/ExtraTrees/RF/XGB/LGBM,
  NDLT over w2/beta/gamma, F1 + accuracy, mean/std over seeds). Part 2: quantum vs classical kernel alignment
  and tree-partition alignment (NDLT vs CART vs GBDT tree). Writes CSVs + results.png.

## Notes
- `duration` is dropped by default (it leaks the outcome; the paper does not mention dropping it). Use --keep_duration to match the paper exactly.
- Paper ambiguity: "keep top candidates per f" is implemented as every admissible threshold (<= gamma) of each top-beta feature.
- w2 = 1 removes the lookahead term (NDLT then behaves like a restricted-threshold greedy tree) - a useful ablation.
- The lower-node term uses absolute (not size-weighted) child impurity, so it can favor splits that peel off tiny pure
  children. On some data low w2 hurts F1; report this honestly and sweep w2.
- QKA is an analysis tool for class separation (400-sample subsample, 6 PCA qubits), not the classifier.
- Not implemented: the paper's optional "fixed split regime" (Sec. 2.6).
