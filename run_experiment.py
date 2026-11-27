"""Paper-protocol benchmark (Lee, Kim & Lee 2025, arXiv:2509.15143) + Quantum Kernel Alignment analysis.

  python run_experiment.py                   # Bank Marketing from UCI (id 222), quick settings
  python run_experiment.py --csv bank-full.csv
  python run_experiment.py --synthetic       # smoke test
  python run_experiment.py --seeds 10 --w2 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 --beta 3 --gamma 5   # full paper grid (slow)

Protocol (paper Sec. 3.2): 70/30 split, missing->0, categorical->numeric, default-parameter baselines
(DT, ExtraTrees, RF, XGBoost, LightGBM), NDLT depth 10, r_t=1, delta=0.99, F1 (primary) + accuracy.
Unlike the paper we KEEP `duration` only if --keep_duration is passed (it leaks the outcome).
"""
import argparse, json, time
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import f1_score, accuracy_score, average_precision_score

from ndlt import NDLT
import quantum_kernel as qk


def load(a):
    if a.synthetic:
        from sklearn.datasets import make_classification
        X, y = make_classification(5000, 16, n_informative=8, weights=[0.88], flip_y=0.03, class_sep=0.8, random_state=0)
        return pd.DataFrame(X), pd.Series(y)
    if a.csv:
        df = pd.read_csv(a.csv, sep=None, engine="python"); return df.drop(columns="y"), (df["y"] == "yes").astype(int)
    from ucimlrepo import fetch_ucirepo
    d = fetch_ucirepo(id=222)
    return d.data.features, (d.data.targets.iloc[:, 0] == "yes").astype(int)


def prep(X, keep_duration):
    if not keep_duration:
        X = X.drop(columns=[c for c in ["duration"] if c in X.columns])
    return pd.get_dummies(X, dtype=float).fillna(0).values


def baselines(seed):
    m = {"DT": DecisionTreeClassifier(random_state=seed),
         "Extrees": ExtraTreesClassifier(random_state=seed, n_jobs=-1),
         "RF": RandomForestClassifier(random_state=seed, n_jobs=-1)}
    try:
        from xgboost import XGBClassifier; m["XGb"] = XGBClassifier(random_state=seed, verbosity=0)
    except ImportError:
        m["GBDT(sklearn)"] = GradientBoostingClassifier(random_state=seed)
    try:
        from lightgbm import LGBMClassifier; m["LGBM"] = LGBMClassifier(random_state=seed, verbose=-1)
    except ImportError:
        pass
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv"); ap.add_argument("--synthetic", action="store_true"); ap.add_argument("--keep_duration", action="store_true")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--w2", type=float, nargs="+", default=[0.5, 0.7, 0.9, 1.0])
    ap.add_argument("--beta", type=int, nargs="+", default=[3]); ap.add_argument("--gamma", type=int, nargs="+", default=[5])
    ap.add_argument("--depth", type=int, default=10); ap.add_argument("--delta", type=float, default=0.99)
    ap.add_argument("--min_leaf", type=int, default=5)
    ap.add_argument("--qubits", type=int, default=6); ap.add_argument("--n_q", type=int, default=400); ap.add_argument("--qka_iters", type=int, default=60)
    a = ap.parse_args()

    Xdf, y = load(a); X = prep(Xdf, a.keep_duration); y = y.values
    print(f"data {X.shape}, positive rate {y.mean():.3f}", flush=True)

    # ------------- Part 1: paper-protocol benchmark -------------
    rows = []
    for seed in range(a.seeds):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
        for name, mdl in baselines(seed).items():
            p = mdl.fit(Xtr, ytr).predict(Xte)
            rows.append(dict(model=name, seed=seed, F1=f1_score(yte, p), Acc=accuracy_score(yte, p)))
        for b in a.beta:
            for g in a.gamma:
                for w2 in a.w2:
                    t0 = time.time()
                    m = NDLT(max_depth=a.depth, min_samples_leaf=a.min_leaf, beta=b, gamma=g, delta=a.delta, w2=w2, random_state=seed).fit(Xtr, ytr)
                    p = m.predict(Xte)
                    rows.append(dict(model=f"NDLT(b={b},g={g},w2={w2})", seed=seed, F1=f1_score(yte, p), Acc=accuracy_score(yte, p)))
                    print(f"seed {seed} NDLT b={b} g={g} w2={w2}: F1={rows[-1]['F1']:.3f} ({time.time()-t0:.0f}s)", flush=True)
    R = pd.DataFrame(rows)
    T = R.groupby("model")[["F1", "Acc"]].agg(["mean", "std"]).round(4)
    print("\n", T.to_string()); T.to_csv("results_benchmark.csv")

    # ------------- Part 2: Quantum Kernel Alignment -------------
    seed = 0
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    b, g = a.beta[-1], a.gamma[-1]; w2 = a.w2[len(a.w2) // 2]
    ndlt = NDLT(max_depth=3, min_samples_leaf=20, beta=b, gamma=g, delta=a.delta, w2=w2, random_state=seed).fit(Xtr, ytr)
    cart = DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=0).fit(Xtr, ytr)
    gb = GradientBoostingClassifier(n_estimators=50, max_depth=3, subsample=0.8, random_state=0).fit(Xtr, ytr)

    rng = np.random.default_rng(seed)
    sub = np.unique(np.r_[rng.choice(len(Xtr), min(a.n_q, len(Xtr)), replace=False), rng.choice(np.where(ytr == 1)[0], 10, replace=False)])
    Xs, ys = Xtr[sub], ytr[sub]                   # natural imbalance preserved
    sc = StandardScaler().fit(Xtr); pca = PCA(a.qubits, random_state=0).fit(sc.transform(Xtr))
    mm = MinMaxScaler((0, np.pi)).fit(pca.transform(sc.transform(Xtr)))
    Q = np.clip(mm.transform(pca.transform(sc.transform(Xs))), 0, np.pi)
    print(f"\nquantum subsample {len(ys)} pts, {ys.sum()} positive, {a.qubits} qubits")

    K_q = qk.quantum_kernel(Q); w, _ = qk.train_qka(Q, ys, maxiter=a.qka_iters)
    K_qka = qk.quantum_kernel(Q, weights=w); K_rbf = qk.rbf_kernel(Q); K_lin = Q @ Q.T
    kers = {"Quantum ZZ (untrained)": K_q, "Quantum ZZ (QKA-trained)": K_qka, "Classical RBF": K_rbf, "Classical linear": K_lin}
    kt = pd.DataFrame([dict(kernel=k, centered_KTA=qk.centered_alignment(K, ys), MMD2=qk.mmd2(K, ys)) for k, K in kers.items()]).round(4)
    print("\nClass separation under imbalance:\n", kt.to_string(index=False)); kt.to_csv("results_kernel_alignment.csv", index=False)

    parts = {"CART (greedy) d=3": cart.apply(Xs), f"NDLT d=3 (w2={w2})": ndlt.apply(Xs), "GBDT tree #1": gb.estimators_[0, 0].apply(Xs.astype(np.float32))}
    pr = []
    for k, lv in parts.items():
        Kp = (lv[:, None] == lv[None, :]).astype(float)
        pr.append(dict(partition=k, leaves=len(np.unique(lv)), label_alignment=qk.centered_alignment(Kp, ys),
                       quantum_alignment=qk.centered_alignment_kernels(Kp, K_qka), rbf_alignment=qk.centered_alignment_kernels(Kp, K_rbf)))
    pt = pd.DataFrame(pr).round(4); print("\nPartition alignment:\n", pt.to_string(index=False)); pt.to_csv("results_partition_alignment.csv", index=False)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    T["F1"]["mean"].plot.barh(ax=ax[0], xerr=T["F1"]["std"]); ax[0].set_title("F1 (mean ± std over seeds)")
    kt.set_index("kernel")["centered_KTA"].plot.bar(ax=ax[1], rot=25, color="tab:purple"); ax[1].set_title("Centered kernel-target alignment")
    pt.set_index("partition")[["label_alignment", "quantum_alignment"]].plot.bar(ax=ax[2], rot=20); ax[2].set_title("Partitions vs labels / quantum kernel")
    plt.tight_layout(); plt.savefig("results.png", dpi=130)
    print("saved results_*.csv, results.png")


if __name__ == "__main__":
    main()
