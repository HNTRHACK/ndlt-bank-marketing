"""Next-Depth Lookahead Tree (NDLT) - faithful implementation of Lee, Kim & Lee, arXiv:2509.15143.

Per node (Alg. 2):
  1. sample features at ratio r_t; build up to gamma thresholds per feature (quantiles/midpoints)
  2. G_upper(f,s) = weighted Gini of the split (Eq. 1); keep best per feature, retain top-beta features
  3. candidates = the gamma thresholds of the beta retained features; e_bar = mean G_upper over them
  4. for each candidate: G_lower via one-step localized search in each child (Eq. 2)
        G_lower = min(Gmin_L, Gmin_R) + 0.5 * (Gmin_L + Gmin_R)
  5. E_total = G_upper*w1*w2 + (G_lower+eps)*(1-w1)*(1-w2),   w1 = (1-e_bar)*delta^depth   (Eq. 3)
  6. split on argmin E_total (Eq. 4)

Interpretation note: the paper's "keep top candidates per f" is ambiguous. Here every admissible
threshold (<= gamma) of each top-beta feature is a lookahead candidate, so beta and gamma both
matter, matching the paper's ablation ("gamma = thresholds per feature examined by the lookahead").
"""
import numpy as np


class NDLT:
    def __init__(self, max_depth=10, min_samples_leaf=5, rt=1.0, gamma=5, beta=3,
                 delta=0.99, w2=0.7, eps=1e-6, class_weight=None, random_state=0):
        self.max_depth, self.min_samples_leaf, self.rt = max_depth, min_samples_leaf, rt
        self.gamma, self.beta, self.delta, self.w2, self.eps = gamma, beta, delta, w2, eps
        self.class_weight, self.random_state = class_weight, random_state

    # ---------- helpers ----------
    def _thresholds(self, x):
        u = np.unique(x)
        if len(u) < 2:
            return np.empty(0)
        if len(u) - 1 <= self.gamma:
            return (u[:-1] + u[1:]) / 2
        q = np.quantile(x, np.linspace(0, 1, self.gamma + 2)[1:-1])
        return np.unique(q)

    def _split_imp(self, x, w, w1, t):
        """Weighted Gini of split x<=t (SplitImpurity). Returns (G, n_left, n_right) or None."""
        m = x <= t
        nl = int(m.sum()); nr = len(x) - nl
        if nl < self.min_samples_leaf or nr < self.min_samples_leaf:
            return None
        wl, wl1 = w[m].sum(), w1[m].sum()
        wr, wr1 = w.sum() - wl, w1.sum() - wl1
        if wl <= 0 or wr <= 0:
            return None
        pl, pr = wl1 / wl, wr1 / wr
        return (wl * 2 * pl * (1 - pl) + wr * 2 * pr * (1 - pr)) / (wl + wr), nl, nr

    def _side_min(self, idx, top_feats, rng):
        """ComputeSideMinImpurity: one-step localized search inside a child."""
        if len(idx) < 2 * self.min_samples_leaf:
            return 0.0
        k = max(1, int(round(self.rt * len(top_feats))))
        F = rng.choice(top_feats, size=k, replace=False)
        w, w1 = self.w_[idx], self.w1_[idx]
        best = np.inf
        for f in F:
            x = self.X_[idx, f]
            for t in self._thresholds(x):
                r = self._split_imp(x, w, w1, t)
                if r is not None and r[0] < best:
                    best = r[0]
        return 0.0 if np.isinf(best) else best

    # ---------- build ----------
    def _leaf(self, idx):
        w = self.w_[idx]
        node = {"p": self.w1_[idx].sum() / max(w.sum(), 1e-12), "leaf": self._nl}
        self._nl += 1
        return node

    def _build(self, idx, d):
        y = self.y_[idx]
        if y.min() == y.max() or len(idx) <= self.min_samples_leaf or d >= self.max_depth:
            return self._leaf(idx)
        rng, w, w1 = self.rng_, self.w_[idx], self.w1_[idx]
        d_feats = self.X_.shape[1]
        k = max(1, int(round(self.rt * d_feats)))
        Fs = rng.choice(d_feats, size=k, replace=False)
        per_feat = {}                      # f -> list of (G, t)
        for f in Fs:
            x = self.X_[idx, f]
            for t in self._thresholds(x):
                r = self._split_imp(x, w, w1, t)
                if r is not None:
                    per_feat.setdefault(f, []).append((r[0], t))
        if not per_feat:
            return self._leaf(idx)
        ranked = sorted(per_feat, key=lambda f: min(g for g, _ in per_feat[f]))[: self.beta]
        cands = [(f, t, g) for f in ranked for g, t in per_feat[f]]
        e_bar = float(np.mean([g for _, _, g in cands]))
        w1d = max(0.0, (1 - e_bar)) * self.delta ** d
        top_feats = np.array(ranked)
        best, best_E = None, np.inf
        for f, t, g_up in cands:
            m = self.X_[idx, f] <= t
            if self.w2 >= 1.0:             # E_total reduces to G_upper*w1: no lookahead needed
                gl = gr = 0.0
            else:
                gl, gr = self._side_min(idx[m], top_feats, rng), self._side_min(idx[~m], top_feats, rng)
            g_low = min(gl, gr) + 0.5 * (gl + gr)
            E = g_up * w1d * self.w2 + (g_low + self.eps) * (1 - w1d) * (1 - self.w2)
            if E < best_E:
                best, best_E = (f, t), E
        f, t = best
        m = self.X_[idx, f] <= t
        return {"f": int(f), "t": float(t), "p": self.w1_[idx].sum() / max(w.sum(), 1e-12),
                "l": self._build(idx[m], d + 1), "r": self._build(idx[~m], d + 1)}

    def fit(self, X, y):
        self.X_ = np.asarray(X, float); self.y_ = np.asarray(y).astype(int)
        self.rng_ = np.random.default_rng(self.random_state)
        if self.class_weight == "balanced":
            self.w_ = (len(self.y_) / (2 * np.bincount(self.y_, minlength=2)))[self.y_]
        else:
            self.w_ = np.ones(len(self.y_))
        self.w1_ = self.w_ * self.y_
        self._nl = 0
        self.tree_ = self._build(np.arange(len(self.y_)), 0)
        self.n_leaves_ = self._nl
        del self.X_, self.y_, self.w_, self.w1_
        return self

    # ---------- inference ----------
    def _walk(self, X, node, idx, out, key):
        if "f" not in node:
            out[idx] = node[key]; return
        m = X[idx, node["f"]] <= node["t"]
        self._walk(X, node["l"], idx[m], out, key); self._walk(X, node["r"], idx[~m], out, key)

    def predict_proba1(self, X):
        X = np.asarray(X, float); out = np.zeros(len(X))
        self._walk(X, self.tree_, np.arange(len(X)), out, "p"); return out

    def predict(self, X):
        return (self.predict_proba1(X) >= 0.5).astype(int)   # majority label, as in the paper

    def apply(self, X):
        X = np.asarray(X, float); out = np.zeros(len(X), int)
        self._walk(X, self.tree_, np.arange(len(X)), out, "leaf"); return out
