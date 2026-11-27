"""Pure-NumPy statevector simulation of a ZZ-feature-map quantum kernel + QKA.

No Qiskit/PennyLane needed. Works for up to ~10 qubits.
Kernel: K(x, y) = |<phi(x)|phi(y)>|^2   (fidelity quantum kernel)
"""
import numpy as np
from scipy.optimize import minimize


def _hadamard_all(psi, n):
    psi = psi.reshape((psi.shape[0],) + (2,) * n)
    for q in range(n):
        a = np.take(psi, 0, axis=q + 1)
        b = np.take(psi, 1, axis=q + 1)
        psi = np.stack([(a + b), (a - b)], axis=q + 1) / np.sqrt(2)
    return psi.reshape(psi.shape[0], -1)


def _z_table(n):
    idx = np.arange(2 ** n)
    bits = (idx[:, None] >> np.arange(n - 1, -1, -1)) & 1
    return 1 - 2 * bits  # (2^n, n) values of +1/-1


def feature_states(X, reps=2, weights=None):
    """ZZFeatureMap-style circuit: [H, RZ(x_i), ZZ((pi-x_i)(pi-x_j))] x reps."""
    X = np.asarray(X, float)
    if weights is not None:
        X = X * weights
    N, n = X.shape
    Z = _z_table(n)  # (D, n)
    psi = np.zeros((N, 2 ** n), complex)
    psi[:, 0] = 1
    for _ in range(reps):
        psi = _hadamard_all(psi, n)
        phase = X @ Z.T  # (N, D): sum_i x_i z_i
        for i in range(n):
            for j in range(i + 1, n):
                phase = phase + ((np.pi - X[:, i]) * (np.pi - X[:, j]))[:, None] * (Z[:, i] * Z[:, j])[None, :]
        psi = psi * np.exp(-1j * phase)
    return psi


def quantum_kernel(XA, XB=None, reps=2, weights=None):
    SA = feature_states(XA, reps, weights)
    SB = SA if XB is None else feature_states(XB, reps, weights)
    return np.abs(SA @ SB.conj().T) ** 2


def rbf_kernel(X, gamma=None):
    X = np.asarray(X, float)
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    if gamma is None:
        gamma = 1.0 / np.median(d2[d2 > 0])
    return np.exp(-gamma * d2)


def _center(K):
    n = K.shape[0]
    H = np.eye(n) - 1.0 / n
    return H @ K @ H


def centered_alignment(K, y):
    """Centered kernel-target alignment, y in {0,1}. Centering matters under imbalance:
    uncentered alignment is dominated by the majority class."""
    Kc = _center(K)
    Y = _center(np.outer(2.0 * y - 1, 2.0 * y - 1))
    return float((Kc * Y).sum() / (np.linalg.norm(Kc) * np.linalg.norm(Y) + 1e-12))


def centered_alignment_kernels(K1, K2):
    A, B = _center(K1), _center(K2)
    return float((A * B).sum() / (np.linalg.norm(A) * np.linalg.norm(B) + 1e-12))


def mmd2(K, y):
    """Squared MMD between positive and negative class in the quantum feature space."""
    p, n = y == 1, y == 0
    return float(K[np.ix_(p, p)].mean() + K[np.ix_(n, n)].mean() - 2 * K[np.ix_(p, n)].mean())


def train_qka(X, y, reps=2, maxiter=60, seed=0):
    """Quantum Kernel Alignment: learn per-feature scaling w maximizing centered alignment."""
    rng = np.random.default_rng(seed)
    n = X.shape[1]
    w0 = np.ones(n) + 0.05 * rng.standard_normal(n)
    obj = lambda w: -centered_alignment(quantum_kernel(X, reps=reps, weights=w), y)
    res = minimize(obj, w0, method="COBYLA", options={"maxiter": maxiter, "rhobeg": 0.3})
    return res.x, -res.fun
