"""
optimizers.py — Gradient optimisers (SGD, Momentum, Nesterov, AdaGrad,
                RMSProp, Adam, Muon) implemented from scratch in NumPy.
"""
import numpy as np


class SGDOptimizer:
    def __init__(self, lr=0.01):
        self.lr = lr

    def step(self, params, grads):
        return [p - self.lr * g for p, g in zip(params, grads)]


class MomentumOptimizer:
    def __init__(self, lr=0.01, beta=0.9):
        self.lr, self.beta = lr, beta
        self.velocity = None

    def step(self, params, grads):
        if self.velocity is None:
            self.velocity = [np.zeros_like(p) for p in params]
        updated, new_v = [], []
        for p, g, v in zip(params, grads, self.velocity):
            vn = self.beta * v + self.lr * g
            new_v.append(vn)
            updated.append(p - vn)
        self.velocity = new_v
        return updated


class NesterovOptimizer:
    """Nesterov Accelerated Gradient."""
    def __init__(self, lr=0.01, beta=0.9):
        self.lr, self.beta = lr, beta
        self.velocity = None

    def step(self, params, grads):
        if self.velocity is None:
            self.velocity = [np.zeros_like(p) for p in params]
        updated, new_v = [], []
        for p, g, v in zip(params, grads, self.velocity):
            vn = self.beta * v + self.lr * g
            # look-ahead correction
            p_new = p - (1.0 + self.beta) * vn + self.beta * v
            new_v.append(vn)
            updated.append(p_new)
        self.velocity = new_v
        return updated


class AdaGradOptimizer:
    def __init__(self, lr=0.01, eps=1e-8):
        self.lr, self.eps = lr, eps
        self.G = None

    def step(self, params, grads):
        if self.G is None:
            self.G = [np.zeros_like(p) for p in params]
        updated, new_G = [], []
        for p, g, G in zip(params, grads, self.G):
            Gn = G + g ** 2
            new_G.append(Gn)
            updated.append(p - self.lr / (np.sqrt(Gn) + self.eps) * g)
        self.G = new_G
        return updated


class RMSPropOptimizer:
    def __init__(self, lr=0.01, rho=0.9, eps=1e-8):
        self.lr, self.rho, self.eps = lr, rho, eps
        self.E = None

    def step(self, params, grads):
        if self.E is None:
            self.E = [np.zeros_like(p) for p in params]
        updated, new_E = [], []
        for p, g, E in zip(params, grads, self.E):
            En = self.rho * E + (1 - self.rho) * g ** 2
            new_E.append(En)
            updated.append(p - self.lr / (np.sqrt(En) + self.eps) * g)
        self.E = new_E
        return updated


class AdamOptimizer:
    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, beta1, beta2, eps
        self.m = self.v = None
        self.t = 0

    def step(self, params, grads):
        if self.m is None:
            self.m = [np.zeros_like(p) for p in params]
            self.v = [np.zeros_like(p) for p in params]
        self.t += 1
        updated, nm, nv = [], [], []
        for p, g, m, v in zip(params, grads, self.m, self.v):
            mn = self.b1 * m + (1 - self.b1) * g
            vn = self.b2 * v + (1 - self.b2) * g ** 2
            mhat = mn / (1 - self.b1 ** self.t)
            vhat = vn / (1 - self.b2 ** self.t)
            updated.append(p - self.lr * mhat / (np.sqrt(vhat) + self.eps))
            nm.append(mn); nv.append(vn)
        self.m, self.v = nm, nv
        return updated


class MuonOptimizer:
    """
    Muon (Momentum + Orthogonalisation) — Kosson et al. 2024.
    Applies a Newton-Schulz orthogonalisation step to the momentum buffer
    before each update, encouraging orthogonal weight update directions.
    """
    def __init__(self, lr=0.02, beta=0.95, ns_steps=5):
        self.lr, self.beta, self.ns = lr, beta, ns_steps
        self.momentum = None

    @staticmethod
    def _ns_ortho(G, steps):
        """Approximate orthogonal projection via Newton-Schulz iterations."""
        if G.ndim < 2:
            return G
        nrm = np.linalg.norm(G) + 1e-9
        X = G / nrm
        if X.shape[0] > X.shape[1]:
            X = X.T
            transposed = True
        else:
            transposed = False
        a, b, c = 3.4445, -4.7750, 2.0315
        for _ in range(steps):
            A = X @ X.T
            X = a * X + (b * A + c * A @ A) @ X
        if transposed:
            X = X.T
        return X

    def step(self, params, grads):
        if self.momentum is None:
            self.momentum = [np.zeros_like(p) for p in params]
        updated, nm = [], []
        for p, g, m in zip(params, grads, self.momentum):
            mn = self.beta * m + (1 - self.beta) * g
            orth = self._ns_ortho(mn, self.ns)
            scale = (max(p.shape[0], p.shape[-1]) /
                     min(p.shape[0], p.shape[-1])) ** 0.5 if p.ndim >= 2 else 1
            updated.append(p - self.lr * scale * orth)
            nm.append(mn)
        self.momentum = nm
        return updated


OPTIM_MAP = {
    'sgd':        SGDOptimizer,
    'momentum':   MomentumOptimizer,
    'nesterov':   NesterovOptimizer,
    'adagrad':    AdaGradOptimizer,
    'rmsprop':    RMSPropOptimizer,
    'adam':       AdamOptimizer,
    'muon':       MuonOptimizer,
}
