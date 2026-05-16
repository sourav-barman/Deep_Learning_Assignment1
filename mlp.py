"""
mlp.py — Flexible Multi-Layer Perceptron with Backpropagation
=============================================================
Supports: configurable topology, activations, losses, optimisers,
          weight initialisation schemes, L1/L2 regularisation,
          early stopping on validation loss.
"""
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from activations import ACT_MAP
from optimizers  import OPTIM_MAP


# ──────────────────────────────────────────────────────────────────
#  Loss Functions
# ──────────────────────────────────────────────────────────────────

def _mse(yhat, y):        return float(np.mean((yhat - y)**2))
def _mse_grad(yhat, y):   return 2.0*(yhat - y) / y.size

def _huber(yhat, y, d=1.0):
    r = yhat - y
    return float(np.mean(np.where(np.abs(r)<=d, 0.5*r**2, d*(np.abs(r)-0.5*d))))
def _huber_grad(yhat, y, d=1.0):
    r = yhat - y
    return np.where(np.abs(r)<=d, r, d*np.sign(r)) / y.size

def _mae(yhat, y):        return float(np.mean(np.abs(yhat - y)))
def _mae_grad(yhat, y):   return np.sign(yhat - y) / y.size

LOSS_MAP = {
    'mse':   (_mse,   _mse_grad),
    'huber': (_huber, _huber_grad),
    'mae':   (_mae,   _mae_grad),
}


# ──────────────────────────────────────────────────────────────────
#  Weight Initialisation
# ──────────────────────────────────────────────────────────────────

def _init(fin, fout, scheme, rng):
    if scheme == 'xavier':
        lim = np.sqrt(6.0 / (fin + fout))
        return rng.uniform(-lim, lim, (fout, fin))
    elif scheme == 'he':
        return rng.normal(0, np.sqrt(2.0/fin), (fout, fin))
    else:
        return rng.normal(0, 0.1, (fout, fin))


# ──────────────────────────────────────────────────────────────────
#  MLP Class
# ──────────────────────────────────────────────────────────────────

class MLP:
    """
    Flexible fully-connected MLP.

    Parameters
    ----------
    layer_sizes    : [n_in, h1, h2, ..., n_out]
    activations    : list of str (one per inter-layer gap)
    loss           : 'mse' | 'huber' | 'mae'
    learning_rate  : float
    optimizer      : key from OPTIM_MAP
    batch_size     : int
    weight_init    : 'xavier' | 'he' | 'random'
    regularization : None | 'l1' | 'l2'
    lambda_reg     : float
    """

    def __init__(self, layer_sizes, activations,
                 loss='mse', learning_rate=0.005,
                 optimizer='adam', batch_size=64,
                 weight_init='xavier', regularization=None,
                 lambda_reg=0.01, seed=42):

        assert len(activations) == len(layer_sizes) - 1
        self.layer_sizes    = layer_sizes
        self.activations    = activations
        self.loss_name      = loss
        self.lr             = learning_rate
        self.opt_name       = optimizer
        self.batch_size     = batch_size
        self.reg_type       = regularization
        self.lambda_reg     = lambda_reg

        rng = np.random.default_rng(seed)
        self.W, self.b = [], []
        for i in range(len(layer_sizes)-1):
            fin, fout = layer_sizes[i], layer_sizes[i+1]
            self.W.append(_init(fin, fout, weight_init, rng))
            self.b.append(np.zeros((fout, 1)))

        self._loss_fn, self._loss_grad = LOSS_MAP[loss]
        opt_cls = OPTIM_MAP[optimizer]
        self._opt = opt_cls(lr=learning_rate)

    # ── Forward ───────────────────────────────────────────────────
    def forward(self, X):
        """X: (n_feat, n_samples)."""
        self._Z, self._A = [], [X]
        a = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = W @ a + b
            fn, _ = ACT_MAP[self.activations[i]]
            a = fn(z)
            self._Z.append(z); self._A.append(a)
        return a

    # ── Backward ──────────────────────────────────────────────────
    def backward(self, X, y):
        n = y.shape[1]
        gW, gb = [], []
        delta = self._loss_grad(self._A[-1], y)
        _, dphi = ACT_MAP[self.activations[-1]]
        delta = delta * dphi(self._Z[-1])
        for i in reversed(range(len(self.W))):
            gw = (delta @ self._A[i].T) / n
            gb_ = delta.mean(axis=1, keepdims=True)
            # Regularisation penalty
            if self.reg_type == 'l2':
                gw += self.lambda_reg * self.W[i] / n
            elif self.reg_type == 'l1':
                gw += self.lambda_reg * np.sign(self.W[i]) / n
            gW.insert(0, gw); gb.insert(0, gb_)
            if i > 0:
                _, dphi = ACT_MAP[self.activations[i-1]]
                delta = (self.W[i].T @ delta) * dphi(self._Z[i-1])
        return gW, gb

    # ── Single optimiser step ─────────────────────────────────────
    def _step(self, Xb, yb):
        self.forward(Xb)
        gW, gb = self.backward(Xb, yb)
        all_p  = self.W + self.b
        all_g  = gW    + gb
        upd    = self._opt.step(all_p, all_g)
        L      = len(self.W)
        self.W = upd[:L]; self.b = upd[L:]

    # ── Metrics ───────────────────────────────────────────────────
    def _r2(self, yhat, y):
        ss_r = float(np.sum((y - yhat)**2))
        ss_t = float(np.sum((y - y.mean())**2)) + 1e-10
        return 1.0 - ss_r / ss_t

    # ── Fit ───────────────────────────────────────────────────────
    def fit(self, X_train, y_train, X_val, y_val, epochs=100):
        n  = X_train.shape[1]
        rng = np.random.default_rng(0)
        log = {k:[] for k in
               ['tr_loss','vl_loss','tr_r2','vl_r2','grad_l1_norm']}
        best_vl, patience, wait = np.inf, 20, 0
        best_snap = ([w.copy() for w in self.W],
                     [b.copy() for b in self.b])

        for ep in range(1, epochs+1):
            perm = rng.permutation(n)
            for s in range(0, n, self.batch_size):
                idx = perm[s:s+self.batch_size]
                self._step(X_train[:, idx], y_train[:, idx])

            yhat_tr = self.forward(X_train)
            yhat_vl = self.forward(X_val)
            tl = self._loss_fn(yhat_tr, y_train)
            vl = self._loss_fn(yhat_vl, y_val)
            log['tr_loss'].append(tl); log['vl_loss'].append(vl)
            log['tr_r2'].append(self._r2(yhat_tr, y_train))
            log['vl_r2'].append(self._r2(yhat_vl, y_val))

            # Gradient norm at layer 0
            nsamp = min(256, n)
            self.forward(X_train[:, :nsamp])
            gW, _ = self.backward(X_train[:, :nsamp],
                                   y_train[:, :nsamp])
            log['grad_l1_norm'].append(float(np.mean(np.abs(gW[0]))))

            # Early stopping
            if vl < best_vl - 1e-5:
                best_vl = vl
                best_snap = ([w.copy() for w in self.W],
                             [b.copy() for b in self.b])
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    self.W, self.b = best_snap
                    break

        self.W, self.b = best_snap
        return log

    def predict(self, X):
        return self.forward(X)

    def score(self, X, y):
        return self._loss_fn(self.forward(X), y)

    def layer_grad_norms(self, X, y):
        """Gradient ‖δ‖ at each layer (for vanishing-grad analysis)."""
        self.forward(X)
        norms = []
        delta = self._loss_grad(self._A[-1], y)
        _, dphi = ACT_MAP[self.activations[-1]]
        delta = delta * dphi(self._Z[-1])
        norms.insert(0, float(np.linalg.norm(delta)))
        for i in reversed(range(len(self.W)-1)):
            _, dphi = ACT_MAP[self.activations[i]]
            delta = (self.W[i+1].T @ delta) * dphi(self._Z[i])
            norms.insert(0, float(np.linalg.norm(delta)))
        return norms
