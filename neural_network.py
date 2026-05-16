"""
Q1: Feedforward Neural Network with Backpropagation — From Scratch
==================================================================
Supports configurable architecture, SGD/mini-batch, multiple activations.
Uses only NumPy for all computations.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

np.random.seed(2024)

# ──────────────────────────────────────────────────────────────────
#  Activation Functions
# ──────────────────────────────────────────────────────────────────

def act_sigmoid(z):
    z_clipped = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z_clipped))

def act_sigmoid_grad(z):
    s = act_sigmoid(z)
    return s * (1.0 - s)

def act_tanh(z):
    return np.tanh(z)

def act_tanh_grad(z):
    return 1.0 - np.tanh(z)**2

def act_relu(z):
    return np.maximum(0.0, z)

def act_relu_grad(z):
    return (z > 0).astype(np.float64)

def act_identity(z):
    return z

def act_identity_grad(z):
    return np.ones_like(z)

ACT_REGISTRY = {
    'sigmoid':  (act_sigmoid,  act_sigmoid_grad),
    'tanh':     (act_tanh,     act_tanh_grad),
    'relu':     (act_relu,     act_relu_grad),
    'identity': (act_identity, act_identity_grad),
}


# ──────────────────────────────────────────────────────────────────
#  Loss Functions
# ──────────────────────────────────────────────────────────────────

def binary_crossentropy(pred, target):
    eps = 1e-12
    pred = np.clip(pred, eps, 1 - eps)
    return -np.mean(target * np.log(pred) + (1 - target) * np.log(1 - pred))

def binary_crossentropy_grad(pred, target):
    eps = 1e-12
    pred = np.clip(pred, eps, 1 - eps)
    n = target.shape[1]
    return (-(target / pred) + (1 - target) / (1 - pred)) / n

def mean_squared_error(pred, target):
    return np.mean((pred - target) ** 2)

def mean_squared_error_grad(pred, target):
    return 2.0 * (pred - target) / target.size


# ──────────────────────────────────────────────────────────────────
#  Weight Initialisation (Glorot Uniform)
# ──────────────────────────────────────────────────────────────────

def glorot_init(fan_in, fan_out, rng):
    bound = np.sqrt(6.0 / (fan_in + fan_out))
    return rng.uniform(-bound, bound, size=(fan_out, fan_in))


# ──────────────────────────────────────────────────────────────────
#  Core Network Class
# ──────────────────────────────────────────────────────────────────

class FeedforwardNet:
    """
    Configurable feedforward neural network trained via backpropagation.

    Parameters
    ----------
    topology     : list[int]  — layer sizes, e.g. [2, 4, 4, 1]
    act_names    : list[str]  — activation per transition, e.g. ['relu','relu','sigmoid']
    task         : 'binary' | 'regression'
    step_size    : float      — learning rate
    random_state : int
    """

    def __init__(self, topology, act_names, task='binary',
                 step_size=0.05, random_state=42):
        assert len(act_names) == len(topology) - 1
        self.topology   = topology
        self.act_names  = act_names
        self.task       = task
        self.step_size  = step_size
        self._rng       = np.random.default_rng(random_state)

        # Initialise weights + biases
        self.W = []
        self.b = []
        for i in range(len(topology) - 1):
            fin, fout = topology[i], topology[i + 1]
            self.W.append(glorot_init(fin, fout, self._rng))
            self.b.append(np.zeros((fout, 1)))

        # Loss
        if task == 'binary':
            self._loss     = binary_crossentropy
            self._loss_der = binary_crossentropy_grad
        else:
            self._loss     = mean_squared_error
            self._loss_der = mean_squared_error_grad

    # ── Forward pass ──────────────────────────────────────────────
    def _forward(self, X):
        """X: (features, samples). Returns output; caches intermediates."""
        self._cache_Z = []
        self._cache_A = [X]
        a = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = W @ a + b
            fn, _ = ACT_REGISTRY[self.act_names[i]]
            a = fn(z)
            self._cache_Z.append(z)
            self._cache_A.append(a)
        return a

    # ── Backward pass ─────────────────────────────────────────────
    def _backward(self, y_true):
        """y_true: (1, samples). Returns (grad_W, grad_b) lists."""
        n_samples = y_true.shape[1]
        gW, gb = [], []

        # Output layer delta
        out_delta = self._loss_der(self._cache_A[-1], y_true)
        _, d_fn = ACT_REGISTRY[self.act_names[-1]]
        delta = out_delta * d_fn(self._cache_Z[-1])

        for layer in reversed(range(len(self.W))):
            gW.insert(0, (delta @ self._cache_A[layer].T) / n_samples)
            gb.insert(0, delta.mean(axis=1, keepdims=True))
            if layer > 0:
                _, d_fn = ACT_REGISTRY[self.act_names[layer - 1]]
                delta = (self.W[layer].T @ delta) * d_fn(self._cache_Z[layer - 1])

        return gW, gb

    # ── Single optimisation step ──────────────────────────────────
    def _update(self, X_batch, y_batch):
        self._forward(X_batch)
        gW, gb = self._backward(y_batch)
        for i in range(len(self.W)):
            self.W[i] -= self.step_size * gW[i]
            self.b[i] -= self.step_size * gb[i]

    # ── Inference ─────────────────────────────────────────────────
    def predict(self, X):
        return self._forward(X)

    # ── Metrics ───────────────────────────────────────────────────
    def _metrics(self, X, y):
        yhat = self.predict(X)
        loss = self._loss(yhat, y)
        if self.task == 'binary':
            acc = np.mean((yhat >= 0.5) == y)
        else:
            ss_res = np.sum((y - yhat) ** 2)
            ss_tot = np.sum((y - y.mean()) ** 2) + 1e-15
            acc = 1.0 - ss_res / ss_tot   # R²
        return float(loss), float(acc)

    # ── Main training loop ────────────────────────────────────────
    def train(self, Xtr, ytr, Xte, yte,
              n_epochs=2000, batch_sz=None, verbose=True):
        n = Xtr.shape[1]
        log = {k: [] for k in ['tr_loss','te_loss','tr_acc','te_acc']}

        for ep in range(1, n_epochs + 1):
            # Full-batch or mini-batch
            if batch_sz is None or batch_sz >= n:
                self._update(Xtr, ytr)
            else:
                perm = self._rng.permutation(n)
                for start in range(0, n, batch_sz):
                    idx = perm[start:start + batch_sz]
                    self._update(Xtr[:, idx], ytr[:, idx])

            trl, tra = self._metrics(Xtr, ytr)
            tel, tea = self._metrics(Xte, yte)
            log['tr_loss'].append(trl); log['te_loss'].append(tel)
            log['tr_acc'].append(tra);  log['te_acc'].append(tea)

            if verbose and ep % 500 == 0:
                print(f"  Ep {ep:4d} | tr_loss={trl:.4f} te_loss={tel:.4f} "
                      f"tr_acc={tra:.4f} te_acc={tea:.4f}")

        return log


# ──────────────────────────────────────────────────────────────────
#  Dataset Generators
# ──────────────────────────────────────────────────────────────────

def build_xor_data(n_samples=2000, noise_sigma=0.05, seed=7):
    rng = np.random.default_rng(seed)
    raw = rng.integers(0, 2, (n_samples, 2)).astype(float)
    noisy = raw + rng.normal(0, noise_sigma, raw.shape)
    labels = (raw[:, 0] != raw[:, 1]).astype(float).reshape(1, -1)
    return noisy.T, labels            # (2, N), (1, N)

def build_cosine_data(n_samples=2000, noise_sigma=0.05, seed=7):
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(-np.pi, np.pi, n_samples)
    x2 = rng.uniform(-np.pi, np.pi, n_samples)
    y  = np.cos(x1) + rng.normal(0, noise_sigma, n_samples)
    X  = np.stack([x1, x2], axis=0)      # (2, N)
    return X, y.reshape(1, -1)

def train_test_partition(X, y, test_frac=0.2, seed=3):
    n = X.shape[1]
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    cut = int(n * (1 - test_frac))
    return (X[:, idx[:cut]], y[:, idx[:cut]],
            X[:, idx[cut:]], y[:, idx[cut:]])


# ──────────────────────────────────────────────────────────────────
#  Plotting Utility
# ──────────────────────────────────────────────────────────────────

def draw_training_curves(log, title, savepath):
    epochs = range(1, len(log['tr_loss']) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(epochs, log['tr_loss'], color='#1565c0', lw=1.8, label='Train')
    ax1.plot(epochs, log['te_loss'], color='#c62828', lw=1.8, ls='--', label='Test')
    ax1.set(xlabel='Epoch', ylabel='Loss', title=f'{title} — Loss')
    ax1.legend(); ax1.grid(alpha=0.25)

    ax2.plot(epochs, log['tr_acc'], color='#1565c0', lw=1.8, label='Train')
    ax2.plot(epochs, log['te_acc'], color='#c62828', lw=1.8, ls='--', label='Test')
    ax2.set(xlabel='Epoch', ylabel='Acc / R²', title=f'{title} — Metric')
    ax2.legend(); ax2.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(savepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → {savepath}")


# ──────────────────────────────────────────────────────────────────
#  Experiment Runner
# ──────────────────────────────────────────────────────────────────

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'plots')
os.makedirs(OUT, exist_ok=True)

def run_xor():
    print("\n=== XOR EXPERIMENTS ===")
    Xall, yall = build_xor_data(n_samples=2000)
    Xtr, ytr, Xte, yte = train_test_partition(Xall, yall)

    # Base model — mini-batch SGD
    net = FeedforwardNet([2, 8, 6, 1], ['relu', 'relu', 'sigmoid'],
                          task='binary', step_size=0.05)
    log = net.train(Xtr, ytr, Xte, yte, n_epochs=3000,
                    batch_sz=32, verbose=True)
    draw_training_curves(log, 'XOR – Base Model', f'{OUT}/xor_base.png')
    trl, tra = float(log['tr_loss'][-1]), float(log['tr_acc'][-1])
    tel, tea = float(log['te_loss'][-1]), float(log['te_acc'][-1])
    print(f"\n  FINAL  tr_loss={trl:.4f}  tr_acc={tra:.4f}  "
          f"te_loss={tel:.4f}  te_acc={tea:.4f}")

    # (iv) Vary n — deterministic GD
    print("\n--- Vary n (deterministic GD) ---")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    final_acc = {}
    for ax, n_size in zip(axes, [300, 1000, 3000]):
        Xn, yn = build_xor_data(n_samples=n_size)
        Xntr, yntr, Xnte, ynte = train_test_partition(Xn, yn)
        m = FeedforwardNet([2, 8, 6, 1], ['relu','relu','sigmoid'],
                           task='binary', step_size=0.05, random_state=99)
        lg = m.train(Xntr, yntr, Xnte, ynte,
                     n_epochs=2000, batch_sz=None, verbose=False)
        ax.plot(lg['tr_loss'], color='#1565c0', label='Train')
        ax.plot(lg['te_loss'], color='#c62828', ls='--', label='Test')
        ax.set(title=f'n={n_size}', xlabel='Epoch', ylabel='BCE Loss')
        ax.legend(); ax.grid(alpha=0.25)
        final_acc[n_size] = float(lg['te_acc'][-1])
        print(f"  n={n_size:5d}  te_acc={final_acc[n_size]:.4f}")
    plt.suptitle('XOR – Effect of Dataset Size (Deterministic GD)', fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUT}/xor_vary_n.png', dpi=150); plt.close()

    # (v) Vary batch size — SGD
    print("\n--- Vary batch_size (SGD, n=2000) ---")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, bs in zip(axes, [8, 64, 512]):
        m = FeedforwardNet([2, 8, 6, 1], ['relu','relu','sigmoid'],
                           task='binary', step_size=0.05, random_state=77)
        lg = m.train(Xtr, ytr, Xte, yte,
                     n_epochs=2000, batch_sz=bs, verbose=False)
        ax.plot(lg['tr_loss'], color='#1565c0', label='Train')
        ax.plot(lg['te_loss'], color='#c62828', ls='--', label='Test')
        ax.set(title=f'batch={bs}', xlabel='Epoch', ylabel='BCE Loss')
        ax.legend(); ax.grid(alpha=0.25)
        print(f"  batch={bs:4d}  te_acc={float(lg['te_acc'][-1]):.4f}")
    plt.suptitle('XOR – Effect of Batch Size (SGD)', fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUT}/xor_vary_batch.png', dpi=150); plt.close()


def run_cosine():
    print("\n=== COSINE APPROXIMATION ===")
    Xall, yall = build_cosine_data(n_samples=2000)
    Xtr, ytr, Xte, yte = train_test_partition(Xall, yall)

    net = FeedforwardNet([2, 32, 16, 4, 1],
                          ['tanh', 'tanh', 'tanh', 'identity'],
                          task='regression', step_size=0.008)
    log = net.train(Xtr, ytr, Xte, yte, n_epochs=4000,
                    batch_sz=64, verbose=True)
    draw_training_curves(log, 'Cosine – Base Model', f'{OUT}/cosine_base.png')
    print(f"\n  FINAL  tr_loss={log['tr_loss'][-1]:.4f}  "
          f"tr_R2={log['tr_acc'][-1]:.4f}  "
          f"te_loss={log['te_loss'][-1]:.4f}  "
          f"te_R2={log['te_acc'][-1]:.4f}")

    # Vary n
    print("\n--- Vary n (deterministic GD) ---")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, n_sz in zip(axes, [300, 1000, 4000]):
        Xn, yn = build_cosine_data(n_samples=n_sz)
        Xntr, yntr, Xnte, ynte = train_test_partition(Xn, yn)
        m = FeedforwardNet([2, 32, 16, 4, 1],
                           ['tanh','tanh','tanh','identity'],
                           task='regression', step_size=0.008, random_state=55)
        lg = m.train(Xntr, yntr, Xnte, ynte,
                     n_epochs=4000, batch_sz=None, verbose=False)
        ax.plot(lg['tr_loss'], color='#1565c0', label='Train')
        ax.plot(lg['te_loss'], color='#c62828', ls='--', label='Test')
        ax.set(title=f'n={n_sz}', xlabel='Epoch', ylabel='MSE'); ax.legend()
        print(f"  n={n_sz:5d}  te_R2={float(lg['te_acc'][-1]):.4f}")
    plt.suptitle('Cosine – Effect of n (Deterministic GD)', fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUT}/cosine_vary_n.png', dpi=150); plt.close()

    # Vary batch size
    print("\n--- Vary batch_size (SGD) ---")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    Xall2, yall2 = build_cosine_data(n_samples=2000)
    Xtr2, ytr2, Xte2, yte2 = train_test_partition(Xall2, yall2)
    for ax, bs in zip(axes, [16, 128, 512]):
        m = FeedforwardNet([2, 32, 16, 4, 1],
                           ['tanh','tanh','tanh','identity'],
                           task='regression', step_size=0.008, random_state=33)
        lg = m.train(Xtr2, ytr2, Xte2, yte2,
                     n_epochs=4000, batch_sz=bs, verbose=False)
        ax.plot(lg['tr_loss'], color='#1565c0', label='Train')
        ax.plot(lg['te_loss'], color='#c62828', ls='--', label='Test')
        ax.set(title=f'batch={bs}', xlabel='Epoch', ylabel='MSE'); ax.legend()
        print(f"  batch={bs:4d}  te_R2={float(lg['te_acc'][-1]):.4f}")
    plt.suptitle('Cosine – Effect of Batch Size (SGD)', fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{OUT}/cosine_vary_batch.png', dpi=150); plt.close()


if __name__ == '__main__':
    run_xor()
    run_cosine()
    print("\nQ1 done.")
