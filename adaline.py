"""
Q5: ADALINE — Adaptive Linear Neuron (Widrow & Hoff, 1960)
===========================================================
Complete from-scratch implementation.

"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import os

SAVE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'plots')
os.makedirs(SAVE, exist_ok=True)

# ======================================================================
#  SECTION 1 — FROM-SCRATCH UTILITIES 
# ======================================================================

class StandardScaler:
    """
    Zero-mean / unit-variance normalisation.

    Usage
    -----
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_te_scaled = scaler.transform(X_te)
    """

    def __init__(self):
        self.mean_ = None
        self.std_  = None

    def fit(self, X: np.ndarray) -> 'StandardScaler':
        self.mean_ = X.mean(axis=0)
        self.std_  = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0   # avoid division by zero
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        return X * self.std_ + self.mean_


def train_test_split(X: np.ndarray,
                     y: np.ndarray,
                     test_size: float = 0.2,
                     random_state: int = 0):
    """
    Shuffle and split arrays into train / test subsets.

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    rng     = np.random.default_rng(random_state)
    n       = len(X)
    idx     = rng.permutation(n)
    n_test  = int(np.ceil(n * test_size))
    tr_idx  = idx[n_test:]
    te_idx  = idx[:n_test]
    return X[tr_idx], X[te_idx], y[tr_idx], y[te_idx]


class PCA:
    """
    Principal Component Analysis via truncated SVD.

    Parameters
    ----------
    n_components : int   number of principal components to retain
    """

    def __init__(self, n_components: int = 2):
        self.n_components            = n_components
        self.components_             = None   # shape (n_components, n_features)
        self.mean_                   = None
        self.explained_variance_ratio_ = None

    def fit(self, X: np.ndarray) -> 'PCA':
        self.mean_ = X.mean(axis=0)
        Xc         = X - self.mean_
        _, S, Vt   = np.linalg.svd(Xc, full_matrices=False)
        self.components_ = Vt[:self.n_components]
        total_var  = np.sum(S ** 2)
        self.explained_variance_ratio_ = (S[:self.n_components] ** 2) / total_var
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


# ======================================================================
#  SECTION 2 — ADALINE CLASS
# ======================================================================

class Adaline:
    """
    ADALINE: Adaptive LINear Element (Widrow & Hoff, 1960).

    Training rule (online LMS / Widrow-Hoff):
        error  = y_i  -  (w^T x_i + b)
        w     <- w  +  eta * error * x_i
        b     <- b  +  eta * error

    At inference, np.sign(net_input) gives binary classification;
    raw net_input is used for regression.

    Parameters
    ----------
    learning_rate   : float   step size eta
    max_iterations  : int     number of full passes over training data
    """

    def __init__(self, learning_rate: float = 0.005,
                 max_iterations: int = 300):
        self.learning_rate  = learning_rate
        self.max_iterations = max_iterations
        self.weights_       = None
        self.bias_          = 0.0

    # ── private helpers ────────────────────────────────────────────
    def _net_input(self, X: np.ndarray) -> np.ndarray:
        """Continuous linear output: ŷ = X w + b"""
        return X @ self.weights_ + self.bias_

    def _mse(self, X: np.ndarray, y: np.ndarray) -> float:
        """Mean Squared Error on a split."""
        return float(np.mean((y - self._net_input(X)) ** 2))

    # ── fit ────────────────────────────────────────────────────────
    def fit(self, X: np.ndarray, y: np.ndarray) -> dict:
        """
        Train ADALINE with online Widrow-Hoff updates.

        An internal 80/20 split tracks validation MSE without
        touching the held-out test set.

        Parameters
        ----------
        X : (n_samples, n_features)
        y : (n_samples,)

        Returns
        -------
        history : dict  {'train_mse': list, 'val_mse': list}
        """
        n, d  = X.shape
        rng   = np.random.default_rng(2026)
        self.weights_ = rng.normal(0.0, 0.01, d)
        self.bias_    = 0.0

        # Internal 80 / 20 split for loss tracking
        cut          = int(0.8 * n)
        X_tr, y_tr   = X[:cut], y[:cut]
        X_vl, y_vl   = X[cut:], y[cut:]

        history  = {'train_mse': [], 'val_mse': []}
        diverged = False          # early-exit flag for unstable LR

        for epoch in range(self.max_iterations):
            if diverged:
                # Weights have blown up — pad history and stop updating
                history['train_mse'].append(1e6)
                history['val_mse'].append(1e6)
                continue

            # Online update: one sample at a time
            for xi, yi in zip(X_tr, y_tr):
                y_hat = float(np.dot(xi, self.weights_) + self.bias_)

                # ── overflow guard ───────────────────────────────────
                if not np.isfinite(y_hat):
                    self.weights_ = np.zeros_like(self.weights_)
                    self.bias_    = 0.0
                    diverged      = True
                    break

                # ── gradient clipping: cap error to [-10, 10] ────────
                # Prevents a single large-error sample from exploding
                # weights when eta is large (e.g. 1.0 or 10.0).
                error = float(np.clip(yi - y_hat, -10.0, 10.0))

                self.weights_ += self.learning_rate * error * xi
                self.bias_    += self.learning_rate * error

                # Check immediately after update
                if not np.all(np.isfinite(self.weights_)):
                    self.weights_ = np.zeros_like(self.weights_)
                    self.bias_    = 0.0
                    diverged      = True
                    break

            tr_mse = self._mse(X_tr, y_tr)
            vl_mse = self._mse(X_vl, y_vl)
            history['train_mse'].append(tr_mse if np.isfinite(tr_mse) else 1e6)
            history['val_mse'].append(  vl_mse if np.isfinite(vl_mse) else 1e6)

        return history

    # ── inference ──────────────────────────────────────────────────
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Continuous regression output."""
        return self._net_input(X)

    def predict_class(self, X: np.ndarray) -> np.ndarray:
        """Binary ±1 classification via sign(net_input)."""
        return np.sign(self._net_input(X))

    # ── metrics ────────────────────────────────────────────────────
    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Mean Squared Error."""
        return self._mse(X, y)

    def r2_score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Coefficient of determination R²."""
        ss_res = float(np.sum((y - self._net_input(X)) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        return 1.0 - ss_res / ss_tot

    # ── properties ─────────────────────────────────────────────────
    @property
    def coef_(self) -> np.ndarray:
        return self.weights_

    @property
    def intercept_(self) -> float:
        return self.bias_


# ======================================================================
#  SECTION 3 — LOAD & PREPROCESS DATA  (pandas + from-scratch utils)
# ======================================================================

DATA_CSV = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    '..', 'Q4_CampusData', 'campus_life_dataset.csv'
)

df = pd.read_csv(DATA_CSV)

FEATURE_COLS = [
    'day_of_week', 'meal_time', 'meal_type', 'is_weekend', 'class_day',
    'asgn_deadline', 'temperature', 'humidity', 'wind_speed',
    'rain', 'air_quality', 'rising_time', 'sleeping_time'
]
TARGET = 'mess_duration'

X_raw = df[FEATURE_COLS].values.astype(float)
y_raw = df[TARGET].values.astype(float)

# Feature scaling — from-scratch StandardScaler
scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X_raw)

# Target normalisation (zero-mean, unit-std)
y_mean = float(y_raw.mean())
y_std  = float(y_raw.std())
y_norm = (y_raw - y_mean) / y_std

# Train / test split — from-scratch splitter
X_tr, X_te, y_tr, y_te = train_test_split(
    X_scaled, y_norm, test_size=0.2, random_state=5
)
print(f"Train: {X_tr.shape}  |  Test: {X_te.shape}")

# ======================================================================
#  SECTION 4 — PCA 2-D SCATTER  (from-scratch PCA)
# ======================================================================

pca  = PCA(n_components=2)
Xpca = pca.fit_transform(X_scaled)

ev1, ev2 = pca.explained_variance_ratio_
print(f"PCA explained variance: PC-1 = {ev1*100:.1f}%,  PC-2 = {ev2*100:.1f}%")

plt.figure(figsize=(8, 5))
sc = plt.scatter(Xpca[:, 0], Xpca[:, 1],
                 c=y_raw, cmap='plasma', s=5, alpha=0.5)
plt.colorbar(sc, label='Mess Duration (min)')
plt.xlabel(f'PC-1  ({ev1*100:.1f}% var)')
plt.ylabel(f'PC-2  ({ev2*100:.1f}% var)')
plt.title('IIT-H Dataset — PCA 2-D  (coloured by target)', fontweight='bold')
plt.tight_layout()
plt.savefig(f'{SAVE}/adaline_dataset_pca.png', dpi=150)
plt.close()
print("Saved: adaline_dataset_pca.png")

# ======================================================================
#  SECTION 5 — BASE ADALINE  (η = 0.005, 300 epochs)
# ======================================================================

ada     = Adaline(learning_rate=0.005, max_iterations=300)
history = ada.fit(X_tr, y_tr)

te_mse = ada.score(X_te, y_te)
te_r2  = ada.r2_score(X_te, y_te)

# MSE learning curve
plt.figure(figsize=(8, 4))
plt.plot(history['train_mse'], color='#1565c0', lw=1.8, label='Train MSE')
plt.plot(history['val_mse'],   color='#c62828', lw=1.8, ls='--', label='Val MSE')
plt.xlabel('Epoch'); plt.ylabel('MSE  (normalised target)')
plt.title('ADALINE — MSE vs Epoch  (η = 0.005, 300 epochs)', fontweight='bold')
plt.legend(); plt.grid(alpha=0.25); plt.tight_layout()
plt.savefig(f'{SAVE}/adaline_mse_curve.png', dpi=150)
plt.close()
print("Saved: adaline_mse_curve.png")

# ======================================================================
#  SECTION 6 — DECISION BOUNDARY IN PCA 2-D
# ======================================================================

# Project train data to PCA 2-D
X_pca_tr = pca.transform(X_tr)

# Binary labels: +1 = above-median (long stay), -1 = short stay
y_bin_tr = np.where(y_tr >= 0.0, 1.0, -1.0)

ada_2d = Adaline(learning_rate=0.005, max_iterations=300)
ada_2d.fit(X_pca_tr, y_bin_tr)

# Build prediction grid
x1_min, x1_max = Xpca[:, 0].min() - 0.5, Xpca[:, 0].max() + 0.5
x2_min, x2_max = Xpca[:, 1].min() - 0.5, Xpca[:, 1].max() + 0.5
g1, g2 = np.meshgrid(np.linspace(x1_min, x1_max, 300),
                     np.linspace(x2_min, x2_max, 300))
grid   = np.column_stack([g1.ravel(), g2.ravel()])
zz     = np.sign(ada_2d.predict(grid)).reshape(g1.shape)

plt.figure(figsize=(8, 6))
plt.contourf(g1, g2, zz, alpha=0.18, cmap='bwr', levels=[-2, 0, 2])
mask_p = y_bin_tr == 1
mask_n = y_bin_tr == -1
plt.scatter(X_pca_tr[mask_p, 0], X_pca_tr[mask_p, 1],
            c='#1565c0', s=7, alpha=0.5, label='Long stay  (≥ median)')
plt.scatter(X_pca_tr[mask_n, 0], X_pca_tr[mask_n, 1],
            c='#c62828', s=7, alpha=0.5, label='Short stay (< median)')
plt.xlabel('PC-1'); plt.ylabel('PC-2')
plt.title('ADALINE — Decision Boundary  (PCA 2-D)', fontweight='bold')
plt.legend(fontsize=8); plt.tight_layout()
plt.savefig(f'{SAVE}/adaline_decision_boundary.png', dpi=150)
plt.close()
print("Saved: adaline_decision_boundary.png")

# ======================================================================
#  SECTION 7 — LEARNING RATE SENSITIVITY
# ======================================================================

lr_list   = [0.01, 0.1, 1.0, 10.0]
lr_colors = ['#1565c0', '#2e7d32', '#f57f17', '#c62828']

plt.figure(figsize=(10, 5))
for lr, clr in zip(lr_list, lr_colors):
    m      = Adaline(learning_rate=lr, max_iterations=300)
    h      = m.fit(X_tr, y_tr)
    te     = m.score(X_te, y_te)
    # Cap extreme values for display clarity
    curve  = [min(v, 20.0) for v in h['train_mse']]
    plt.plot(curve, color=clr, lw=1.8,
             label=f'η = {lr}   (test MSE = {te:.3f})')

plt.xlabel('Epoch'); plt.ylabel('Train MSE  (capped at 20)')
plt.title('ADALINE — Learning Rate Sensitivity', fontweight='bold')
plt.legend(); plt.grid(alpha=0.25); plt.ylim(0, 15); plt.tight_layout()
plt.savefig(f'{SAVE}/adaline_lr_sensitivity.png', dpi=150)
plt.close()
print("Saved: adaline_lr_sensitivity.png")

# ======================================================================
#  SECTION 8 — TRAINING SET SIZE ABLATION
# ======================================================================

fractions = np.arange(0.1, 1.01, 0.1)
te_mses   = []

for frac in fractions:
    n_use = max(15, int(frac * len(X_tr)))
    m     = Adaline(learning_rate=0.005, max_iterations=200)
    m.fit(X_tr[:n_use], y_tr[:n_use])
    te_mses.append(m.score(X_te, y_te))

plt.figure(figsize=(8, 4))
plt.plot(fractions * 100, te_mses, 'o-',
         color='#1565c0', lw=2, ms=8,
         markerfacecolor='white', markeredgewidth=2)
plt.xlabel('Training Set Fraction (%)'); plt.ylabel('Test MSE  (normalised)')
plt.title('ADALINE — Test MSE vs Training Set Size', fontweight='bold')
plt.grid(alpha=0.25); plt.tight_layout()
plt.savefig(f'{SAVE}/adaline_size_ablation.png', dpi=150)
plt.close()
print("Saved: adaline_size_ablation.png")

# ======================================================================
#  SECTION 9 — WEIGHT INSPECTION
# ======================================================================

print("\n── Learned feature weights (sorted by magnitude) ────────────")
pairs = sorted(zip(FEATURE_COLS, ada.coef_),
               key=lambda x: abs(x[1]), reverse=True)
for feat, w in pairs:
    bar  = '█' * max(1, int(abs(w) * 40))
    sign = '+' if w >= 0 else '-'
    print(f"  {feat:22s}  {sign}{abs(w):.4f}  {bar}")
print(f"\n  {'bias':22s}  {ada.intercept_:+.4f}")

# ======================================================================
#  FINAL SUMMARY
# ======================================================================

print(f"""
╔══════════════════════════════════════════════════════════╗
║           Q5 ADALINE — Final Results                     ║
╠══════════════════════════════════════════════════════════╣
║  Learning rate η           :  0.005                      ║
║  Epochs                    :  300                        ║
║  Training samples          :  {len(X_tr)}                ║
║  Test MSE  (norm. target)  :  {te_mse:.4f}               ║
║  Test R²                   :  {te_r2:.4f}                ║
╠══════════════════════════════════════════════════════════╣
║  StandardScaler            :  from-scratch (NumPy)       ║
║  train_test_split          :  from-scratch (NumPy)       ║
║  PCA                       :  from-scratch (NumPy SVD)   ║ 
╚══════════════════════════════════════════════════════════╝
""")
