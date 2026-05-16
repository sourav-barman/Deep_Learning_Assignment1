import os
"""
Q6 Experiments: Depth, Width, Activations, Loss, Optimisers, Regularisation
"""
import numpy as np, time, sys, os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mlp        import MLP
from activations import ACT_MAP
from optimizers  import OPTIM_MAP

SAVE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'plots')
os.makedirs(SAVE, exist_ok=True)

# ─────────────────────────────────────────────────────────────────
#  Load & split data
# ─────────────────────────────────────────────────────────────────
DATA_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Q4_CampusData', 'campus_life_dataset.csv')
df = pd.read_csv(DATA_CSV)
FCOLS = ['day_of_week','meal_time','meal_type','is_weekend','class_day',
         'asgn_deadline','temperature','humidity','wind_speed',
         'rain','air_quality','rising_time','sleeping_time']
X_np = StandardScaler().fit_transform(df[FCOLS].values).T   # (13, 5000)
y_np = ((df['mess_duration'].values - df['mess_duration'].mean())
         / df['mess_duration'].std()).reshape(1, -1)

N  = X_np.shape[1]
rng = np.random.default_rng(7)
idx = rng.permutation(N)
cuts = [int(0.7*N), int(0.85*N)]
Xtr, ytr = X_np[:, idx[:cuts[0]]],    y_np[:, idx[:cuts[0]]]
Xvl, yvl = X_np[:, idx[cuts[0]:cuts[1]]], y_np[:, idx[cuts[0]:cuts[1]]]
Xte, yte = X_np[:, idx[cuts[1]:]],    y_np[:, idx[cuts[1]:]]
D, DOUT  = Xtr.shape[0], 1
print(f"Data: tr={Xtr.shape[1]} vl={Xvl.shape[1]} te={Xte.shape[1]}")


def r2(yh, yt):
    return 1.0 - float(np.sum((yt-yh)**2)) / (float(np.sum((yt-yt.mean())**2))+1e-10)

def plot_pair(logs, labels, title, fname, *, key_l='tr_loss', key_r='tr_r2'):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
    cmap = plt.cm.tab10
    for i, (lg, lbl) in enumerate(zip(logs, labels)):
        c = cmap(i)
        ax1.plot(lg['tr_loss'], color=c, lw=1.5, label=f'{lbl} tr')
        ax1.plot(lg['vl_loss'], color=c, lw=1.5, ls='--', label=f'{lbl} vl')
        ax2.plot(lg['tr_r2'],   color=c, lw=1.5, label=f'{lbl} tr')
        ax2.plot(lg['vl_r2'],   color=c, lw=1.5, ls='--', label=f'{lbl} vl')
    for ax, lbl in zip([ax1,ax2],['Loss','R²']):
        ax.set_xlabel('Epoch'); ax.set_ylabel(lbl)
        ax.legend(fontsize=7); ax.grid(alpha=0.25)
    ax1.set_title(f'{title} — Loss'); ax2.set_title(f'{title} — R²')
    plt.tight_layout()
    plt.savefig(f'{SAVE}/{fname}', dpi=150); plt.close()
    print(f"  Saved {fname}")


# ─────────────────────────────────────────────────────────────────
#  6.3.1 Depth Ablation
# ─────────────────────────────────────────────────────────────────
print("\n=== Depth Ablation ===")
depths, d_logs, d_te, d_times = [1,2,3,4], [], [], []
for depth in depths:
    sizes = [D] + [64]*depth + [DOUT]
    acts  = ['relu']*depth + ['linear']
    t0 = time.time()
    m  = MLP(sizes, acts, loss='mse', learning_rate=0.005,
             optimizer='adam', batch_size=128, weight_init='he')
    lg = m.fit(Xtr, ytr, Xvl, yvl, epochs=200)
    elapsed = time.time()-t0
    te_r2   = r2(m.predict(Xte), yte)
    d_logs.append(lg); d_te.append(te_r2); d_times.append(elapsed)
    print(f"  Depth {depth}: te_R2={te_r2:.4f}  time={elapsed:.1f}s")

plot_pair(d_logs, [f'D={d}' for d in depths], 'Depth Ablation', 'depth_ablation.png')

plt.figure(figsize=(6, 4))
plt.plot(depths, d_te, 'o-', color='#1565c0', lw=2, ms=8)
plt.xlabel('# Hidden Layers'); plt.ylabel('Test R²')
plt.title('Test R² vs Depth', fontweight='bold'); plt.grid(alpha=0.25)
plt.tight_layout(); plt.savefig(f'{SAVE}/depth_summary.png', dpi=150); plt.close()

# ─────────────────────────────────────────────────────────────────
#  6.3.2 Width Ablation
# ─────────────────────────────────────────────────────────────────
print("\n=== Width Ablation ===")
widths, w_logs, w_te, w_params = [8,16,32,64,128,256], [], [], []
for w in widths:
    sizes = [D, w, w, DOUT]; acts = ['relu','relu','linear']
    m  = MLP(sizes, acts, loss='mse', learning_rate=0.005,
             optimizer='adam', batch_size=128, weight_init='he')
    lg = m.fit(Xtr, ytr, Xvl, yvl, epochs=200)
    n_p = sum(Wi.size + bi.size for Wi, bi in zip(m.W, m.b))
    te_r2 = r2(m.predict(Xte), yte)
    w_logs.append(lg); w_te.append(te_r2); w_params.append(n_p)
    print(f"  Width {w:3d}: n_params={n_p:7d}  te_R2={te_r2:.4f}")

plot_pair(w_logs, [f'W={w}' for w in widths], 'Width Ablation', 'width_ablation.png')

plt.figure(figsize=(7, 4))
plt.semilogx(w_params, w_te, 's-', color='#2e7d32', lw=2, ms=8)
for x, y_, lbl in zip(w_params, w_te, widths):
    plt.annotate(f'W={lbl}', (x, y_), xytext=(5, 3), textcoords='offset points', fontsize=8)
plt.xlabel('#Parameters (log)'); plt.ylabel('Test R²')
plt.title('Test R² vs # Parameters', fontweight='bold'); plt.grid(alpha=0.25)
plt.tight_layout(); plt.savefig(f'{SAVE}/width_params.png', dpi=150); plt.close()

# ─────────────────────────────────────────────────────────────────
#  6.3.3 Activation Comparison
# ─────────────────────────────────────────────────────────────────
print("\n=== Activation Comparison ===")
act_configs = [
    (['sigmoid',    'sigmoid',    'sigmoid'], 'All-Sigmoid'),
    (['tanh',       'tanh',       'linear'],  'All-Tanh'),
    (['relu',       'relu',       'linear'],  'ReLU+Linear'),
    (['leaky_relu', 'leaky_relu', 'linear'],  'LeakyReLU+Linear'),
]
act_logs, act_labels = [], []
for acts, lbl in act_configs:
    m = MLP([D,64,64,DOUT], acts, loss='mse', learning_rate=0.005,
            optimizer='adam', batch_size=128, weight_init='xavier')
    lg = m.fit(Xtr, ytr, Xvl, yvl, epochs=200)
    te_r2 = r2(m.predict(Xte), yte)
    act_logs.append(lg); act_labels.append(lbl)
    print(f"  {lbl}: te_R2={te_r2:.4f}")

plot_pair(act_logs, act_labels, 'Activation Comparison', 'activation_compare.png')

# Vanishing gradient: Sigmoid vs ReLU
for act_name, clr, lbl in [('sigmoid','#c62828','Sigmoid'),
                              ('relu',   '#1565c0','ReLU')]:
    acts_ = [act_name]*3 + (['sigmoid'] if act_name=='sigmoid' else ['linear'])
    m_ = MLP([D,64,64,64,DOUT], acts_, loss='mse',
             learning_rate=0.005, optimizer='adam')
    m_.fit(Xtr, ytr, Xvl, yvl, epochs=50)
    norms = m_.layer_grad_norms(Xtr[:,:256], ytr[:,:256])
    plt.semilogy(range(1, len(norms)+1), norms, 'o-', color=clr, lw=2, label=lbl)
plt.xlabel('Layer'); plt.ylabel('‖δ‖ (log)'); plt.legend()
plt.title('Vanishing Gradient: Sigmoid vs ReLU', fontweight='bold'); plt.grid(alpha=0.25)
plt.tight_layout(); plt.savefig(f'{SAVE}/vanishing_grad.png', dpi=150); plt.close()

# ─────────────────────────────────────────────────────────────────
#  6.4 Loss Comparison
# ─────────────────────────────────────────────────────────────────
print("\n=== Loss Function Comparison ===")
loss_logs, loss_labels = [], []
for loss_name in ['mse', 'huber', 'mae']:
    m = MLP([D,64,64,DOUT], ['relu','relu','linear'],
            loss=loss_name, learning_rate=0.005,
            optimizer='adam', batch_size=128, weight_init='he')
    lg = m.fit(Xtr, ytr, Xvl, yvl, epochs=200)
    te_r2 = r2(m.predict(Xte), yte)
    loss_logs.append(lg); loss_labels.append(loss_name.upper())
    print(f"  Loss={loss_name}: te_R2={te_r2:.4f}")
plot_pair(loss_logs, loss_labels, 'Loss Function Comparison', 'loss_compare.png')

# ─────────────────────────────────────────────────────────────────
#  6.5 Optimiser Comparison
# ─────────────────────────────────────────────────────────────────
print("\n=== Optimiser Comparison ===")
opt_list = ['sgd','momentum','nesterov','adagrad','rmsprop','adam','muon']
opt_lr   = {'sgd':0.01,'momentum':0.01,'nesterov':0.01,
            'adagrad':0.01,'rmsprop':0.001,'adam':0.001,'muon':0.005}
opt_logs, opt_labels, opt_times, opt_te = [], [], [], []
for opt_name in opt_list:
    m = MLP([D,64,64,DOUT], ['relu','relu','linear'],
            loss='mse', learning_rate=opt_lr[opt_name],
            optimizer=opt_name, batch_size=128, weight_init='he')
    t0 = time.time()
    lg = m.fit(Xtr, ytr, Xvl, yvl, epochs=200)
    elapsed = time.time()-t0
    te_r2   = r2(m.predict(Xte), yte)
    opt_logs.append(lg); opt_labels.append(opt_name)
    opt_times.append(elapsed); opt_te.append(te_r2)
    print(f"  {opt_name:10s}: te_R2={te_r2:.4f}  time={elapsed:.1f}s")
plot_pair(opt_logs, opt_labels, 'Optimiser Comparison', 'optimiser_compare.png')

# ─────────────────────────────────────────────────────────────────
#  6.6 Regularisation
# ─────────────────────────────────────────────────────────────────
print("\n=== Regularisation ===")
reg_results = {}
for reg_type in ['l1','l2']:
    for lam in [0.001, 0.01, 0.1]:
        m = MLP([D,64,64,DOUT], ['relu','relu','linear'],
                loss='mse', learning_rate=0.005, optimizer='adam',
                batch_size=128, weight_init='he',
                regularization=reg_type, lambda_reg=lam)
        lg = m.fit(Xtr, ytr, Xvl, yvl, epochs=200)
        te_r2    = r2(m.predict(Xte), yte)
        flat_w   = np.concatenate([w.ravel() for w in m.W])
        sparsity = float(np.mean(np.abs(flat_w) < 1e-3))
        reg_results[(reg_type, lam)] = {'log': lg, 'te_r2': te_r2, 'sparsity': sparsity}
        print(f"  {reg_type} λ={lam}: te_R2={te_r2:.4f}  sparsity={sparsity:.3f}")

# Plot regularisation comparison
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
cmap = plt.cm.Set1
for i, reg_type in enumerate(['l1','l2']):
    ax = axes[i]
    for j, lam in enumerate([0.001, 0.01, 0.1]):
        lg = reg_results[(reg_type, lam)]['log']
        ax.plot(lg['tr_r2'], color=cmap(j), lw=1.5, label=f'λ={lam} tr')
        ax.plot(lg['vl_r2'], color=cmap(j), lw=1.5, ls='--', label=f'λ={lam} vl')
    ax.set_title(f'{reg_type.upper()} Regularisation'); ax.set_xlabel('Epoch')
    ax.set_ylabel('R²'); ax.legend(fontsize=7); ax.grid(alpha=0.25)
plt.tight_layout(); plt.savefig(f'{SAVE}/regularisation.png', dpi=150); plt.close()

# L1 sparsity
lambdas  = [0.001, 0.01, 0.1]
sparsity = [reg_results[('l1', l)]['sparsity'] for l in lambdas]
plt.figure(figsize=(6, 4))
plt.plot(lambdas, sparsity, 'D-', color='#c62828', lw=2, ms=9)
plt.xscale('log'); plt.xlabel('λ (log)'); plt.ylabel('Weight Sparsity')
plt.title('L1 Weight Sparsity vs λ', fontweight='bold'); plt.grid(alpha=0.25)
plt.tight_layout(); plt.savefig(f'{SAVE}/l1_sparsity.png', dpi=150); plt.close()

# ─────────────────────────────────────────────────────────────────
#  6.7 PCA of Hidden Activations
# ─────────────────────────────────────────────────────────────────
print("\n=== Hidden Layer PCA ===")
best_m = MLP([D,64,64,DOUT], ['relu','relu','linear'],
              loss='mse', learning_rate=0.005, optimizer='adam',
              batch_size=128, weight_init='he', regularization='l1', lambda_reg=0.01)
best_m.fit(Xtr, ytr, Xvl, yvl, epochs=250)
best_m.forward(Xte)
h_acts = best_m._A[-2].T     # (n_test, 64)

pca2d = PCA(n_components=2, random_state=0)
h2d   = pca2d.fit_transform(h_acts)
y_col = yte.flatten()

plt.figure(figsize=(8, 6))
sc = plt.scatter(h2d[:,0], h2d[:,1], c=y_col, cmap='plasma', s=7, alpha=0.65)
plt.colorbar(sc, label='Normalised Mess Duration')
plt.xlabel('PC-1'); plt.ylabel('PC-2')
plt.title('MLP Hidden Layer Activations — PCA 2D', fontweight='bold')
plt.tight_layout(); plt.savefig(f'{SAVE}/hidden_pca.png', dpi=150); plt.close()
print("Q6 experiments complete.")
