import os
"""
Q3: Manual One-Step Gradient Descent
=====================================
Network: x=[1,1]^T, W1=I, W2=[[1,-1],[1,1]], W3=I, all biases=0
True label: y=1 (class 1, 1-indexed), lr=0.1
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

np.set_printoptions(precision=6, suppress=True)

SAVE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'plots')
os.makedirs(SAVE, exist_ok=True)

# ───────────────────────────────────────────────────────
#  Given network parameters
# ───────────────────────────────────────────────────────
x_input = np.array([[1.0], [1.0]])
true_cls = 1        # 1-based → 0-based index = 0
eta      = 0.1

W1 = np.eye(2);          b1 = np.zeros((2, 1))
W2 = np.array([[1.,-1.],[1., 1.]]); b2 = np.zeros((2, 1))
W3 = np.eye(2);          b3 = np.zeros((2, 1))

def relu_fn(v):   return np.maximum(0., v)
def relu_d(v):    return (v > 0).astype(float)
def softmax_fn(v):
    ev = np.exp(v - v.max())
    return ev / ev.sum()

# ═══════════════════════════════════════════════════════
#  FORWARD PASS
# ═══════════════════════════════════════════════════════
z1 = W1 @ x_input + b1
a1 = relu_fn(z1)
z2 = W2 @ a1     + b2
a2 = relu_fn(z2)
s  = W3 @ a2     + b3
q  = softmax_fn(s)

print("=" * 58)
print("FORWARD PASS")
print("=" * 58)
print(f"z1 = {z1.T}   →  a1 = {a1.T}")
print(f"z2 = {z2.T}   →  a2 = {a2.T}")
print(f"s  = {s.T}  (logits)")
print(f"q  = {q.T}  (softmax)")

# ═══════════════════════════════════════════════════════
#  PART A: Softmax + Cross-Entropy
# ═══════════════════════════════════════════════════════
print("\n" + "=" * 58)
print("PART A — Cross-Entropy Loss")
print("=" * 58)

y_idx = true_cls - 1   # 0-based
L_CE  = -np.log(q[y_idx, 0])
print(f"\n(b) L_CE = -log(q_{true_cls}) = -log({q[y_idx,0]:.6f}) = {L_CE:.6f}")

# Gradient: dL/ds_i = q_i - 1[i==y]
dL_ds_ce = q.copy()
dL_ds_ce[y_idx, 0] -= 1.0
print(f"\n(c) dL/ds  = {dL_ds_ce.T}   (q - e_y)")

# Backprop through W3 (no activation)
dL_dW3 = dL_ds_ce @ a2.T
dL_db3 = dL_ds_ce.copy()

# Through a2 → ReLU → z2 → W2
dL_da2  = W3.T @ dL_ds_ce
dL_dz2  = dL_da2 * relu_d(z2)
dL_dW2  = dL_dz2 @ a1.T
dL_db2  = dL_dz2.copy()

# Through a1 → ReLU → z1 → W1
dL_da1  = W2.T @ dL_dz2
dL_dz1  = dL_da1 * relu_d(z1)
dL_dW1  = dL_dz1 @ x_input.T
dL_db1  = dL_dz1.copy()

print("\n(d) Gradients (CE):")
for name, g in [("∇W3", dL_dW3), ("∇b3", dL_db3),
                ("∇W2", dL_dW2), ("∇b2", dL_db2),
                ("∇W1", dL_dW1), ("∇b1", dL_db1)]:
    print(f"  {name} =\n{g}\n")

# Weight updates (η = 0.1)
W1_ce = W1 - eta * dL_dW1;  b1_ce = b1 - eta * dL_db1
W2_ce = W2 - eta * dL_dW2;  b2_ce = b2 - eta * dL_db2
W3_ce = W3 - eta * dL_dW3;  b3_ce = b3 - eta * dL_db3

print("(e) Updated weights (CE):")
for name, v in [("W1", W1_ce), ("b1", b1_ce),
                ("W2", W2_ce), ("b2", b2_ce),
                ("W3", W3_ce), ("b3", b3_ce)]:
    print(f"  {name} =\n{v}\n")

# ═══════════════════════════════════════════════════════
#  PART B: Multiclass Hinge Loss
# ═══════════════════════════════════════════════════════
print("=" * 58)
print("PART B — Multiclass Hinge Loss")
print("=" * 58)

s_flat = s.flatten()       # [s1, s2]
s_y    = s_flat[y_idx]

# Compute margins
margin_vals = []
for j in range(len(s_flat)):
    if j != y_idx:
        margin_vals.append(max(0.0, s_flat[j] - s_y + 1.0))
L_hinge = sum(margin_vals)

print(f"\n(a) s = {s_flat},  s_y = s_{true_cls} = {s_y:.4f}")
for j, m in enumerate([v for k, v in enumerate(
        [max(0.0, s_flat[j] - s_y + 1.0) for j in range(len(s_flat))])
        if k != y_idx]):
    print(f"    margin j≠y: max(0, {s_flat[1]:.4f} - {s_y:.4f} + 1) = {m:.4f}")
print(f"    L_hinge = {L_hinge:.6f}")

# Gradient of hinge
dL_ds_h = np.zeros_like(s_flat)
for j in range(len(s_flat)):
    if j != y_idx:
        if s_flat[j] - s_y + 1.0 > 0:
            dL_ds_h[j]     += 1.0
            dL_ds_h[y_idx] -= 1.0
dL_ds_h = dL_ds_h.reshape(2, 1)
print(f"\n(b) dL/ds (hinge) = {dL_ds_h.T}")

# Backprop — identical chain, different starting delta
dL_dW3h = dL_ds_h @ a2.T
dL_db3h = dL_ds_h.copy()

dL_da2h = W3.T @ dL_ds_h
dL_dz2h = dL_da2h * relu_d(z2)
dL_dW2h = dL_dz2h @ a1.T
dL_db2h = dL_dz2h.copy()

dL_da1h = W2.T @ dL_dz2h
dL_dz1h = dL_da1h * relu_d(z1)
dL_dW1h = dL_dz1h @ x_input.T
dL_db1h = dL_dz1h.copy()

print("\n(c) Gradients (Hinge):")
for name, g in [("∇W3", dL_dW3h), ("∇b3", dL_db3h),
                ("∇W2", dL_dW2h), ("∇b2", dL_db2h),
                ("∇W1", dL_dW1h), ("∇b1", dL_db1h)]:
    print(f"  {name} =\n{g}\n")

W1_h = W1 - eta * dL_dW1h;  b1_h = b1 - eta * dL_db1h
W2_h = W2 - eta * dL_dW2h;  b2_h = b2 - eta * dL_db2h
W3_h = W3 - eta * dL_dW3h;  b3_h = b3 - eta * dL_db3h

print("(d) Updated weights (Hinge):")
for name, v in [("W1", W1_h), ("b1", b1_h),
                ("W2", W2_h), ("b2", b2_h),
                ("W3", W3_h), ("b3", b3_h)]:
    print(f"  {name} =\n{v}\n")

# ═══════════════════════════════════════════════════════
#  Visualisation: summary figure
# ═══════════════════════════════════════════════════════
fig = plt.figure(figsize=(14, 5))

# Subplot 1: logits & probabilities
ax1 = fig.add_subplot(1, 3, 1)
classes = ['Class 1 (true)', 'Class 2']
bars = ax1.bar(classes, s.flatten(), color=['#1b5e20','#b71c1c'], alpha=0.8, width=0.5)
ax1.set_ylabel('Score'); ax1.set_title('Logits s', fontweight='bold')
for bar, val in zip(bars, s.flatten()):
    ax1.text(bar.get_x() + bar.get_width()/2, val + 0.03,
             f'{val:.2f}', ha='center', fontweight='bold')
ax1.grid(axis='y', alpha=0.3)

ax2 = fig.add_subplot(1, 3, 2)
bars2 = ax2.bar(classes, q.flatten(), color=['#1565c0','#e53935'], alpha=0.8, width=0.5)
ax2.set_ylabel('Probability'); ax2.set_title('Softmax q', fontweight='bold')
ax2.set_ylim(0, 1)
for bar, val in zip(bars2, q.flatten()):
    ax2.text(bar.get_x() + bar.get_width()/2, val + 0.01,
             f'{val:.4f}', ha='center', fontweight='bold')
ax2.grid(axis='y', alpha=0.3)

# Subplot 3: gradient norm comparison
ax3 = fig.add_subplot(1, 3, 3)
names = ['∇W1','∇b1','∇W2','∇b2','∇W3','∇b3']
ce_norms = [np.linalg.norm(g) for g in
            [dL_dW1,dL_db1,dL_dW2,dL_db2,dL_dW3,dL_db3]]
h_norms  = [np.linalg.norm(g) for g in
            [dL_dW1h,dL_db1h,dL_dW2h,dL_db2h,dL_dW3h,dL_db3h]]
x_pos = np.arange(len(names))
ax3.bar(x_pos - 0.2, ce_norms, 0.38, label='Cross-Entropy', color='#1565c0', alpha=0.8)
ax3.bar(x_pos + 0.2, h_norms,  0.38, label='Hinge',         color='#e53935', alpha=0.8)
ax3.set_xticks(x_pos); ax3.set_xticklabels(names, fontsize=8)
ax3.set_ylabel('‖gradient‖'); ax3.set_title('Gradient Magnitudes', fontweight='bold')
ax3.legend(fontsize=8); ax3.grid(axis='y', alpha=0.3)

plt.suptitle('Q3: Forward Pass & Gradient Analysis', fontweight='bold', fontsize=13)
plt.tight_layout()
plt.savefig(f'{SAVE}/q3_analysis.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"\nSaved {SAVE}/q3_analysis.png")

# Summary table
print("\n" + "=" * 58)
print("SUMMARY TABLE")
print("=" * 58)
print(f"{'Quantity':<20} {'CE Loss':<22} {'Hinge Loss'}")
print("-"*58)
print(f"{'Loss value':<20} {L_CE:<22.6f} {L_hinge:.6f}")
print(f"{'dL/ds':<20} {str(dL_ds_ce.T):<22} {str(dL_ds_h.T)}")
print(f"{'‖∇W1‖':<20} {ce_norms[0]:<22.6f} {h_norms[0]:.6f}")
print(f"{'‖∇W2‖':<20} {ce_norms[2]:<22.6f} {h_norms[2]:.6f}")
print(f"{'‖∇W3‖':<20} {ce_norms[4]:<22.6f} {h_norms[4]:.6f}")
