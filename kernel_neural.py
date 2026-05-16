import os
"""Q7: Neural Kernel SVR vs Standard Kernels."""
import numpy as np, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Q6_DeepNet'))
from mlp import MLP
from sklearn.svm import SVR, LinearSVR
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

SAVE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'plots')
os.makedirs(SAVE, exist_ok=True)

DATA_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Q4_CampusData', 'campus_life_dataset.csv')
df = pd.read_csv(DATA_CSV)
FCOLS = ['day_of_week','meal_time','meal_type','is_weekend','class_day',
         'asgn_deadline','temperature','humidity','wind_speed',
         'rain','air_quality','rising_time','sleeping_time']
X = StandardScaler().fit_transform(df[FCOLS].values)
y = df['mess_duration'].values
X_tr, X_te, y_tr, y_te = X[:4000], X[4000:], y[:4000], y[4000:]

mlp = MLP([13,64,64,1],['relu','relu','linear'],loss='mse',
          learning_rate=0.005,optimizer='adam',batch_size=128,
          weight_init='he',regularization='l1',lambda_reg=0.01)
mlp.fit(X_tr.T, y_tr.reshape(1,-1), X_te.T, y_te.reshape(1,-1), epochs=250)

def extract(m, Xd):
    m.forward(Xd.T); return m._A[-2].T

phi_tr = extract(mlp, X_tr); phi_te = extract(mlp, X_te)

svr_nn = LinearSVR(max_iter=10000, C=1.0)
svr_nn.fit(phi_tr, y_tr)
pred_nn = svr_nn.predict(phi_te)
r2_nn = 1 - np.sum((y_te-pred_nn)**2)/np.sum((y_te-y_te.mean())**2)
print(f"Neural Kernel R²: {r2_nn:.4f}")

results = {'Neural\nKernel': r2_nn}
for kname, kern, C, kw in [
    ('Linear', 'linear', 1.0, {}),
    ('Poly\nd=2', 'poly', 1.0, {'degree':2}),
    ('Poly\nd=3', 'poly', 1.0, {'degree':3}),
    ('RBF\nγ=0.01','rbf',1.0,{'gamma':0.01}),
    ('RBF\nγ=0.1', 'rbf',1.0,{'gamma':0.1}),
    ('RBF\nγ=1.0', 'rbf',5.0,{'gamma':1.0}),
]:
    svr = SVR(kernel=kern, C=C, max_iter=3000, **kw)
    svr.fit(X_tr[:1000], y_tr[:1000])
    r2 = 1 - np.sum((y_te-svr.predict(X_te))**2)/np.sum((y_te-y_te.mean())**2)
    results[kname] = r2; print(f"  {kname.replace(chr(10),' ')}: R²={r2:.4f}")

# t-SNE
tsne = TSNE(n_components=2, random_state=0, perplexity=30)
h2d  = tsne.fit_transform(phi_te)
plt.figure(figsize=(8,6))
sc = plt.scatter(h2d[:,0],h2d[:,1],c=y_te,cmap='plasma',s=7,alpha=0.7)
plt.colorbar(sc,label='Mess Duration (min)')
plt.title('t-SNE — Neural Features (penultimate layer)')
plt.tight_layout(); plt.savefig(f'{SAVE}/tsne_features.png',dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(10,4))
clrs = ['#c62828'] + ['#1565c0']*6
ax.bar(results.keys(), results.values(), color=clrs, edgecolor='k', alpha=0.85)
ax.set_ylabel('Test R²'); ax.set_title('Kernel SVR Comparison')
ax.grid(axis='y',alpha=0.3); plt.tight_layout()
plt.savefig(f'{SAVE}/kernel_compare.png',dpi=150); plt.close()
print("Q7 done.")
