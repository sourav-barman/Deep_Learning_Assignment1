"""
Q4: IIT-H Campus Life Dataset Generator
========================================
Simulates 500 → 5000 samples of student mess behaviour.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

np.random.seed(2026)
SAVE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'plots')
os.makedirs(SAVE, exist_ok=True)
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Q4_CampusData')
os.makedirs(DATA, exist_ok=True)

# ─────────────────────────────────────────
#  Phase 1: 500 base samples
# ─────────────────────────────────────────
N = 500
rng = np.random.default_rng(42)

student_id     = rng.integers(1, 121, N)
day_of_week    = rng.integers(0, 7, N)
meal_time      = rng.integers(0, 3, N)          # 0=B 1=L 2=D
meal_type      = rng.integers(0, 2, N)          # 0=veg 1=nonveg
is_weekend     = (day_of_week >= 5).astype(int)
class_day      = (day_of_week < 5).astype(int)   # 0 = class, 1 = no class
asgn_deadline  = rng.binomial(1, 0.18, N)

temperature    = rng.uniform(22, 43, N)
humidity       = rng.uniform(28, 96, N)
wind_speed     = rng.uniform(0,  18, N)
rain           = rng.binomial(1, 0.12, N)
air_quality    = rng.uniform(40, 210, N)

rising_time    = rng.normal(425, 55, N)          # ≈7:05 am in minutes
sleeping_time  = rng.normal(1390, 50, N)         # ≈11:10 pm

# Target construction (interpretable causal model)
base_dur = 14.0
mess_dur = (
    base_dur
    + (meal_time == 1) * 9.0          # lunch peak
    + (meal_time == 2) * 5.5          # dinner moderate
    + meal_type       * 3.5           # non-veg slower
    + is_weekend      * (-2.5)        # less crowd weekends
    + asgn_deadline   * (-5.0)        # students rush
    + (temperature - 32) * 0.18      # hot → hurry
    + (humidity - 62)    * 0.04
    + rain               * 1.8
    + rng.normal(0, 2.8, N)
)
mess_dur = np.clip(mess_dur, 5.0, 60.0)

base_df = pd.DataFrame({
    'student_id': student_id, 'day_of_week': day_of_week,
    'meal_time': meal_time,   'meal_type': meal_type,
    'is_weekend': is_weekend, 'class_day': class_day,
    'asgn_deadline': asgn_deadline,
    'temperature': np.round(temperature, 2),
    'humidity':    np.round(humidity, 2),
    'wind_speed':  np.round(wind_speed, 2),
    'rain': rain, 'air_quality': np.round(air_quality, 2),
    'rising_time':   np.round(rising_time, 1),
    'sleeping_time': np.round(sleeping_time, 1),
    'mess_duration': np.round(mess_dur, 2),
})

# ─────────────────────────────────────────
#  Phase 2: Augment to 5000 via Gaussian noise
# ─────────────────────────────────────────
extra_rows = []
rng2 = np.random.default_rng(101)

for _ in range(5000 - N):
    row = base_df.sample(1, random_state=None).iloc[0].copy()
    # Add noise to weather + timing features
    row['temperature']   = float(np.clip(row['temperature']   + rng2.normal(0, 1.2),  18, 45))
    row['humidity']      = float(np.clip(row['humidity']      + rng2.normal(0, 2.5),   5, 100))
    row['wind_speed']    = float(np.clip(row['wind_speed']    + rng2.normal(0, 0.8),   0, 25))
    row['air_quality']   = float(np.clip(row['air_quality']   + rng2.normal(0, 7.0),  10, 350))
    row['rising_time']   = float(np.clip(row['rising_time']   + rng2.normal(0, 20.0),240, 720))
    row['sleeping_time'] = float(np.clip(row['sleeping_time'] + rng2.normal(0, 20.0),1050,1440))
    # Recompute target with noise
    t = row['temperature']; h = row['humidity']
    dur = (base_dur
           + (row['meal_time'] == 1) * 9.0
           + (row['meal_time'] == 2) * 5.5
           + row['meal_type']  * 3.5
           + row['is_weekend'] * (-2.5)
           + row['asgn_deadline'] * (-5.0)
           + (t - 32) * 0.18 + (h - 62) * 0.04
           + row['rain'] * 1.8 + rng2.normal(0, 2.8))
    row['mess_duration'] = float(np.clip(dur, 5.0, 60.0))
    extra_rows.append(row)

full_df = pd.concat([base_df, pd.DataFrame(extra_rows)], ignore_index=True)
csv_path = f'{DATA}/campus_life_dataset.csv'
full_df.to_csv(csv_path, index=False)
print(f"Dataset saved → {csv_path}  ({len(full_df)} rows)")
print(full_df.describe())

# ─────────────────────────────────────────
#  EDA Figures
# ─────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 9))

axes[0,0].hist(full_df['mess_duration'], bins=45,
               color='#1565c0', edgecolor='white', alpha=0.85)
axes[0,0].set(title='Mess Duration Distribution', xlabel='Minutes', ylabel='Count')

for mt, lbl, clr in zip([0,1,2],['Breakfast','Lunch','Dinner'],
                         ['#43a047','#fb8c00','#e53935']):
    axes[0,1].hist(full_df[full_df.meal_time==mt]['mess_duration'],
                   bins=30, alpha=0.6, label=lbl, color=clr)
axes[0,1].set(title='Duration by Meal Time', xlabel='Minutes'); axes[0,1].legend()

axes[0,2].scatter(full_df['temperature'], full_df['mess_duration'],
                  alpha=0.15, s=5, c='#c62828')
axes[0,2].set(title='Temperature vs Duration', xlabel='°C', ylabel='Minutes')

bp = axes[1,0].boxplot(
    [full_df[full_df.is_weekend==0]['mess_duration'],
     full_df[full_df.is_weekend==1]['mess_duration']],
    tick_labels=['Weekday','Weekend'], patch_artist=True)
for patch, c in zip(bp['boxes'],['#1565c0','#43a047']):
    patch.set_facecolor(c); patch.set_alpha(0.7)
axes[1,0].set(title='Weekday vs Weekend', ylabel='Minutes')

bp2 = axes[1,1].boxplot(
    [full_df[full_df.asgn_deadline==0]['mess_duration'],
     full_df[full_df.asgn_deadline==1]['mess_duration']],
    tick_labels=['No Deadline','Deadline'], patch_artist=True)
for patch, c in zip(bp2['boxes'],['#1565c0','#e53935']):
    patch.set_facecolor(c); patch.set_alpha(0.7)
axes[1,1].set(title='Assignment Deadline Effect', ylabel='Minutes')

num_cols = ['temperature','humidity','wind_speed','air_quality',
            'rising_time','sleeping_time','mess_duration']
corr = full_df[num_cols].corr()
im = axes[1,2].imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
axes[1,2].set_xticks(range(len(num_cols)))
axes[1,2].set_xticklabels(num_cols, rotation=45, ha='right', fontsize=7)
axes[1,2].set_yticks(range(len(num_cols)))
axes[1,2].set_yticklabels(num_cols, fontsize=7)
axes[1,2].set_title('Feature Correlations')
plt.colorbar(im, ax=axes[1,2], fraction=0.04)

plt.suptitle('IIT-H Campus Life Dataset — Exploratory Analysis',
             fontweight='bold', fontsize=13)
plt.tight_layout()
plt.savefig(f'{SAVE}/campus_eda.png', dpi=150, bbox_inches='tight')
plt.close()
print(f"EDA figure saved.")
