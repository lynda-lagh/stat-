import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from acpr import PCA

# Load data
data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
X_train = pd.read_csv(os.path.join(data_dir, 'X_train.csv')).values
y_train = pd.read_csv(os.path.join(data_dir, 'y_train.csv')).values.ravel()

# Standardize
means = np.mean(X_train, axis=0)
stds = np.std(X_train, axis=0)
stds[stds < 1e-10] = 1.0
X_train_std = (X_train - means) / stds

# Fit PCA
pca = PCA(n_components=5)
X_train_pca = pca.fit_transform(X_train_std)

# Create visualization
fig = plt.figure(figsize=(18, 12))

# Plot 1: Eigenvectors (Component Loadings)
ax1 = plt.subplot(3, 2, 1)
time_points = np.arange(50)
ax1.plot(time_points, pca.eigenvectors[:, 0], 'b-', linewidth=2, label='PC1 (86%)')
ax1.set_title('PC1: Baseline Heart Rate Pattern', fontsize=12, fontweight='bold')
ax1.set_xlabel('Time Point', fontsize=10)
ax1.set_ylabel('Component Loading', fontsize=10)
ax1.grid(True, alpha=0.3)
ax1.legend()

ax2 = plt.subplot(3, 2, 2)
ax2.plot(time_points, pca.eigenvectors[:, 1], 'r-', linewidth=2, label='PC2 (12%)')
ax2.set_title('PC2: Respiratory Variability Pattern', fontsize=12, fontweight='bold')
ax2.set_xlabel('Time Point', fontsize=10)
ax2.set_ylabel('Component Loading', fontsize=10)
ax2.grid(True, alpha=0.3)
ax2.legend()

# Plot 2: Average signals by risk level
ax3 = plt.subplot(3, 2, 3)
low_risk = y_train < 20
med_risk = (y_train >= 20) & (y_train < 35)
high_risk = y_train >= 35

avg_low = np.mean(X_train[low_risk], axis=0)
avg_med = np.mean(X_train[med_risk], axis=0)
avg_high = np.mean(X_train[high_risk], axis=0)

ax3.plot(time_points, avg_low, 'g-', linewidth=2, alpha=0.7, label='Low Risk')
ax3.plot(time_points, avg_med, 'orange', linewidth=2, alpha=0.7, label='Medium Risk')
ax3.plot(time_points, avg_high, 'r-', linewidth=2, alpha=0.7, label='High Risk')
ax3.set_title('Average Heart Rate Patterns by Risk Level', fontsize=12, fontweight='bold')
ax3.set_xlabel('Time Point', fontsize=10)
ax3.set_ylabel('Heart Rate Signal', fontsize=10)
ax3.legend()
ax3.grid(True, alpha=0.3)

# Plot 3: PC1 vs PC2 scatter colored by risk
ax4 = plt.subplot(3, 2, 4)
scatter = ax4.scatter(X_train_pca[:, 0], X_train_pca[:, 1], c=y_train, 
                     cmap='RdYlGn_r', alpha=0.6, s=50)
ax4.set_title('Patient Distribution in PC Space', fontsize=12, fontweight='bold')
ax4.set_xlabel('PC1 (Baseline HR - 86%)', fontsize=10)
ax4.set_ylabel('PC2 (Variability - 12%)', fontsize=10)
cbar = plt.colorbar(scatter, ax=ax4)
cbar.set_label('Risk Score', fontsize=10)
ax4.grid(True, alpha=0.3)

# Plot 4: Individual patients examples
ax5 = plt.subplot(3, 2, 5)
indices = [np.argmin(y_train), np.argsort(y_train)[len(y_train)//2], np.argmax(y_train)]
labels = ['Lowest Risk', 'Medium Risk', 'Highest Risk']
colors = ['green', 'orange', 'red']

for idx, label, color in zip(indices, labels, colors):
    ax5.plot(time_points, X_train[idx], linewidth=2, alpha=0.7, label=f'{label} (Score={y_train[idx]:.1f})', color=color)

ax5.set_title('Example Heart Rate Signals', fontsize=12, fontweight='bold')
ax5.set_xlabel('Time Point', fontsize=10)
ax5.set_ylabel('Heart Rate Signal', fontsize=10)
ax5.legend()
ax5.grid(True, alpha=0.3)

# Plot 5: Variance explained
ax6 = plt.subplot(3, 2, 6)
variance_ratio = pca.get_explained_variance_ratio()
cumulative = np.cumsum(variance_ratio) * 100
components = np.arange(1, 6)

ax6.bar(components, variance_ratio * 100, alpha=0.7, color='steelblue', label='Individual')
ax6.plot(components, cumulative, 'r-o', linewidth=2, markersize=8, label='Cumulative')
ax6.set_title('Variance Explained by Components', fontsize=12, fontweight='bold')
ax6.set_xlabel('Principal Component', fontsize=10)
ax6.set_ylabel('Variance Explained (%)', fontsize=10)
ax6.legend()
ax6.grid(True, alpha=0.3)
ax6.set_xticks(components)

# Add text annotations
for i, (v, c) in enumerate(zip(variance_ratio * 100, cumulative)):
    ax6.text(i+1, v, f'{v:.1f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.suptitle('Heart Rate Signal Analysis: Principal Component Interpretation', 
             fontsize=16, fontweight='bold', y=0.995)
plt.tight_layout()

# Save
output_path = os.path.join(os.path.dirname(data_dir), 'visualizations', 'heart_rate_components.png')
plt.savefig(output_path, dpi=200, bbox_inches='tight')
print(f"✓ Visualization saved: {output_path}")

plt.show()
