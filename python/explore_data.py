"""
Quick data exploration to understand what type of data we're using
"""
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load data
import os
script_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(os.path.dirname(script_dir), 'data')

X = pd.read_csv(os.path.join(data_dir, 'X_train.csv')).values
y = pd.read_csv(os.path.join(data_dir, 'y_train.csv')).values.ravel()

print("=" * 60)
print("DATA EXPLORATION")
print("=" * 60)
print(f"\nData shape: {X.shape[0]} samples × {X.shape[1]} features")
print(f"Target shape: {len(y)} values")
print(f"\nTarget range: {y.min():.2f} to {y.max():.2f}")
print(f"Target mean: {y.mean():.2f}")

# Analyze first few samples
print("\n" + "=" * 60)
print("SAMPLE ANALYSIS")
print("=" * 60)
for i in range(3):
    print(f"\nSample {i+1}:")
    print(f"  Values range: {X[i].min():.2f} to {X[i].max():.2f}")
    print(f"  Target value: {y[i]:.2f}")
    print(f"  Max position: {X[i].argmax()}")

# Create visualization
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Show first 10 curves
for i in range(10):
    ax1.plot(X[i], alpha=0.6, linewidth=2)
ax1.set_title('First 10 Samples (Functional Curves)', fontsize=12, fontweight='bold')
ax1.set_xlabel('Position Index (0-49)', fontsize=10)
ax1.set_ylabel('Value', fontsize=10)
ax1.grid(True, alpha=0.3)

# Plot 2: Target distribution
ax2.hist(y, bins=20, color='steelblue', alpha=0.7, edgecolor='black')
ax2.set_title('Target Value Distribution', fontsize=12, fontweight='bold')
ax2.set_xlabel('Target Value', fontsize=10)
ax2.set_ylabel('Frequency', fontsize=10)
ax2.grid(True, alpha=0.3)

# Plot 3: Show 3 specific curves with targets
colors = ['red', 'green', 'blue']
for i in range(3):
    ax3.plot(X[i], color=colors[i], linewidth=2, 
             label=f'Sample {i+1} (target={y[i]:.1f})', alpha=0.7)
ax3.set_title('Individual Curves with Target Values', fontsize=12, fontweight='bold')
ax3.set_xlabel('Position Index (0-49)', fontsize=10)
ax3.set_ylabel('Value', fontsize=10)
ax3.legend()
ax3.grid(True, alpha=0.3)

# Plot 4: Find peak positions
peaks = [X[i].argmax() for i in range(len(X))]
ax4.scatter(peaks, y, alpha=0.6, s=50, color='darkgreen')
ax4.set_title('Target vs Peak Position', fontsize=12, fontweight='bold')
ax4.set_xlabel('Peak Position in Curve', fontsize=10)
ax4.set_ylabel('Target Value', fontsize=10)
ax4.grid(True, alpha=0.3)

plt.tight_layout()
output_path = os.path.join(os.path.dirname(script_dir), 'visualizations', 'data_exploration.png')
plt.savefig(output_path, dpi=200, bbox_inches='tight')
print("\n" + "=" * 60)
print(f"✓ Visualization saved: {output_path}")
print("=" * 60)

# Data type conclusion
print("\n" + "=" * 60)
print("DATA TYPE CONCLUSION")
print("=" * 60)
print("\nThis is FUNCTIONAL DATA:")
print("  • Each sample = curve with 50 points")
print("  • Target = some property of the curve (maybe max value, area, etc.)")
print("  • NOT real house data")
print("  • Likely SYNTHETIC data from polynomial or smooth functions")
print("\n" + "=" * 60)
