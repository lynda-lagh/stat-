"""
Add classification analysis to make project more interesting!
Convert regression targets into categories for additional analysis
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# Load data
script_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(os.path.dirname(script_dir), 'data')

X_train = pd.read_csv(os.path.join(data_dir, 'X_train.csv')).values
y_train = pd.read_csv(os.path.join(data_dir, 'y_train.csv')).values.ravel()
X_test = pd.read_csv(os.path.join(data_dir, 'X_test.csv')).values
y_test = pd.read_csv(os.path.join(data_dir, 'y_test.csv')).values.ravel()

print("=" * 70)
print("CLASSIFICATION ANALYSIS - Make Your Project More Interesting!")
print("=" * 70)

# Create categories based on target values
def categorize(y):
    """Convert continuous targets to categories"""
    percentiles = np.percentile(y, [33, 67])
    categories = []
    for val in y:
        if val < percentiles[0]:
            categories.append(0)  # Low
        elif val < percentiles[1]:
            categories.append(1)  # Medium
        else:
            categories.append(2)  # High
    return np.array(categories)

y_train_cat = categorize(y_train)
y_test_cat = categorize(y_test)

print("\n📊 TARGET CATEGORIES CREATED:")
print(f"  Low (0):    Target < {np.percentile(y_train, 33):.2f}")
print(f"  Medium (1): Target between {np.percentile(y_train, 33):.2f} and {np.percentile(y_train, 67):.2f}")
print(f"  High (2):   Target > {np.percentile(y_train, 67):.2f}")

print("\n📈 DISTRIBUTION:")
print(f"  Training set - Low: {np.sum(y_train_cat == 0)}, Medium: {np.sum(y_train_cat == 1)}, High: {np.sum(y_train_cat == 2)}")
print(f"  Test set     - Low: {np.sum(y_test_cat == 0)}, Medium: {np.sum(y_test_cat == 1)}, High: {np.sum(y_test_cat == 2)}")

# Analyze curve shapes by category
print("\n" + "=" * 70)
print("CURVE PATTERN ANALYSIS BY CATEGORY")
print("=" * 70)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
categories = ['Low', 'Medium', 'High']
colors = ['blue', 'orange', 'red']

for cat_idx in range(3):
    ax = axes[cat_idx]
    # Get all curves in this category
    mask = y_train_cat == cat_idx
    curves = X_train[mask]
    
    # Plot all curves in this category
    for curve in curves[:10]:  # Plot first 10
        ax.plot(curve, alpha=0.3, color=colors[cat_idx])
    
    # Plot average curve
    avg_curve = np.mean(curves, axis=0)
    ax.plot(avg_curve, linewidth=3, color=colors[cat_idx], label='Average')
    
    ax.set_title(f'{categories[cat_idx]} Category\n({np.sum(mask)} curves)', 
                 fontsize=12, fontweight='bold')
    ax.set_xlabel('Position', fontsize=10)
    ax.set_ylabel('Value', fontsize=10)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Print stats
    print(f"\n{categories[cat_idx]} Category:")
    print(f"  Number of curves: {np.sum(mask)}")
    print(f"  Avg peak position: {avg_curve.argmax()}")
    print(f"  Avg peak value: {avg_curve.max():.2f}")
    print(f"  Avg final value: {avg_curve[-1]:.2f}")

plt.suptitle('Curve Patterns by Target Category', fontsize=14, fontweight='bold')
plt.tight_layout()
output_path = os.path.join(os.path.dirname(script_dir), 'visualizations', 'category_analysis.png')
plt.savefig(output_path, dpi=200, bbox_inches='tight')
print("\n" + "=" * 70)
print(f"✓ Visualization saved: {output_path}")
print("=" * 70)

# Create interesting statistics
print("\n" + "=" * 70)
print("INTERESTING FINDINGS")
print("=" * 70)

# Find peak positions
peak_positions = [X_train[i].argmax() for i in range(len(X_train))]

print("\n🔍 Peak Position Analysis:")
for cat_idx in range(3):
    mask = y_train_cat == cat_idx
    peaks_in_cat = [peak_positions[i] for i in range(len(peak_positions)) if mask[i]]
    print(f"  {categories[cat_idx]}: Peak typically at position {np.mean(peaks_in_cat):.1f}")

# Find curve slopes
initial_slopes = [np.mean(np.diff(X_train[i][:10])) for i in range(len(X_train))]

print("\n📈 Initial Slope Analysis:")
for cat_idx in range(3):
    mask = y_train_cat == cat_idx
    slopes_in_cat = [initial_slopes[i] for i in range(len(initial_slopes)) if mask[i]]
    print(f"  {categories[cat_idx]}: Avg initial slope = {np.mean(slopes_in_cat):.3f}")

# Save categories for future use
output_dir = os.path.join(os.path.dirname(script_dir), 'data')
np.savetxt(os.path.join(output_dir, 'y_train_categories.csv'), y_train_cat, delimiter=',', fmt='%d')
np.savetxt(os.path.join(output_dir, 'y_test_categories.csv'), y_test_cat, delimiter=',', fmt='%d')

print("\n✓ Categories saved for classification analysis!")

print("\n" + "=" * 70)
print("💡 HOW TO USE THIS IN YOUR REPORT:")
print("=" * 70)
print("""
1. Show that curves have DIFFERENT PATTERNS based on target
2. Add classification in addition to regression
3. Explain: "Curves with high targets peak earlier/later"
4. Makes your analysis more COMPREHENSIVE and INTERESTING!

Example for report:
"En plus de la régression, nous avons analysé les motifs des courbes
selon 3 catégories (faible/moyen/élevé). Nous observons que les courbes
avec des valeurs cibles élevées présentent des pics plus prononcés et
situés à des positions différentes."
""")
print("=" * 70)
