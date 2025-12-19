import numpy as np

# Load data
y_train = []
with open('data_heart_rate/y_train.csv', 'r') as f:
    lines = f.readlines()[1:]  # Skip header
    for line in lines:
        val = line.strip()
        if val:
            y_train.append(float(val))

y_test = []
with open('data_heart_rate/y_test.csv', 'r') as f:
    lines = f.readlines()[1:]  # Skip header
    for line in lines:
        val = line.strip()
        if val:
            y_test.append(float(val))

y_all = np.array(y_train + y_test)

print("="*60)
print("RISK SCORE ANALYSIS")
print("="*60)
print(f"\nTotal samples: {len(y_all)}")
print(f"\nRisk Score Range:")
print(f"  Minimum:  {y_all.min():.2f}")
print(f"  Maximum:  {y_all.max():.2f}")
print(f"  Mean:     {y_all.mean():.2f}")
print(f"  Std Dev:  {y_all.std():.2f}")
print(f"\nActual Range: {y_all.min():.2f} to {y_all.max():.2f}")
print(f"\nDoes it fit 0-100 scale? ", end="")
if y_all.min() >= 0 and y_all.max() <= 100:
    print("YES ✓")
else:
    print("PARTIALLY (within 0-100 but not using full range)")

print(f"\nPercentage of 0-100 scale used: {y_all.max():.1f}%")
print("="*60)
