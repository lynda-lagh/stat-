"""
Generate Realistic Heart Rate Data
Creates synthetic heart rate signals with baseline, breathing, variability, and noise
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

def generate_heartrate(n_points=50, baseline=75, breathing_amp=5, hrv_amp=3, 
                       activity_amp=10, noise_level=1.0, random_state=None):
    """
    Generate realistic heart rate signal
    
    Parameters:
    -----------
    n_points : int
        Number of time points (default: 50)
    baseline : float
        Baseline heart rate in bpm (default: 75)
    breathing_amp : float
        Amplitude of breathing effect (default: 5 bpm)
    hrv_amp : float
        Amplitude of heart rate variability (default: 3 bpm)
    activity_amp : float
        Amplitude of activity/stress component (default: 10 bpm)
    noise_level : float
        Standard deviation of measurement noise (default: 1.0)
    random_state : int or None
        Random seed for reproducibility
        
    Returns:
    --------
    hr_signal : array
        Heart rate signal over time
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    # Time points normalized to [0, 1]
    t = np.linspace(0, 1, n_points)
    
    # Components
    baseline_component = baseline
    breathing_component = breathing_amp * np.sin(2 * np.pi * 0.25 * t)  # ~0.25 Hz (15 breaths/min)
    hrv_component = hrv_amp * np.sin(2 * np.pi * 0.1 * t)  # Low frequency variability
    activity_component = activity_amp * np.sin(2 * np.pi * 0.05 * t)  # Very low frequency (stress/activity)
    noise_component = np.random.normal(0, noise_level, n_points)
    
    # Combined signal
    hr_signal = (baseline_component + 
                 breathing_component + 
                 hrv_component + 
                 activity_component + 
                 noise_component)
    
    return hr_signal


def calculate_risk_score(hr_signal):
    """
    Calculate cardiovascular risk score from heart rate signal
    
    Risk factors:
    - High average HR → higher risk
    - Low variability (HRV) → higher risk
    - Irregularities → higher risk
    """
    # Average heart rate
    avg_hr = np.mean(hr_signal)
    
    # Heart rate variability (standard deviation)
    hrv = np.std(hr_signal)
    
    # Maximum heart rate
    max_hr = np.max(hr_signal)
    
    # Calculate risk score (0-100)
    # Higher average = higher risk (normalize around 75 bpm)
    avg_risk = max(0, (avg_hr - 60) * 2)
    
    # Lower variability = higher risk (inverse relationship)
    hrv_risk = max(0, 50 - hrv * 3)
    
    # Very high max HR = higher risk
    max_risk = max(0, (max_hr - 85) * 1.5)
    
    # Combined risk score
    risk_score = np.clip(avg_risk * 0.4 + hrv_risk * 0.3 + max_risk * 0.3, 0, 100)
    
    return risk_score


def generate_dataset(n_train=96, n_test=24, n_points=50, random_state=42):
    """
    Generate complete heart rate dataset
    
    Parameters:
    -----------
    n_train : int
        Number of training samples
    n_test : int
        Number of test samples
    n_points : int
        Number of time points per signal
    random_state : int
        Random seed
        
    Returns:
    --------
    X_train, y_train, X_test, y_test
    """
    np.random.seed(random_state)
    
    n_total = n_train + n_test
    
    # Generate diverse patients
    X = []
    y = []
    
    for i in range(n_total):
        # Vary baseline (60-90 bpm)
        baseline = np.random.uniform(60, 90)
        
        # Vary breathing amplitude (3-8 bpm)
        breathing_amp = np.random.uniform(3, 8)
        
        # Vary HRV amplitude (2-6 bpm)
        hrv_amp = np.random.uniform(2, 6)
        
        # Vary activity level (5-15 bpm)
        activity_amp = np.random.uniform(5, 15)
        
        # Vary noise (0.5-2 bpm)
        noise_level = np.random.uniform(0.5, 2.0)
        
        # Generate signal
        hr_signal = generate_heartrate(
            n_points=n_points,
            baseline=baseline,
            breathing_amp=breathing_amp,
            hrv_amp=hrv_amp,
            activity_amp=activity_amp,
            noise_level=noise_level,
            random_state=random_state + i
        )
        
        # Calculate risk score
        risk_score = calculate_risk_score(hr_signal)
        
        X.append(hr_signal)
        y.append(risk_score)
    
    X = np.array(X)
    y = np.array(y)
    
    # Split train/test
    X_train = X[:n_train]
    y_train = y[:n_train]
    X_test = X[n_train:]
    y_test = y[n_train:]
    
    return X_train, y_train, X_test, y_test


def save_dataset(X_train, y_train, X_test, y_test, output_dir='data_heart_rate'):
    """Save generated dataset to CSV files"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save with column headers
    pd.DataFrame(X_train).to_csv(os.path.join(output_dir, 'X_train.csv'), index=False)
    pd.DataFrame(y_train, columns=['target']).to_csv(os.path.join(output_dir, 'y_train.csv'), index=False)
    pd.DataFrame(X_test).to_csv(os.path.join(output_dir, 'X_test.csv'), index=False)
    pd.DataFrame(y_test, columns=['target']).to_csv(os.path.join(output_dir, 'y_test.csv'), index=False)
    
    print(f"✓ Dataset saved to: {output_dir}/")
    print(f"  - X_train.csv: {X_train.shape}")
    print(f"  - y_train.csv: {y_train.shape}")
    print(f"  - X_test.csv: {X_test.shape}")
    print(f"  - y_test.csv: {y_test.shape}")


def visualize_generated_data(X_train, y_train):
    """Visualize the generated heart rate data"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Example signals
    ax = axes[0, 0]
    for i in range(5):
        ax.plot(X_train[i], alpha=0.7, linewidth=2, label=f'Patient {i+1} (Risk={y_train[i]:.1f})')
    ax.set_title('Example Heart Rate Signals', fontsize=12, fontweight='bold')
    ax.set_xlabel('Time Point', fontsize=10)
    ax.set_ylabel('Heart Rate (bpm)', fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Risk score distribution
    ax = axes[0, 1]
    ax.hist(y_train, bins=20, color='steelblue', alpha=0.7, edgecolor='black')
    ax.set_title('Risk Score Distribution', fontsize=12, fontweight='bold')
    ax.set_xlabel('Cardiovascular Risk Score (0-100)', fontsize=10)
    ax.set_ylabel('Frequency', fontsize=10)
    ax.axvline(30, color='green', linestyle='--', label='Low Risk Threshold')
    ax.axvline(50, color='orange', linestyle='--', label='High Risk Threshold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Signals by risk category
    ax = axes[1, 0]
    low_risk = y_train < 30
    med_risk = (y_train >= 30) & (y_train < 50)
    high_risk = y_train >= 50
    
    if np.any(low_risk):
        ax.plot(np.mean(X_train[low_risk], axis=0), 'g-', linewidth=3, label=f'Low Risk (n={np.sum(low_risk)})')
    if np.any(med_risk):
        ax.plot(np.mean(X_train[med_risk], axis=0), 'orange', linewidth=3, label=f'Med Risk (n={np.sum(med_risk)})')
    if np.any(high_risk):
        ax.plot(np.mean(X_train[high_risk], axis=0), 'r-', linewidth=3, label=f'High Risk (n={np.sum(high_risk)})')
    
    ax.set_title('Average Signal by Risk Category', fontsize=12, fontweight='bold')
    ax.set_xlabel('Time Point', fontsize=10)
    ax.set_ylabel('Heart Rate (bpm)', fontsize=10)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Scatter - Mean HR vs Risk
    ax = axes[1, 1]
    mean_hr = np.mean(X_train, axis=1)
    std_hr = np.std(X_train, axis=1)
    scatter = ax.scatter(mean_hr, std_hr, c=y_train, cmap='RdYlGn_r', alpha=0.6, s=50)
    ax.set_title('Heart Rate Characteristics', fontsize=12, fontweight='bold')
    ax.set_xlabel('Mean Heart Rate (bpm)', fontsize=10)
    ax.set_ylabel('HRV (Std Dev)', fontsize=10)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Risk Score', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.suptitle('Generated Heart Rate Dataset', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    return fig


if __name__ == "__main__":
    print("=" * 80)
    print("GENERATING REALISTIC HEART RATE DATA")
    print("=" * 80)
    print("\nUsing mathematical formula:")
    print("HR(t) = baseline + breathing·sin(2πf₁t) + HRV·sin(2πf₂t) + activity·sin(2πf₃t) + noise")
    print()
    
    # Generate dataset
    print("Generating dataset...")
    X_train, y_train, X_test, y_test = generate_dataset(
        n_train=96, 
        n_test=24, 
        n_points=50, 
        random_state=42
    )
    
    print(f"\n✓ Generated:")
    print(f"  Training: {X_train.shape[0]} patients × {X_train.shape[1]} time points")
    print(f"  Test: {X_test.shape[0]} patients × {X_test.shape[1]} time points")
    print(f"\n  Risk Score Range: {y_train.min():.2f} - {y_train.max():.2f}")
    print(f"  Risk Score Mean: {y_train.mean():.2f}")
    
    # Save dataset
    print("\nSaving dataset...")
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'data_heart_rate')
    save_dataset(X_train, y_train, X_test, y_test, output_dir)
    
    # Visualize
    print("\nCreating visualization...")
    fig = visualize_generated_data(X_train, y_train)
    vis_path = os.path.join(os.path.dirname(__file__), '..', 'visualizations', 'generated_heart_rate_data.png')
    fig.savefig(vis_path, dpi=200, bbox_inches='tight')
    print(f"✓ Visualization saved: {vis_path}")
    
    print("\n" + "=" * 80)
    print("✅ REALISTIC HEART RATE DATA GENERATED!")
    print("=" * 80)
    print("\nNext steps:")
    print("  1. Review: visualizations/generated_heart_rate_data.png")
    print("  2. Use new data: data_heart_rate/ folder")
    print("  3. Or keep current data (both work fine!)")
    print("=" * 80)
