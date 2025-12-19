"""
Visualization of Heart Rate Signal Components
Shows how baseline, breathing, HRV, activity, and noise combine to form the final HR signal
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# Set random seed for reproducibility
np.random.seed(42)

# Parameters
n_points = 50  # 50 time points
t = np.linspace(0, 50, n_points)  # Time points

# Component parameters (matching your specifications)
baseline = 75  # Mid-range: 60-90 bpm
breathing_amplitude = 5  # ±5 bpm
breathing_freq = 0.25  # Hz (15 breaths/min)
hrv_amplitude = 3  # ±3 bpm
hrv_freq = 0.10  # Hz
activity_amplitude = 10  # ±10 bpm
activity_freq = 0.05  # Hz
noise_std = 1  # σ=1 bpm

# Generate each component
component_baseline = np.ones(n_points) * baseline
component_breathing = breathing_amplitude * np.sin(2 * np.pi * breathing_freq * t)
component_hrv = hrv_amplitude * np.sin(2 * np.pi * hrv_freq * t)
component_activity = activity_amplitude * np.sin(2 * np.pi * activity_freq * t)
component_noise = np.random.normal(0, noise_std, n_points)

# Cumulative components (showing build-up)
signal_1 = component_baseline
signal_2 = signal_1 + component_breathing
signal_3 = signal_2 + component_hrv
signal_4 = signal_3 + component_activity
signal_5 = signal_4 + component_noise  # Final complete signal

# Create comprehensive figure
fig = plt.figure(figsize=(16, 12))
gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.35, wspace=0.25)

# Color scheme
colors = {
    'baseline': '#2E86AB',
    'breathing': '#A23B72',
    'hrv': '#F18F01',
    'activity': '#C73E1D',
    'noise': '#6A994E',
    'final': '#1B4965'
}

# ========== ROW 1: Individual Components ==========
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(t, component_baseline, color=colors['baseline'], linewidth=2.5, label='Baseline')
ax1.axhline(y=baseline, color='gray', linestyle='--', alpha=0.5)
ax1.fill_between(t, baseline-2, baseline+2, alpha=0.2, color=colors['baseline'])
ax1.set_ylabel('Heart Rate (bpm)', fontsize=11, fontweight='bold')
ax1.set_title('Component 1: Baseline Heart Rate\n(Constant: 75 bpm)', 
              fontsize=12, fontweight='bold', color=colors['baseline'])
ax1.grid(True, alpha=0.3)
ax1.set_xlim(0, 50)
ax1.set_ylim(60, 90)
ax1.legend(loc='upper right', fontsize=10)

ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(t, component_breathing, color=colors['breathing'], linewidth=2.5, label='Breathing')
ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
ax2.fill_between(t, component_breathing, 0, alpha=0.3, color=colors['breathing'])
ax2.set_ylabel('Deviation (bpm)', fontsize=11, fontweight='bold')
ax2.set_title('Component 2: Breathing Effect\n(0.25 Hz, ±5 bpm, RSA)', 
              fontsize=12, fontweight='bold', color=colors['breathing'])
ax2.grid(True, alpha=0.3)
ax2.set_xlim(0, 50)
ax2.legend(loc='upper right', fontsize=10)
ax2.text(0.02, 0.98, 'Respiratory Sinus Arrhythmia\n15 breaths/min', 
         transform=ax2.transAxes, fontsize=9, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# ========== ROW 2: More Components ==========
ax3 = fig.add_subplot(gs[1, 0])
ax3.plot(t, component_hrv, color=colors['hrv'], linewidth=2.5, label='HRV')
ax3.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
ax3.fill_between(t, component_hrv, 0, alpha=0.3, color=colors['hrv'])
ax3.set_ylabel('Deviation (bpm)', fontsize=11, fontweight='bold')
ax3.set_title('Component 3: Heart Rate Variability\n(0.10 Hz, ±3 bpm, Autonomic)', 
              fontsize=12, fontweight='bold', color=colors['hrv'])
ax3.grid(True, alpha=0.3)
ax3.set_xlim(0, 50)
ax3.legend(loc='upper right', fontsize=10)
ax3.text(0.02, 0.98, 'Slower autonomic\nfluctuations', 
         transform=ax3.transAxes, fontsize=9, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

ax4 = fig.add_subplot(gs[1, 1])
ax4.plot(t, component_activity, color=colors['activity'], linewidth=2.5, label='Activity')
ax4.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
ax4.fill_between(t, component_activity, 0, alpha=0.3, color=colors['activity'])
ax4.set_ylabel('Deviation (bpm)', fontsize=11, fontweight='bold')
ax4.set_title('Component 4: Activity/Stress\n(0.05 Hz, ±10 bpm, Long-term)', 
              fontsize=12, fontweight='bold', color=colors['activity'])
ax4.grid(True, alpha=0.3)
ax4.set_xlim(0, 50)
ax4.legend(loc='upper right', fontsize=10)
ax4.text(0.02, 0.98, 'Very slow variations\nfrom movement/stress', 
         transform=ax4.transAxes, fontsize=9, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# ========== ROW 3: Cumulative Build-up ==========
ax5 = fig.add_subplot(gs[2, :])

# Plot cumulative build-up with labels
ax5.plot(t, signal_1, color=colors['baseline'], linewidth=2, alpha=0.6, 
         label='1. Baseline only', linestyle='-')
ax5.plot(t, signal_2, color=colors['breathing'], linewidth=2, alpha=0.7, 
         label='2. + Breathing', linestyle='-')
ax5.plot(t, signal_3, color=colors['hrv'], linewidth=2, alpha=0.8, 
         label='3. + HRV', linestyle='-')
ax5.plot(t, signal_4, color=colors['activity'], linewidth=2, alpha=0.9, 
         label='4. + Activity', linestyle='-')
ax5.plot(t, signal_5, color=colors['final'], linewidth=3, 
         label='5. + Noise = FINAL SIGNAL', linestyle='-', marker='o', markersize=4)

# Add shaded regions showing the contribution of each component
ax5.fill_between(t, signal_1, signal_2, alpha=0.15, color=colors['breathing'], 
                 label='_nolegend_')
ax5.fill_between(t, signal_2, signal_3, alpha=0.15, color=colors['hrv'], 
                 label='_nolegend_')
ax5.fill_between(t, signal_3, signal_4, alpha=0.15, color=colors['activity'], 
                 label='_nolegend_')

ax5.set_xlabel('Time Point (measurement #)', fontsize=12, fontweight='bold')
ax5.set_ylabel('Heart Rate (bpm)', fontsize=12, fontweight='bold')
ax5.set_title('Cumulative Build-Up: How All Components Combine to Form the Final Heart Rate Signal', 
              fontsize=13, fontweight='bold', pad=15)
ax5.grid(True, alpha=0.3)
ax5.set_xlim(0, 50)
ax5.set_ylim(55, 100)
ax5.legend(loc='upper right', fontsize=11, ncol=2, framealpha=0.95)

# Add annotations showing the formula
formula_text = r'$HR(t) = \beta_0 + A_1\sin(2\pi f_1 t) + A_2\sin(2\pi f_2 t) + A_3\sin(2\pi f_3 t) + \varepsilon$'
ax5.text(0.5, 0.02, formula_text, transform=ax5.transAxes, 
         fontsize=11, ha='center', style='italic',
         bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

# Add text box with statistics
stats_text = f'Statistics:\n' \
             f'Mean: {np.mean(signal_5):.1f} bpm\n' \
             f'Std: {np.std(signal_5):.1f} bpm\n' \
             f'Range: {np.min(signal_5):.1f}-{np.max(signal_5):.1f} bpm'
ax5.text(0.02, 0.98, stats_text, transform=ax5.transAxes, 
         fontsize=10, verticalalignment='top', family='monospace',
         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))

# Overall title
fig.suptitle('Heart Rate Signal Decomposition: Understanding Each Component', 
             fontsize=16, fontweight='bold', y=0.995)

plt.savefig('c:/Users/lynda/OneDrive/Bureau/new_version_stat/visualizations/heart_rate_components_detailed.png', 
            dpi=300, bbox_inches='tight', facecolor='white')
print("✅ Saved: heart_rate_components_detailed.png")

# ========== CREATE SECOND FIGURE: Side-by-side comparison ==========
fig2, axes = plt.subplots(6, 1, figsize=(14, 14), sharex=True)
fig2.subplots_adjust(hspace=0.4)

# 1. Baseline
axes[0].plot(t, component_baseline, color=colors['baseline'], linewidth=2.5)
axes[0].fill_between(t, 60, 90, alpha=0.1, color=colors['baseline'])
axes[0].set_ylabel('HR (bpm)', fontsize=10, fontweight='bold')
axes[0].set_title('Baseline (β₀ = 75 bpm)', fontsize=11, fontweight='bold', 
                  color=colors['baseline'], loc='left')
axes[0].grid(True, alpha=0.3)
axes[0].set_ylim(60, 90)
axes[0].axhline(y=75, color='red', linestyle='--', alpha=0.5, linewidth=1)

# 2. Breathing
axes[1].plot(t, component_breathing, color=colors['breathing'], linewidth=2.5)
axes[1].fill_between(t, component_breathing, 0, alpha=0.3, color=colors['breathing'])
axes[1].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
axes[1].set_ylabel('Δ (bpm)', fontsize=10, fontweight='bold')
axes[1].set_title('Breathing (f₁=0.25 Hz, A₁=5 bpm) - 15 breaths/min', 
                  fontsize=11, fontweight='bold', color=colors['breathing'], loc='left')
axes[1].grid(True, alpha=0.3)
axes[1].set_ylim(-8, 8)

# 3. HRV
axes[2].plot(t, component_hrv, color=colors['hrv'], linewidth=2.5)
axes[2].fill_between(t, component_hrv, 0, alpha=0.3, color=colors['hrv'])
axes[2].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
axes[2].set_ylabel('Δ (bpm)', fontsize=10, fontweight='bold')
axes[2].set_title('HRV (f₂=0.10 Hz, A₂=3 bpm) - Autonomic regulation', 
                  fontsize=11, fontweight='bold', color=colors['hrv'], loc='left')
axes[2].grid(True, alpha=0.3)
axes[2].set_ylim(-5, 5)

# 4. Activity
axes[3].plot(t, component_activity, color=colors['activity'], linewidth=2.5)
axes[3].fill_between(t, component_activity, 0, alpha=0.3, color=colors['activity'])
axes[3].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
axes[3].set_ylabel('Δ (bpm)', fontsize=10, fontweight='bold')
axes[3].set_title('Activity (f₃=0.05 Hz, A₃=10 bpm) - Movement/stress', 
                  fontsize=11, fontweight='bold', color=colors['activity'], loc='left')
axes[3].grid(True, alpha=0.3)
axes[3].set_ylim(-15, 15)

# 5. Noise
axes[4].plot(t, component_noise, color=colors['noise'], linewidth=2, marker='o', markersize=3)
axes[4].axhline(y=0, color='gray', linestyle='--', alpha=0.5)
axes[4].fill_between(t, -noise_std, noise_std, alpha=0.2, color=colors['noise'], 
                     label=f'±1σ (±{noise_std} bpm)')
axes[4].set_ylabel('Δ (bpm)', fontsize=10, fontweight='bold')
axes[4].set_title('Noise (ε ~ N(0, σ²), σ=1 bpm) - Measurement error', 
                  fontsize=11, fontweight='bold', color=colors['noise'], loc='left')
axes[4].grid(True, alpha=0.3)
axes[4].set_ylim(-4, 4)
axes[4].legend(loc='upper right', fontsize=9)

# 6. Final Combined Signal
axes[5].plot(t, signal_5, color=colors['final'], linewidth=3, marker='o', markersize=5)
axes[5].fill_between(t, signal_5, baseline, alpha=0.2, color=colors['final'])
axes[5].axhline(y=baseline, color='red', linestyle='--', alpha=0.5, linewidth=1.5, 
                label=f'Baseline ({baseline} bpm)')
axes[5].set_xlabel('Time Point (measurement #)', fontsize=11, fontweight='bold')
axes[5].set_ylabel('HR (bpm)', fontsize=10, fontweight='bold')
axes[5].set_title('FINAL SIGNAL = Sum of All Components', 
                  fontsize=12, fontweight='bold', color=colors['final'], loc='left')
axes[5].grid(True, alpha=0.3)
axes[5].set_ylim(55, 100)
axes[5].legend(loc='upper right', fontsize=9)
axes[5].set_xlim(0, 50)

# Statistics box
stats = f'Mean={np.mean(signal_5):.1f}, SD={np.std(signal_5):.1f}, Min={np.min(signal_5):.1f}, Max={np.max(signal_5):.1f}'
axes[5].text(0.5, 0.95, stats, transform=axes[5].transAxes, 
             fontsize=9, ha='center', va='top', family='monospace',
             bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.6))

fig2.suptitle('Heart Rate Components: Stacked View Showing Individual Contributions', 
              fontsize=15, fontweight='bold', y=0.995)

plt.savefig('c:/Users/lynda/OneDrive/Bureau/new_version_stat/visualizations/heart_rate_components_stacked.png', 
            dpi=300, bbox_inches='tight', facecolor='white')
print("✅ Saved: heart_rate_components_stacked.png")

plt.show()

print("\n" + "="*70)
print("COMPONENT ANALYSIS COMPLETE!")
print("="*70)
print(f"\n📊 Generated 2 comprehensive visualizations:")
print(f"   1. heart_rate_components_detailed.png - 6-panel detailed view")
print(f"   2. heart_rate_components_stacked.png - Stacked comparison view")
print(f"\n📈 Signal Statistics:")
print(f"   Final HR Mean: {np.mean(signal_5):.2f} bpm")
print(f"   Final HR Std:  {np.std(signal_5):.2f} bpm")
print(f"   Final HR Range: [{np.min(signal_5):.1f}, {np.max(signal_5):.1f}] bpm")
print(f"\n🔍 Component Contributions to Variance:")
total_var = np.var(signal_5 - baseline)
print(f"   Breathing:  {np.var(component_breathing)/total_var*100:.1f}%")
print(f"   HRV:        {np.var(component_hrv)/total_var*100:.1f}%")
print(f"   Activity:   {np.var(component_activity)/total_var*100:.1f}%")
print(f"   Noise:      {np.var(component_noise)/total_var*100:.1f}%")
print("="*70)
