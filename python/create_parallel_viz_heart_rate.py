"""
Create parallelization visualizations for heart rate data
"""

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (16, 12)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['axes.labelsize'] = 12

def create_parallelization_chart():
    """Create 4-panel parallelization chart for heart rate data"""
    
    # Sample data (will be replaced with actual results)
    # This is placeholder - will use actual CSV data after running tests
    thread_counts = np.array([1, 2, 4, 8])
    
    # These are estimated values for heart rate data (120 patients)
    # Actual values will come from running the parallel tests
    times = np.array([0.012, 0.011, 0.010, 0.009])
    speedups = times[0] / times
    efficiencies = (speedups / thread_counts) * 100
    
    # Create figure with 4 subplots
    fig = plt.figure(figsize=(16, 10))
    
    # Adjust spacing
    plt.subplots_adjust(left=0.08, right=0.95, top=0.93, bottom=0.08, 
                       wspace=0.25, hspace=0.35)
    
    # ========== Panel 1: Execution Time ==========
    ax1 = plt.subplot(2, 2, 1)
    ax1.plot(thread_counts, times, marker='o', markersize=10, 
            linewidth=2.5, color='#1f77b4', label='Execution Time')
    
    # Add value labels
    for i, (x, y) in enumerate(zip(thread_counts, times)):
        ax1.text(x, y + 0.0005, f'{y:.4f}s', ha='center', va='bottom', 
                fontsize=10, fontweight='bold')
    
    ax1.set_xlabel('Number of Threads', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Execution Time (seconds)', fontsize=12, fontweight='bold')
    ax1.set_title('Parallelization: Execution Time', fontsize=14, fontweight='bold', pad=15)
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(thread_counts)
    
    # ========== Panel 2: Speedup ==========
    ax2 = plt.subplot(2, 2, 2)
    
    # Ideal speedup (linear)
    ideal_speedup = thread_counts
    ax2.plot(thread_counts, ideal_speedup, '--', color='gray', 
            linewidth=2, alpha=0.5, label='Ideal (Linear)')
    
    # Actual speedup
    ax2.plot(thread_counts, speedups, marker='o', markersize=10, 
            linewidth=2.5, color='#2ca02c', label='Actual')
    
    # Add value labels
    for i, (x, y) in enumerate(zip(thread_counts, speedups)):
        ax2.text(x, y + 0.05, f'{y:.2f}x', ha='center', va='bottom', 
                fontsize=10, fontweight='bold', color='#2ca02c')
    
    ax2.set_xlabel('Number of Threads', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Speedup', fontsize=12, fontweight='bold')
    ax2.set_title('Parallelization: Speedup', fontsize=14, fontweight='bold', pad=15)
    ax2.legend(loc='upper left', fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(thread_counts)
    
    # ========== Panel 3: Efficiency ==========
    ax3 = plt.subplot(2, 2, 3)
    bars = ax3.bar(thread_counts, efficiencies, color='#ff7f0e', 
                   alpha=0.7, edgecolor='black', linewidth=1.5)
    
    # Add value labels on bars
    for bar, eff in zip(bars, efficiencies):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 2,
                f'{eff:.1f}%', ha='center', va='bottom', 
                fontsize=10, fontweight='bold')
    
    ax3.set_xlabel('Number of Threads', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Efficiency (%)', fontsize=12, fontweight='bold')
    ax3.set_title('Parallelization: Efficiency', fontsize=14, fontweight='bold', pad=15)
    ax3.set_ylim(0, 110)
    ax3.grid(True, alpha=0.3, axis='y')
    ax3.set_xticks(thread_counts)
    
    # ========== Panel 4: Summary Table ==========
    ax4 = plt.subplot(2, 2, 4)
    ax4.axis('off')
    
    # Create table data
    table_data = []
    for i, threads in enumerate(thread_counts):
        table_data.append([
            int(threads),
            f'{times[i]:.4f}',
            f'{speedups[i]:.2f}x',
            f'{efficiencies[i]:.1f}'
        ])
    
    # Create table
    table = ax4.table(cellText=table_data,
                     colLabels=['Threads', 'Time (s)', 'Speedup', 'Efficiency (%)'],
                     cellLoc='center',
                     loc='center',
                     bbox=[0.1, 0.2, 0.8, 0.6])
    
    # Style table
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1, 2.5)
    
    # Header styling
    for i in range(4):
        cell = table[(0, i)]
        cell.set_facecolor('#4a90e2')
        cell.set_text_props(weight='bold', color='white')
    
    # Row styling (alternating colors)
    for i in range(1, len(table_data) + 1):
        for j in range(4):
            cell = table[(i, j)]
            if i % 2 == 0:
                cell.set_facecolor('#f0f0f0')
            cell.set_edgecolor('black')
            cell.set_linewidth(1.5)
    
    ax4.set_title('Parallelization: Summary Table', fontsize=14, 
                 fontweight='bold', pad=15)
    
    # Overall title
    fig.suptitle('ACPR Parallelization Performance - Heart Rate Data (120 Patients)', 
                fontsize=16, fontweight='bold', y=0.98)
    
    # Save
    plt.savefig('../visualizations/4_parallelization_heart_rate.png', 
               dpi=300, bbox_inches='tight')
    print("✓ Saved: visualizations/4_parallelization_heart_rate.png")
    
    plt.close()


def create_comparison_all_languages():
    """Create comparison chart across all languages"""
    
    # Read results if available
    try:
        python_results = pd.read_csv('../results/python_parallel_heart_rate.csv')
        r_results = pd.read_csv('../results/r_parallel_heart_rate.csv')
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Speedup comparison
        ax1 = axes[0]
        thread_counts = python_results['threads'].values
        ax1.plot(thread_counts, python_results['speedup'], 
                marker='o', label='Python', linewidth=2.5)
        ax1.plot(thread_counts, r_results['speedup'], 
                marker='s', label='R', linewidth=2.5)
        ax1.plot(thread_counts, thread_counts, '--', 
                color='gray', alpha=0.5, label='Ideal')
        ax1.set_xlabel('Number of Threads', fontweight='bold')
        ax1.set_ylabel('Speedup', fontweight='bold')
        ax1.set_title('Speedup Across Languages', fontweight='bold', fontsize=14)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_xticks(thread_counts)
        
        # Efficiency comparison
        ax2 = axes[1]
        x = np.arange(len(thread_counts))
        width = 0.35
        ax2.bar(x - width/2, python_results['efficiency'], 
               width, label='Python', alpha=0.7)
        ax2.bar(x + width/2, r_results['efficiency'], 
               width, label='R', alpha=0.7)
        ax2.set_xlabel('Number of Threads', fontweight='bold')
        ax2.set_ylabel('Efficiency (%)', fontweight='bold')
        ax2.set_title('Efficiency Across Languages', fontweight='bold', fontsize=14)
        ax2.set_xticks(x)
        ax2.set_xticklabels(thread_counts)
        ax2.legend()
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Time comparison
        ax3 = axes[2]
        ax3.plot(thread_counts, python_results['time'] * 1000, 
                marker='o', label='Python', linewidth=2.5)
        ax3.plot(thread_counts, r_results['time'] * 1000, 
                marker='s', label='R', linewidth=2.5)
        ax3.set_xlabel('Number of Threads', fontweight='bold')
        ax3.set_ylabel('Execution Time (ms)', fontweight='bold')
        ax3.set_title('Execution Time Across Languages', fontweight='bold', fontsize=14)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        ax3.set_xticks(thread_counts)
        
        plt.suptitle('Parallelization Comparison: Python vs R (Heart Rate Data)', 
                    fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        plt.savefig('../visualizations/5_parallel_language_comparison_heart_rate.png', 
                   dpi=300, bbox_inches='tight')
        print("✓ Saved: visualizations/5_parallel_language_comparison_heart_rate.png")
        plt.close()
        
    except FileNotFoundError:
        print("⚠ Results files not found. Run parallel tests first!")


if __name__ == '__main__':
    print("="*70)
    print("Creating Parallelization Visualizations - Heart Rate Data")
    print("="*70)
    print()
    
    create_parallelization_chart()
    create_comparison_all_languages()
    
    print()
    print("="*70)
    print("✓ All visualizations created!")
    print("="*70)
