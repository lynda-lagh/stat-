"""
Comprehensive Visualizations for ACPR Project
Creates all charts for: Language comparison, Method comparison, Parallelization, ACPR analysis
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

def create_output_dir():
    """Create output directory for visualizations"""
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'visualizations')
    os.makedirs(output_dir, exist_ok=True)
    return output_dir

def plot_language_comparison(output_dir):
    """Compare ACPR performance across Python, C++, and R"""
    languages = ['Python', 'C++', 'R']
    r2_scores = [0.4231, 0.4231, 0.4231]
    times = [0.022, 0.081, 0.319]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # R² comparison
    bars1 = ax1.bar(languages, r2_scores, color=['#2ecc71', '#3498db', '#e74c3c'], alpha=0.7)
    ax1.set_ylabel('R² Score', fontsize=12, fontweight='bold')
    ax1.set_title('ACPR Performance: R² Score by Language', fontsize=14, fontweight='bold')
    ax1.set_ylim([0, 0.5])
    ax1.axhline(y=0.4231, color='gray', linestyle='--', alpha=0.5, label='Target R²')
    
    # Add value labels
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom', fontweight='bold')
    
    # Execution time comparison
    bars2 = ax2.bar(languages, times, color=['#2ecc71', '#3498db', '#e74c3c'], alpha=0.7)
    ax2.set_ylabel('Execution Time (seconds)', fontsize=12, fontweight='bold')
    ax2.set_title('ACPR Performance: Speed by Language', fontsize=14, fontweight='bold')
    
    # Add value labels
    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}s',
                ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '1_language_comparison.png'), dpi=300, bbox_inches='tight')
    print("✓ Created: 1_language_comparison.png")
    plt.close()

def plot_method_comparison(output_dir):
    """Compare ACPR vs B-spline vs Fourier (ALL 3 METHODS)"""
    methods = ['ACPR', 'B-spline', 'Fourier']
    r2_scores = [0.9893, 0.9894, 0.9891]  # NEW: Generated heart rate data results!
    rmse = [1.08, 1.07, 1.09]  # RMSE values
    features = [5, 250, 11]  # Features/basis functions
    times = [0.0107, 0.0114, 0.0050]  # Execution times
    colors = ['#3498db', '#e67e22', '#9b59b6']  # Blue, Orange, Purple
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # R² comparison
    bars1 = ax1.bar(methods, r2_scores, color=colors, alpha=0.7)
    ax1.set_ylabel('R² Score', fontsize=12, fontweight='bold')
    ax1.set_title('Method Comparison: R² Score (Higher is Better)', fontsize=14, fontweight='bold')
    ax1.set_ylim([0, 1.0])
    ax1.axhline(y=0.8, color='green', linestyle='--', alpha=0.3, label='80% threshold')
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom', fontweight='bold', fontsize=11)
    ax1.legend()
    
    # RMSE comparison
    bars2 = ax2.bar(methods, rmse, color=colors, alpha=0.7)
    ax2.set_ylabel('RMSE (Risk Score Units)', fontsize=12, fontweight='bold')
    ax2.set_title('Method Comparison: RMSE (Lower is Better)', fontsize=14, fontweight='bold')
    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}',
                ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    # Features comparison
    bars3 = ax3.bar(methods, features, color=colors, alpha=0.7)
    ax3.set_ylabel('Number of Features/Basis', fontsize=12, fontweight='bold')
    ax3.set_title('Method Comparison: Complexity (Lower is Simpler)', fontsize=14, fontweight='bold')
    ax3.set_yscale('log')
    for i, bar in enumerate(bars3):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    # Time comparison
    bars4 = ax4.bar(methods, times, color=colors, alpha=0.7)
    ax4.set_ylabel('Execution Time (seconds)', fontsize=12, fontweight='bold')
    ax4.set_title('Method Comparison: Speed (Lower is Faster)', fontsize=14, fontweight='bold')
    for bar in bars4:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}s',
                ha='center', va='bottom', fontweight='bold', fontsize=11)
    
    plt.suptitle('3-Method Comparison: ACPR vs B-spline vs Fourier', 
                 fontsize=16, fontweight='bold', y=1.00)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '2_method_comparison.png'), dpi=300, bbox_inches='tight')
    print("✓ Created: 2_method_comparison.png (3 METHODS)")
    plt.close()

def plot_pca_analysis(output_dir):
    """Visualize PCA variance explained"""
    components = ['PC1', 'PC2', 'PC3', 'PC4', 'PC5']
    variance = [86.43, 12.41, 0.71, 0.24, 0.20]  # ACTUAL results from comparison
    cumulative = np.cumsum(variance)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Individual variance
    bars = ax1.bar(components, variance, color='#3498db', alpha=0.7)
    ax1.set_ylabel('Variance Explained (%)', fontsize=12, fontweight='bold')
    ax1.set_title('PCA: Variance Explained by Component', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Principal Component', fontsize=12, fontweight='bold')
    
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%',
                ha='center', va='bottom', fontweight='bold')
    
    # Cumulative variance
    ax2.plot(range(1, 6), cumulative, marker='o', linewidth=2, markersize=8, color='#e74c3c')
    ax2.fill_between(range(1, 6), cumulative, alpha=0.3, color='#e74c3c')
    ax2.set_ylabel('Cumulative Variance (%)', fontsize=12, fontweight='bold')
    ax2.set_xlabel('Number of Components', fontsize=12, fontweight='bold')
    ax2.set_title('PCA: Cumulative Variance Explained', fontsize=14, fontweight='bold')
    ax2.set_xticks(range(1, 6))
    ax2.set_ylim([0, 105])
    ax2.axhline(y=100, color='green', linestyle='--', alpha=0.5, label='100% Variance')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # Add value labels
    for i, (x, y) in enumerate(zip(range(1, 6), cumulative)):
        ax2.text(x, y + 2, f'{y:.1f}%', ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '3_pca_analysis.png'), dpi=300, bbox_inches='tight')
    print("✓ Created: 3_pca_analysis.png")
    plt.close()

def plot_parallelization(output_dir):
    """Visualize parallelization results"""
    threads = [1, 2, 4, 8]
    times = [0.0357, 0.0340, 0.0337, 0.0296]
    speedup = [1.00, 1.05, 1.06, 1.20]
    efficiency = [100.0, 52.5, 26.5, 15.1]
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 12))
    
    # Execution time
    ax1.plot(threads, times, marker='o', linewidth=2, markersize=8, color='#3498db')
    ax1.set_xlabel('Number of Threads', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Execution Time (seconds)', fontsize=12, fontweight='bold')
    ax1.set_title('Parallelization: Execution Time', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(threads)
    for x, y in zip(threads, times):
        ax1.text(x, y + 0.001, f'{y:.4f}s', ha='center', va='bottom', fontweight='bold')
    
    # Speedup
    ax2.plot(threads, speedup, marker='o', linewidth=2, markersize=8, color='#2ecc71', label='Actual')
    ax2.plot(threads, threads, linestyle='--', color='gray', alpha=0.5, label='Ideal (Linear)')
    ax2.set_xlabel('Number of Threads', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Speedup', fontsize=12, fontweight='bold')
    ax2.set_title('Parallelization: Speedup', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(threads)
    ax2.legend()
    for x, y in zip(threads, speedup):
        ax2.text(x, y + 0.05, f'{y:.2f}x', ha='center', va='bottom', fontweight='bold')
    
    # Efficiency
    bars = ax3.bar(threads, efficiency, color='#e67e22', alpha=0.7)
    ax3.set_xlabel('Number of Threads', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Efficiency (%)', fontsize=12, fontweight='bold')
    ax3.set_title('Parallelization: Efficiency', fontsize=14, fontweight='bold')
    ax3.set_xticks(threads)
    ax3.set_ylim([0, 110])
    for bar in bars:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%',
                ha='center', va='bottom', fontweight='bold')
    
    # Summary table
    ax4.axis('off')
    table_data = [
        ['Threads', 'Time (s)', 'Speedup', 'Efficiency (%)'],
        ['1', '0.0357', '1.00x', '100.0'],
        ['2', '0.0340', '1.05x', '52.5'],
        ['4', '0.0337', '1.06x', '26.5'],
        ['8', '0.0296', '1.20x', '15.1']
    ]
    table = ax4.table(cellText=table_data, cellLoc='center', loc='center',
                     colWidths=[0.2, 0.2, 0.2, 0.3])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    
    # Style header row
    for i in range(4):
        table[(0, i)].set_facecolor('#3498db')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    ax4.set_title('Parallelization: Summary Table', fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '4_parallelization.png'), dpi=300, bbox_inches='tight')
    print("✓ Created: 4_parallelization.png")
    plt.close()

def plot_project_summary(output_dir):
    """Create comprehensive project summary visualization"""
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.4, wspace=0.3)
    
    # Title
    fig.suptitle('ACPR Project: Complete Summary (3-Method Comparison)', fontsize=18, fontweight='bold', y=0.98)
    
    # 1. Language Comparison (top left)
    ax1 = fig.add_subplot(gs[0, 0])
    languages = ['Python', 'C++', 'R']
    times = [0.022, 0.081, 0.319]
    bars = ax1.barh(languages, times, color=['#2ecc71', '#3498db', '#e74c3c'], alpha=0.7)
    ax1.set_xlabel('Time (s)', fontsize=10, fontweight='bold')
    ax1.set_title('Language Speed', fontsize=12, fontweight='bold')
    for bar in bars:
        width = bar.get_width()
        ax1.text(width, bar.get_y() + bar.get_height()/2.,
                f'{width:.3f}s', ha='left', va='center', fontweight='bold')
    
    # 2. Method Comparison (top middle) - 3 METHODS
    ax2 = fig.add_subplot(gs[0, 1])
    methods = ['ACPR', 'B-spline', 'Fourier']
    r2 = [0.9893, 0.9894, 0.9891]  # NEW: Generated heart rate results!
    bars = ax2.bar(methods, r2, color=['#3498db', '#e67e22', '#9b59b6'], alpha=0.7)
    ax2.set_ylabel('R² Score', fontsize=10, fontweight='bold')
    ax2.set_title('Method Accuracy (3 Methods)', fontsize=12, fontweight='bold')
    ax2.set_ylim([0.95, 1.0])  # Adjusted for high R² values
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=9)
    
    # 3. PCA Variance (top right)
    ax3 = fig.add_subplot(gs[0, 2])
    components = range(1, 6)
    cumulative = [99.09, 99.60, 99.74, 99.87, 99.99]  # NEW: Generated heart rate variance!
    ax3.plot(components, cumulative, marker='o', linewidth=2, color='#e74c3c')
    ax3.fill_between(components, cumulative, alpha=0.3, color='#e74c3c')
    ax3.set_xlabel('Components', fontsize=10, fontweight='bold')
    ax3.set_ylabel('Cumulative %', fontsize=10, fontweight='bold')
    ax3.set_title('PCA Variance (PC1=99%!)', fontsize=12, fontweight='bold')
    ax3.set_ylim([98, 101])  # Zoomed in to show differences
    ax3.grid(True, alpha=0.3)
    
    # 4. Parallelization (middle row)
    ax4 = fig.add_subplot(gs[1, :])
    threads = [1, 2, 4, 8]
    speedup = [1.00, 1.05, 1.06, 1.20]
    ax4.plot(threads, speedup, marker='o', linewidth=3, markersize=10, color='#2ecc71', label='Actual')
    ax4.plot(threads, threads, linestyle='--', linewidth=2, color='gray', alpha=0.5, label='Ideal')
    ax4.set_xlabel('Threads', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Speedup', fontsize=12, fontweight='bold')
    ax4.set_title('Parallelization Performance', fontsize=14, fontweight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)
    ax4.set_xticks(threads)
    
    # 5. Key Metrics Table (bottom)
    ax5 = fig.add_subplot(gs[2, :])
    ax5.axis('off')
    
    table_data = [
        ['Metric', 'ACPR', 'B-spline', 'Fourier', 'Winner'],
        ['Test R²', '0.9893', '0.9894', '0.9891', 'B-spline'],
        ['Test RMSE', '1.08', '1.07', '1.09', 'B-spline'],
        ['Features/Basis', '5', '250', '11', 'ACPR'],
        ['Speed (Python)', '0.011s', '0.011s', '0.005s', 'Fourier'],
        ['Speedup (8 threads)', '1.20x', '-', '-', 'ACPR']
    ]
    
    table = ax5.table(cellText=table_data, cellLoc='center', loc='center',
                     colWidths=[0.22, 0.15, 0.15, 0.15, 0.15])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2.5)
    
    # Style header row
    for i in range(5):
        table[(0, i)].set_facecolor('#34495e')
        table[(0, i)].set_text_props(weight='bold', color='white')
    
    # Highlight winners
    for i in range(1, 6):
        table[(i, 4)].set_facecolor('#d5f4e6')  # Winner column is now index 4
    
    ax5.set_title('Project Results Summary', fontsize=14, fontweight='bold', pad=20)
    
    plt.savefig(os.path.join(output_dir, '5_project_summary.png'), dpi=300, bbox_inches='tight')
    print("✓ Created: 5_project_summary.png")
    plt.close()

def main():
    """Create all visualizations"""
    print("=" * 60)
    print("Creating Comprehensive Visualizations")
    print("=" * 60)
    print()
    
    output_dir = create_output_dir()
    print(f"Output directory: {output_dir}\n")
    
    print("Generating visualizations...")
    plot_language_comparison(output_dir)
    plot_method_comparison(output_dir)
    plot_pca_analysis(output_dir)
    plot_parallelization(output_dir)
    plot_project_summary(output_dir)
    
    print()
    print("=" * 60)
    print("✓ All visualizations created successfully!")
    print(f"✓ Saved to: {output_dir}")
    print("=" * 60)

if __name__ == "__main__":
    main()
