import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
import os

# Set up matplotlib to use Times New Roman font
# Ensure TrueType fonts are embedded (fonttype=42) for better Illustrator editability
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['grid.linewidth'] = 0.8
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

def load_data(filepath):
    """Load CSV data and return time, actual velocity, and commanded velocity"""
    df = pd.read_csv(filepath)
    time = df['time(s)'].values
    actual_vel = df['gps_velocities (m/s)'].values
    cmd_vel = df['cmd_velocities (m/s)'].values
    return time, actual_vel, cmd_vel

def remove_isolated_zero_commands(time: np.ndarray, cmd_vel: np.ndarray) -> np.ndarray:
    """Replace isolated single-sample zeros in commanded velocity with a linear interpolation.

    Keeps zeros that are part of runs with length >= 2. If an isolated zero is at an edge,
    replaces it with the nearest non-zero neighbor value.
    """
    if cmd_vel.size == 0:
        return cmd_vel

    filtered = cmd_vel.copy()
    is_zero = np.isclose(cmd_vel, 0.0, atol=1e-12)

    n = len(cmd_vel)
    for i in range(n):
        if not is_zero[i]:
            continue
        left_zero = (i > 0) and is_zero[i - 1]
        right_zero = (i < n - 1) and is_zero[i + 1]
        # Isolated if both neighbors are non-zero (or does not exist)
        if not left_zero and not right_zero:
            # Find previous non-zero index
            j = i - 1
            while j >= 0 and is_zero[j]:
                j -= 1
            # Find next non-zero index
            k = i + 1
            while k < n and is_zero[k]:
                k += 1

            if j >= 0 and k < n:
                # Linear interpolation in time
                t0, t1, t = time[j], time[k], time[i]
                v0, v1 = filtered[j], filtered[k]
                if np.isclose(t1, t0):
                    filtered[i] = v0
                else:
                    alpha = (t - t0) / (t1 - t0)
                    filtered[i] = (1 - alpha) * v0 + alpha * v1
            elif j >= 0:
                filtered[i] = filtered[j]
            elif k < n:
                filtered[i] = filtered[k]
            else:
                # All zeros; leave as is
                filtered[i] = 0.0
    return filtered

def create_velocity_plot(time, actual_vel, cmd_vel, title, filename, x_max=None):
    """Create a velocity comparison plot and save as PDF"""
    
    # Create figure with high DPI for better quality
    fig, ax_left = plt.subplots(figsize=(20, 6), dpi=300)
    ax_right = ax_left.twinx()
    
    # Plot actual velocity on left axis (scatter)
    ax_left.scatter(time, actual_vel, color='tab:blue', s=28, alpha=0.7, edgecolors='black', linewidths=0.4, zorder=3)
    
    # Plot commanded velocity on right axis (line only)
    ax_right.plot(time, cmd_vel, color='tab:red', linestyle='--', linewidth=2.0, alpha=0.9, zorder=2)

    # Rolling mean and ±1σ interval for actual velocity
    # Use a window of ~2 seconds worth of points; estimate by median dt
    if len(time) > 5:
        dt = np.median(np.diff(time)) if len(time) > 1 else 0.1
        approx_window = max(5, int(round(2.0 / dt)))
        try:
            import pandas as _pd
            series = _pd.Series(actual_vel)
            mean_series = series.rolling(window=approx_window, min_periods=max(3, approx_window // 3), center=True).mean()
            std_series = series.rolling(window=approx_window, min_periods=max(3, approx_window // 3), center=True).std()
            mean_vals = mean_series.to_numpy()
            std_vals = std_series.to_numpy()
            ax_left.plot(time, mean_vals, color='tab:blue', linewidth=2.0, alpha=0.9)
            ax_left.fill_between(time, mean_vals - std_vals, mean_vals + std_vals, color='tab:blue', alpha=0.15, linewidth=0)
        except Exception:
            pass
    
    # Customize the plot
    ax_left.set_xlabel('Time (s)', fontsize=14, fontweight='bold')
    ax_left.set_ylabel('Actual Velocity (m/s)', color='tab:blue', fontsize=14, fontweight='bold')
    ax_right.set_ylabel('Commanded Velocity (m/s)', color='tab:red', fontsize=14, fontweight='bold')
    ax_left.set_title(title, fontsize=16, fontweight='bold', pad=20)
    
    # Add grid
    ax_left.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    
    # Build legend from manual handles to ensure it appears even if lines are commented
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker='o', color='w', label='Actual Velocity', markerfacecolor='tab:blue', markersize=6),
        Line2D([0], [0], color='tab:red', linestyle='--', linewidth=2.0, label='Commanded Velocity')
    ]
    ax_left.legend(handles=handles, loc='upper right', fontsize=12, frameon=True, fancybox=True, shadow=True)
    
    # Set axis limits and ticks
    ax_left.set_xlim(left=0)
    if x_max is not None:
        ax_left.set_xlim(0, x_max)
    ax_left.set_ylim(bottom=0)
    ax_right.set_ylim(bottom=0)
    
    # Customize tick parameters
    ax_left.tick_params(axis='both', which='major', labelsize=11, width=1.2, length=6, colors='black')
    ax_left.tick_params(axis='both', which='minor', width=0.8, length=3, colors='black')
    ax_right.tick_params(axis='y', which='major', labelsize=11, width=1.2, length=6, colors='tab:red')
    ax_right.tick_params(axis='y', which='minor', width=0.8, length=3, colors='tab:red')
    
    # Add minor ticks
    ax_left.minorticks_on()
    
    # Tight layout
    plt.tight_layout()
    
    # Save as PDF with high quality settings for Illustrator compatibility
    with PdfPages(filename) as pdf:
        pdf.savefig(fig, dpi=300, bbox_inches='tight', 
                   metadata={'Title': title, 'Creator': 'Python matplotlib'})
    
    plt.close(fig)
    print(f"Saved plot: {filename}")

def main():
    """Main function to generate both velocity plots"""
    
    # Define file paths
    data_dir = "data/rover"
    naive_file = os.path.join(data_dir, "naive_path_actual_vs_cmd_vel.csv")
    safe_file = os.path.join(data_dir, "safe_path_actual_vs_cmd_vel.csv")
    
    # Check if files exist
    if not os.path.exists(naive_file):
        print(f"Error: {naive_file} not found!")
        return
    
    if not os.path.exists(safe_file):
        print(f"Error: {safe_file} not found!")
        return
    
    # Load data
    print("Loading naive path data...")
    time_naive, actual_naive, cmd_naive = load_data(naive_file)
    # Normalize time from 150s
    mask_naive = time_naive >= 150.0
    time_naive = time_naive[mask_naive] - 150.0
    actual_naive = actual_naive[mask_naive]
    cmd_naive = cmd_naive[mask_naive]
    # Filter: remove isolated zero commands for naive path as well (after slicing)
    cmd_naive_filtered = remove_isolated_zero_commands(time_naive, cmd_naive)
    
    print("Loading safe path data...")
    time_safe, actual_safe, cmd_safe = load_data(safe_file)
    # Normalize time from 25s
    mask_safe = time_safe >= 35.0
    time_safe = time_safe[mask_safe] - 35.0
    actual_safe = actual_safe[mask_safe]
    cmd_safe = cmd_safe[mask_safe]
    # Filter: remove isolated zero commands for safe path (after slicing)
    cmd_safe_filtered = remove_isolated_zero_commands(time_safe, cmd_safe)
    
    # Create output directory if it doesn't exist
    output_dir = "velocity_plots"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Generate naive path plot
    print("Generating naive path velocity plot...")
    create_velocity_plot(time_naive, actual_naive, cmd_naive_filtered, 
                        "Naive Path: Actual vs Commanded Velocity",
                        os.path.join(output_dir, "naive_path_velocity_comparison.pdf"),
                        x_max=None)
    
    # Generate safe path plot
    print("Generating safe path velocity plot...")
    create_velocity_plot(time_safe, actual_safe, cmd_safe_filtered,
                        "Safe Path: Actual vs Commanded Velocity", 
                        os.path.join(output_dir, "safe_path_velocity_comparison.pdf"),
                        x_max=95.0)
    
    print("\nAll plots generated successfully!")
    print(f"Plots saved in: {output_dir}/")
    print("Files are saved as PDF format with Times New Roman font and are compatible with Adobe Illustrator.")

if __name__ == "__main__":
    main()
