import numpy as np
import matplotlib.pyplot as plt
import os
import matplotlib.colors as mcolors
from matplotlib.patches import PathPatch
from matplotlib.path import Path
import matplotlib.ticker as ticker

# ---------------- para ----------------
num_neurons = 128
time_lenth = 100
width = 0.3
trans = 1
save_dirs = [
    "c:/Users/dwkla/Desktop/MD/With L2/session1",
    "c:/Users/dwkla/Desktop/MD/With L2/session2",
    "c:/Users/dwkla/Desktop/MD/With L2/session3"
]
J_files = [os.path.join(d, f"J_{time_lenth}.npy") for d in save_dirs]
theta = np.linspace(0, 2 * np.pi, num_neurons, endpoint=False)
radius = 1
x = radius * np.cos(theta)
y = radius * np.sin(theta)

def draw_arc(ax, i, j, color, linewidth, alpha):
    """ Bezier """
    xi, yi = x[i], y[i]
    xj, yj = x[j], y[j]
    verts = [(xi, yi), (0, 0), (xj, yj)]
    codes = [Path.MOVETO, Path.CURVE3, Path.CURVE3]
    path = Path(verts, codes)
    patch = PathPatch(path, facecolor='none', edgecolor=color, lw=linewidth, alpha=alpha, zorder=1)
    ax.add_patch(patch)


fig, axs = plt.subplots(2, 3, figsize=(18, 12), subplot_kw={'aspect': 'equal'})
fig.subplots_adjust(bottom=0.2, wspace=-0.3, hspace=0.1)  
ticker_list = [[-50, 0, 50], [-50, 0, 50], [-100, 0, 100]]

for col, J_path in enumerate(J_files):
    J_list = np.load(J_path, allow_pickle=True)

    # [4, 7, 18]
    matrix = np.array(J_list[18], dtype=float)
    min_weight = np.min(np.abs(matrix))
    max_weight = np.max(np.abs(matrix))
    normalized_weights = (np.abs(matrix) - min_weight) / (max_weight - min_weight)

    flattened_weights = np.abs(matrix).flatten()
    threshold_value = np.percentile(flattened_weights, 99)

    cmap = plt.cm.RdBu_r
    norm = mcolors.Normalize(vmin=-np.max(np.abs(matrix)), vmax=np.max(np.abs(matrix)))
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])

    ax_upper = axs[0, col]
    for xi, yi in zip(x, y):
        ax_upper.plot(xi, yi, 'o', markersize=6, color='lightblue', markeredgecolor='black', zorder=2)
    ax_upper.axis('off')

    for i in range(num_neurons):
        for j in range(i + 1, num_neurons):
            weight = matrix[i, j]
            if abs(weight) > threshold_value:
                color = 'red' if weight > 0 else 'blue'
                linewidth = width * abs(weight)
                alpha = trans * normalized_weights[i, j]
                draw_arc(ax_upper, i, j, color, linewidth, alpha)

    ax_upper.set_title(f"Session {col+1}", fontsize=18)

    ax_lower = axs[1, col]
    for xi, yi in zip(x, y):
        ax_lower.plot(xi, yi, 'o', markersize=6, color='lightblue', markeredgecolor='black', zorder=2)
    ax_lower.axis('off')

    for i in range(1, num_neurons):
        for j in range(i):
            weight = matrix[i, j]
            if abs(weight) > threshold_value:
                color = 'red' if weight > 0 else 'blue'
                linewidth = width * abs(weight)
                alpha = trans * normalized_weights[i, j]
                draw_arc(ax_lower, i, j, color, linewidth, alpha)

    #ax_lower.set_title(f"Session {col+1} - Lower", fontsize=16)

    bar_y = 0.15
    bar_width = 0.15
    bar_height = 0.02
    x_starts = [0.21, 0.43, 0.67]
    x_start = x_starts[col]
    cax = fig.add_axes([x_start, bar_y, bar_width, bar_height])  
    cbar = fig.colorbar(sm, cax=cax, orientation='horizontal')
    cbar.set_label(rf' $J_{{ij}}$(threshold={threshold_value:.2f})', fontsize=15)
    cbar.ax.tick_params(labelsize=12)
    
    cbar.set_ticks(ticker_list[col])


    # threshold
    threshold_line = plt.Line2D([threshold_value, threshold_value], [0, 1], color='black', lw=2, linestyle='--')
    cbar.ax.add_artist(threshold_line)
    #cbar.ax.text(threshold_value, 1.2, f'{threshold_value:.1f}', ha='center', va='bottom', color='black', fontsize=15)

    threshold_line2 = plt.Line2D([-threshold_value, -threshold_value], [0, 1], color='black', lw=2, linestyle='--')
    cbar.ax.add_artist(threshold_line2)
    #cbar.ax.text(-threshold_value, 1.2, f'{-threshold_value:.1f}', ha='center', va='bottom', color='black', fontsize=15)

#plt.tight_layout()
save_dir1 = os.path.dirname(os.path.abspath(__file__))
save_path = os.path.join(save_dir1, f'J_all_sessions.pdf')
fig.savefig(save_path, dpi=300)
plt.show()
