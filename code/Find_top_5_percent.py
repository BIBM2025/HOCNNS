import os
import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio

SAVE_DIR = "/Max/"
os.makedirs(SAVE_DIR, exist_ok=True)

def get_top_percent_coords(file_path, percent=0.01):
    data = np.load(file_path)
    total = data.size
    top_n = max(int(total * percent), 1)  
    flat_indices = np.argpartition(data.flatten(), -top_n)[-top_n:]
    coords = np.array(np.unravel_index(flat_indices, data.shape)).T + 1  
    return coords

def plot_two_histograms_vertical(coords1, prefix1, coords2, prefix2, save_path):
    coords1_1d = coords1.flatten()
    coords2_1d = coords2.flatten()

    min_val = min(coords1_1d.min(), coords2_1d.min())
    max_val = max(coords1_1d.max(), coords2_1d.max())
    bins = range(min_val, max_val + 2)

    fig, axs = plt.subplots(2, 1, figsize=(10, 10))

    axs[0].hist(coords1_1d, bins=bins, color='tab:blue', edgecolor='black', align='left')
    axs[0].set_xticks(range(min_val, max_val + 1, 2))
    axs[0].set_title(f"{prefix1} Top 5% Coordinates Distribution")
    axs[0].set_xlabel("Coordinate Value")
    axs[0].set_ylabel("Frequency")
    axs[0].grid(False)
    for label in axs[0].get_xticklabels():
        label.set_rotation(45)
        label.set_horizontalalignment('right')

    axs[1].hist(coords2_1d, bins=bins, color='tab:orange', edgecolor='black', align='left')
    axs[1].set_xticks(range(min_val, max_val + 1, 2))
    axs[1].set_title(f"{prefix2} Top 5% Coordinates Distribution")
    axs[1].set_xlabel("Coordinate Value")
    axs[1].set_ylabel("Frequency")
    axs[1].grid(False)
    for label in axs[1].get_xticklabels():
        label.set_rotation(45)
        label.set_horizontalalignment('right')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Saved combined vertical histogram figure to {save_path}")
    plt.close(fig)

def coords_to_counts_combined(coords, dim=68):
    combined = coords.flatten()  
    counts = np.zeros(dim, dtype=int)
    vals, counts_vals = np.unique(combined, return_counts=True)
    counts[vals - 1] = counts_vals  
    return counts.reshape(-1, 1)

def save_counts_to_mat(fmri_counts, msn_counts, save_path):
    
    fmri_mat = fmri_counts.astype(np.float64)
    msn_mat = msn_counts.astype(np.float64)
    sio.savemat(save_path, {'fmri': fmri_mat, 'msn': msn_mat})
    print(f"Saved combined counts to {save_path}")

def main():
    fmri_path = "average_fmri_grad.npy"
    msn_path = "average_msn_grad.npy"

    
    fmri_coords = get_top_percent_coords(fmri_path, percent=0.05)
    msn_coords = get_top_percent_coords(msn_path, percent=0.05)

    
    png_path = os.path.join(SAVE_DIR, "top5_percent_coords_distribution_vertical.png")
    plot_two_histograms_vertical(fmri_coords, "average_fmri_grad", msn_coords, "average_msn_grad", png_path)

    
    fmri_counts = coords_to_counts_combined(fmri_coords, dim=68)
    msn_counts = coords_to_counts_combined(msn_coords, dim=68)
    mat_path = os.path.join(SAVE_DIR, "Top5_percent.mat")
    save_counts_to_mat(fmri_counts, msn_counts, mat_path)

if __name__ == "__main__":
    main()