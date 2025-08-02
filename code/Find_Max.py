import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import savemat

SAVE_DIR = "/Max/"
os.makedirs(SAVE_DIR, exist_ok=True)

def get_top20_values_coords(file_path):
    data = np.load(file_path)
    flat_indices = np.argpartition(data.flatten(), -20)[-20:]
    top20_values = data.flatten()[flat_indices]
    sorted_idx = np.argsort(-top20_values)
    top20_values = top20_values[sorted_idx]
    flat_indices = flat_indices[sorted_idx]
    coords = np.array(np.unravel_index(flat_indices, data.shape)).T + 1  # (20,3)
    return top20_values, coords

def prepare_mat_struct(values, coords):
    return {
        'values': values.reshape(-1, 1),
        'coords': coords
    }

def plot_two_histograms_vertical(coords1, prefix1, coords2, prefix2, save_path):
    coords1_1d = coords1.flatten()
    coords2_1d = coords2.flatten()

    
    min_val = 1
    max_val = 68
    bins = range(min_val, max_val + 2)  

    fig, axs = plt.subplots(2, 1, figsize=(10, 10))  # 2 rows, 1 col

    axs[0].hist(coords1_1d, bins=bins, color='tab:blue', edgecolor='black', align='left')
    axs[0].set_xticks(range(min_val, max_val + 1,2))
    axs[0].set_title(f"{prefix1} Top 20 Coordinates Distribution")
    axs[0].set_xlabel("Coordinate Value")
    axs[0].set_ylabel("Frequency")
    axs[0].grid(False)

    axs[1].hist(coords2_1d, bins=bins, color='tab:orange', edgecolor='black', align='left')
    axs[1].set_xticks(range(min_val, max_val + 1,2))
    axs[1].set_title(f"{prefix2} Top 20 Coordinates Distribution")
    axs[1].set_xlabel("Coordinate Value")
    axs[1].set_ylabel("Frequency")
    axs[1].grid(False)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Saved combined vertical histogram figure to {save_path}")
    plt.close(fig)

def main():
    fmri_path = "average_fmri_grad.npy"
    msn_path = "average_msn_grad.npy"

    fmri_vals, fmri_coords = get_top20_values_coords(fmri_path)
    msn_vals, msn_coords = get_top20_values_coords(msn_path)

    print("FMRI top 20 values and coords:")
    for v, c in zip(fmri_vals, fmri_coords):
        print(f"Value: {v:.6f} at pos {tuple(c)}")

    print("\nMSN top 20 values and coords:")
    for v, c in zip(msn_vals, msn_coords):
        print(f"Value: {v:.6f} at pos {tuple(c)}")

    mat_dict = {
        'fmri': prepare_mat_struct(fmri_vals, fmri_coords),
        'msn': prepare_mat_struct(msn_vals, msn_coords)
    }
    mat_path = os.path.join(SAVE_DIR, "top20.mat")
    savemat(mat_path, mat_dict)
    print(f"Saved top20 values and coordinates to {mat_path}")

    png_path = os.path.join(SAVE_DIR, "top20_coords_distribution_vertical.png")
    plot_two_histograms_vertical(fmri_coords, "average_fmri_grad", msn_coords, "average_msn_grad", png_path)

if __name__ == "__main__":
    main()