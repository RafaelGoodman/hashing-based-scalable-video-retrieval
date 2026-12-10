import os
import numpy as np
import matplotlib.pyplot as plt
from utils.args import nbits

top_k_list = [5, 10, 20, 40, 60, 80, 100]

# Read *_map.txt file to extract results
def parse_map_file(filepath):
    topk_map = {}
    try:
        with open(filepath, 'r') as f:
            for line in f:
                if line.startswith('topK'):
                    parts = line.strip().split()
                    k = int(parts[1])
                    val = float(parts[3])
                    topk_map[k] = val
    except Exception as e:
        raise RuntimeError(f"Failed to parse {filepath}: {e}")
    return topk_map

# Collect mAP@TopK for each model in the results directory
def collect_all_maps(bits_dir):
    model_maps = {}
    for model in os.listdir(bits_dir):
        model_dir = os.path.join(bits_dir, model)
        if not os.path.isdir(model_dir):
            continue
        for fn in os.listdir(model_dir):
            if fn.endswith('_map.txt'):
                topk_map = parse_map_file(os.path.join(model_dir, fn))
                model_maps[model] = [topk_map.get(k, 0) for k in top_k_list]
    return model_maps

# Plot and save mAP@TopK graph
def plot_map_topk(model_maps, out_dir):
    plt.figure(figsize=(10, 6))
    for model, mvals in model_maps.items():
        plt.plot(top_k_list, mvals, marker='o', label=model.upper())
    plt.title("mAP@TopK Comparison")
    plt.xlabel("TopK")
    plt.ylabel("Mean Average Precison (mAP)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    save_path = os.path.join(out_dir, f"{nbits}_map_topk.png")
    plt.savefig(save_path)
    plt.close()
    print(f"Saved mAP@TopK plot to {save_path}.")

# Plot and save Precision-Recall curves for each model
def plot_precision_recall(bits_dir, out_dir):
    plt.figure(figsize=(10, 6))
    for model in os.listdir(bits_dir):
        model_dir = os.path.join(bits_dir, model)
        if not os.path.isdir(model_dir):
            continue
        for fn in os.listdir(model_dir):
            if fn.endswith('_pr.npz'):
                data = np.load(os.path.join(model_dir, fn))
                plt.plot(data['recall'], data['precision'], label=model.upper())
    plt.title("Precision vs Recall")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    save_path = os.path.join(out_dir, f"{nbits}_precision_recall.png")
    plt.savefig(save_path)
    plt.close()
    print(f"Saved Precision-Recall plot to {save_path}.")

if __name__ == "__main__":
    # Paths setup
    bits_folder = os.path.join("results", f"{nbits}-bit")
    plots_folder = os.path.join(bits_folder, "plots")
    os.makedirs(plots_folder, exist_ok=True)

    # Parse results and generate plots
    maps = collect_all_maps(bits_folder)
    plot_map_topk(maps, plots_folder)
    plot_precision_recall(bits_folder, plots_folder)
