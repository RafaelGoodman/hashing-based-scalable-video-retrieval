import os
import time
import h5py
import numpy as np
import scipy.io as sio
from calculate_neighbors import ZZ
from args import data_root, home_root

# Set tag=1 for closest pairs(similar), tag=2 for pairs with middle distances(dissimilar), tag = 0 for other cases (we don't care)  

# Compute adjacency matrix for k nearest neighbours
def compute_similarity(video_feats, anchors, k):
    Z,_,pos1 = ZZ(video_feats, anchors, k, None)
    s = np.asarray(Z.sum(0)).ravel()
    isrl = np.diag(np.power(s, -1))

    print(f"Starting Adj matrix computation for k={k}...")
    start_time=time.time()
    Adj = np.dot(np.dot(Z,isrl),Z.T)
    print(f"Finished Adj matrix computation for k={k}. Time taken: {time.time() - start_time:.2f}s")
    
    return (Adj > 1e-5).astype("float32")

if __name__ == "__main__":
    print("Loading latent features and anchors...")

    # Load feature data
    try:
        with h5py.File(os.path.join(home_root, "data", "latent_feats.h5"),"r") as h5_file:
            video_feats = h5_file["feats"][:]
    except Exception as e:
        raise RuntimeError(f"Error loading latent features: {e}")
    
    try:        
        with h5py.File(os.path.join(home_root, "data", "anchors.h5"), "r") as h5_file:
            anchors = h5_file["feats"][:]
    except Exception as e:
        raise RuntimeError(f"Error loading anchors: {e}")

    # Compute adjacency matrices at different scales
    SS1 = compute_similarity(video_feats, anchors, k=3)
    SS2 = compute_similarity(video_feats, anchors, k=4)
    SS3 = compute_similarity(video_feats, anchors, k=5)
    
    SS4 = SS3 - SS2   
    SS5 = 2 * SS4 + SS1

    # Save result
    output_path = os.path.join(data_root, "sim_matrix.h5")
    with h5py.File(output_path, "w") as hf:
        hf.create_dataset("adj", data = SS5)
    print(f"Similarity matrix saved to {output_path}")
