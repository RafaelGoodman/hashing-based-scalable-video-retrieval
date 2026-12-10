import os
import time
import numpy as np
import torch
import scipy.io as sio
import h5py
import tools
from data import get_eval_loader
from utils.args import *
from model import BERTLM

# Container class to hold matrices
class Array:
    def __init__(self):
        self.matrics = None

    def setmatrcs(self, matrics):
        self.matrics = matrics

    def concate_v(self, matrics):
        self.matrics = np.vstack((self.matrics, matrics))

    def getmatrics(self):
        return self.matrics

def evaluate(model, feature_path, labels_path, num_samples):
    print("Loading test data...")
    hash_codes = np.zeros((num_samples, nbits), dtype = np.float32)
    labels_array = Array()
    hashcode_array = Array()

    rem = num_samples % test_batch_size
    try:
        labels = sio.loadmat(labels_path)['labels']
    except Exception as e:
        raise RuntimeError(f"Failed to load labels from {labels_path}: {e}")

    eval_loader = get_eval_loader(feature_path, batch_size=test_batch_size)
    labels_array.setmatrcs(labels)

    model.eval()
    batch_num = len(eval_loader)

    with torch.no_grad():
        time0 = time.time()
        for i, data in enumerate(eval_loader):
            data = {key: value.to(device) for key, value in data.items()}
            
            # Aggregaate into single vector
            hash_pred, _, _ = model(data["visual_word"])
            hash_pred = torch.mean(hash_pred, 1)
            binary_code = torch.sign(hash_pred)

            if i == batch_num - 1:
                hash_codes[i * test_batch_size:, :] = binary_code[:rem, :].cpu().numpy()
            else:
                hash_codes[i * test_batch_size:(i + 1) * test_batch_size, :] = binary_code.cpu().numpy()
        
        time1 = time.time()
        print("Retrieval time:", time1 - time0)
    
    # Compute retrieval metrics
    print("Computing Hamming distances...")
    test_hashcode = np.matrix(hash_codes)
    
    hamming_distance = 0.5 * (-np.dot(test_hashcode, test_hashcode.T) + nbits)
    time2 = time.time()
    print(f"Hamming distance computation time: {time2 - time1}s")

    hamming_rank = np.argsort(hamming_distance, axis=0)
    time3 = time.time()
    print(f"Hamming ranking time: {time3 - time2}s")

    labels = labels_array.getmatrics()
    print("Labels shape:", labels.shape)
    sim_labels = np.dot(labels, labels.T)
    time6 = time.time()
    print(f"Similarity labels generation time: {time6 - time3}s")

    # Save evaluation results
    bits_folder = f"{nbits}-bit"
    model_folder  = model_type
    results_dir = os.path.join("results", bits_folder, model_folder)
    os.makedirs(results_dir, exist_ok=True)
    result_file = os.path.join(results_dir, f"{nbits}_{model_type}_map.txt")

    maps = []
    topKs = [5, 10, 20, 40, 60, 80, 100]

    with open(result_file, 'w') as f:
        for k in topKs:
            map_val, _, _ = tools.mAP(sim_labels, hamming_rank, k)
            maps.append(map_val)
            f.write(f"topK: {k}\tmap: {map_val:.4f}\n")
            print(f"topK: {k}, mAP: {map_val:.4f}")

    print(f"Saved mAP@K results to {result_file}.")

    # Precision vs recall
    def compute_precision_recall(sim_labels, hamming_rank, topKs):
        num_queries = sim_labels.shape[0]
        max_k = sim_labels.shape[1]

        precision_curve = []
        recall_curve = []

        for i in range(num_queries):
            relevant_total = np.sum(sim_labels[i])
            if relevant_total == 0:
                continue

            retrieved_idx = hamming_rank[:, i]
            relevant_flags = sim_labels[i][retrieved_idx]  # binary array of relevance

            tp_cumsum = np.cumsum(relevant_flags)
            precision = tp_cumsum / np.arange(1, max_k + 1)
            recall = tp_cumsum / relevant_total

            precision_curve.append(precision)
            recall_curve.append(recall)

        # Interpolate to a common recall axis (e.g., 0.0 to 1.0 in 100 steps)
        recall_points = np.linspace(0, 1, 100)
        interpolated_precisions = []

        for prec, rec in zip(precision_curve, recall_curve):
            interp_prec = np.interp(recall_points, rec, prec, left=prec[0], right=0)
            interpolated_precisions.append(interp_prec)

        mean_precision = np.mean(interpolated_precisions, axis=0)
        return mean_precision, recall_points

    topKs = [5, 10, 20, 40, 60, 80, 100]
    precisions, recalls = compute_precision_recall(sim_labels, HammingRank, topKs)

    pr_path = os.path.join(results_dir, f"{nbits}_{model_type}_pr.npz")
    np.savez(pr_path, precision=precisions, recall=recalls)
    print(f"Saved precision-recall results to {pr_path}.")

def save_nf(model):
    num_sample = 45585
    new_feats = np.zeros((num_sample, hidden_size), dtype=np.float32)
    rem = num_sample % test_batch_size
    eval_loader = get_eval_loader(train_feat_path, batch_size=test_batch_size)
    batch_num = len(eval_loader)

    model.eval()
    with torch.no_grad():
        for i, data in enumerate(eval_loader):
            data = {key: value.to('cuda') for key, value in data.items()}
            _, _, x = model(data["visual_word"])
            feat = torch.mean(x, 1)
            if i == batch_num - 1:
                new_feats[i * test_batch_size:, :] = feat[:rem, :].cpu().numpy()
            else:
                new_feats[i * test_batch_size:(i + 1) * test_batch_size, :] = feat.cpu().numpy()

    h5 = h5py.File(latent_feat_path, 'w')
    h5.create_dataset('feats', data=new_feats)
    print(f"Latent features saved to {latent_feat_path}.")
    h5.close()

if __name__ == '__main__':
    print(f"Evaluating model: {model_type}")

    model = BERTLM(frame_size=feature_size, device=device)
    checkpoint_path = os.path.join(file_path, f"{model_type}_model.pth")

    try:
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    except Exception as e:
        raise RuntimeError(f"Failed to load model checkpoint {checkpoint_path}: {e}")

    h5_file = h5py.File(test_feat_path, 'r')
    video_feats = h5_file['feats']
    num_samples = len(video_feats)
    print(f"Number of test samples: {num_samples}")

    model.to(device)
    model.eval()
    evaluate(model, test_feat_path, label_path, num_samples)

    # save_nf(model)
