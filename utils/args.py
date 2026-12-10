import os
import time
import torch

# --- PROJECT CONFIGURATION ---

# Dataset and model settings
dataset = "fcv"
model_type = "transformer"  # Model type: "transformer", "lstm", "rnn", "cnn"

# Hashing configuration
nbits = 64  # Hash code bit length (16, 32, 64)

# Hardware and training settings
workers = 0 # Number of data loading workers
batch_size = 16 # Batch size for training | Default = 16
test_batch_size = 256   # Batch size for evaluation | Default = 256
num_epochs = 50 # Total number of epochs to train for | Default = 50
use_cuda = True
device = torch.device("cuda" if use_cuda and torch.cuda.is_available() else "cpu")  # Use CUDA if available
use_checkpoint = False  # Resume from checkpoint
nnachors = 2000
attn_heads = 8  # Number of attention heads
hidden_size = 256   # Hidden size for model embeddings | Default = 256
feed_forward_hidden = hidden_size * 4
dropout = 0.1   # Dropout rate 

# Optimisation parameters
lr = 0.0001 # Initial learning rate | Default = 0.0001
lr_decay_rate = 30 # Epochs after which learning rate decays | Default = 30
single_lr_decay_rate = 30 # Single variant of decay rate | Default = 30
weight_decay = 1e-4 # Weight decay for regularisation | Default = 1e-4

# Feature processing parameters
feature_size = 4096 # Input feature dimension | Default = 4096
max_frames = 25 # Max frames sampled per video | Default = 25

# --- FILE PATH CONFIGURATION ---

# Root paths
home_root = "" # Project home directory
data_root = os.path.join(home_root, "data/")    # Data files directory

# Data file paths
sim_path = os.path.join(data_root, "sim_matrix.h5")  # Similarity matrix
train_feat_path = os.path.join(data_root, "fcv_train_feats.h5")  # Train features
test_feat_path = os.path.join(data_root, "fcv_test_feats.h5")  # Test features
label_path = os.path.join(data_root, "fcv_test_labels.mat")  # Test labels

# Helper file paths
train_assist_path = os.path.join(data_root, "train_assit.h5")   # Train assist
latent_feat_path = os.path.join(data_root, "latent_feats.h5")  # Latent features
anchor_path = os.path.join(data_root, "anchors.h5")  # Anchor points for similarity

# Save directory paths
save_dir = os.path.join(home_root, "models", dataset)
file_path = os.path.join(save_dir + "_bits_" + str(nbits))  # Model checkpoint save path

# Ensure save directories exist
os.makedirs(save_dir, exist_ok=True)
