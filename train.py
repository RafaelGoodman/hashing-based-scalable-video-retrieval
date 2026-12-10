import os
import torch
import numpy as np
import pickle
from utils.args import *
from utils.args import device
from torch.optim import Adam
from model import BERTLM
from optim_schedule import ScheduledOptim
from data import get_train_loader
from model.blocks import get_block

# Create directory for saving model checkpoints (if doesn't exist already)
os.makedirs(file_path, exist_ok=True)

# Clean CUDA memory before training
torch.cuda.empty_cache()
torch.backends.cudnn.enabled = False

# File paths for saving checkpoints and training info
checkpoint_path = os.path.join(file_path, f"{model_type}_model.pth")
optimizer_path = os.path.join(file_path, f"{model_type}_optimizer.pth")
infos_path = os.path.join(file_path, f"{model_type}_infos.pkl")
histories_path = os.path.join(file_path, f"{model_type}_histories.pkl")

print(f"Model Type: {model_type}")
print(f"Hash Code Bit Length: {nbits}")
print(f"Learning rate: {lr:.6f}")

# Load training info if checkpoint exists
infos = {}
histories = {}
if use_checkpoint and os.path.isfile(infos_path):
    with open(infos_path, 'rb') as f:
        infos = pickle.load(f)
    if os.path.isfile(histories_path):
        with open(histories_path, 'rb') as f:
            histories = pickle.load(f)

# Model setup
block = get_block(model_type)
model = BERTLM(frame_size=feature_size, device=device)

# Load checkpoint if available
if use_checkpoint and os.path.exists(checkpoint_path):
    print("Loading model checkpoint...")
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))

# Set up optimizer and learning rate scheduler
optimizer = Adam(model.parameters(), lr=lr)
optim_schedule = ScheduledOptim(optimizer, hidden_size, n_warmup_steps=10000)

if os.path.exists(optimizer_path) and use_checkpoint:
    print("Loading optimizer checkpoint...")
    optimizer.load_state_dict(torch.load(optimizer_path, map_location=device))

train_loader = get_train_loader(train_feat_path, sim_path, batch_size, shuffle=True)

iteration = infos.get('iter', 0)
epoch = infos.get('epoch', 0)
total_batches = len(train_loader)

def set_lr(optimizer, lr):
    for group in optimizer.param_groups:
        group['lr'] = lr


# Start training loop
while True:
    # Decay learning rate
    decay_factor = 0.9 ** (epoch // lr_decay_rate)
    current_lr = max(lr * decay_factor, 1e-4)
    set_lr(optimizer, current_lr)

    for i, data in enumerate(train_loader, start=1):
        optimizer.zero_grad()

        data = {key: value.to(device) for key, value in data.items()}
        data["mask_input"] = data["mask_input"].to(device)
        batch_size_actual = data["mask_input"].size(0)

        # Forward pass
        bb1, frame1, hid1 = model(data["mask_input"][:, :max_frames, :])
        bb2, frame2, hid2 = model(data["mask_input"][:, max_frames:, :])
        frame1 = frame1.to(device)
        frame2 = frame2.to(device)
        hid1 = hid1.to(device)
        hid2 = hid2.to(device)

        # Compute similarity
        bb1 = torch.mean(bb1, 1)
        bb2 = torch.mean(bb2, 1)
        sim = torch.sum(bb1.mul(bb2), 1) / nbits
        sim = sim.to(device)

        # Calculate individual losses
        visual_word_1 = data["visual_word"][:, :max_frames, :].to(device)
        visual_word_2 = data["visual_word"][:, max_frames:, :].to(device)
        mask_loss = (torch.sum((frame1 - visual_word_1) ** 2) +
                     torch.sum((frame2 - visual_word_2) ** 2)) / (2 * max_frames * feature_size * batch_size_actual)
    
        is_sim = data["is_similar"].float().to(device)
        nei_loss = torch.sum((is_sim - sim) ** 2) / batch_size_actual
        
        n1 = data['n1'].to(device)
        n2 = data['n2'].to(device)
        mu_loss = (torch.sum((torch.mean(hid1, 1) - data['n1']) ** 2) +
                   torch.sum((torch.mean(hid2, 1) - data['n2']) ** 2)) / (hidden_size * batch_size_actual)

        # Weighted total loss
        total_loss = 0.92 * mask_loss + 0.08 * nei_loss + 0.8 * mu_loss
        
        # Backward pass
        total_loss.backward()
        optimizer.step()
        
        # Update iteration count
        iteration += 1
        infos["iter"] = iteration
        infos["epoch"] = epoch

        # Print progress
        if iteration % 10 == 0 or batch_size_actual < batch_size:
            print(f"[Epoch: {epoch}] [Step: {i}/{total_batches}] Mask Loss: {mask_loss.item():.2f} | Neighbour Loss: {nei_loss.item():.4f} | Mu Loss: {mu_loss.item():.4f}")

    # Save model checkpoint
    torch.save(model.state_dict(), checkpoint_path)
    torch.save(optimizer.state_dict(), optimizer_path)

    with open(infos_path, "wb") as f:
        pickle.dump(infos, f)
    with open(histories_path, "wb") as f:
        pickle.dump(histories, f)

    # Increase epoch count
    epoch += 1
    if epoch > num_epochs:
        print("Training complete!")
        print(f"Model saved to {checkpoint_path}")
        break

    model.train()
