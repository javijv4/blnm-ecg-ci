#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
Test a trained Branched Latent Neural Map on HLHS ECG data.
"""

# External packages
import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt

# Import custom modules
from src.InOut import read_pkl
from src.BLNM import build_BLNM, dimensionalize, loss_MSE_BLNM
from src.Utils import adimensionalize_dataset, read_training_loss

# Check for GPU availability
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

### User-defined parameters ###
# Path to dataset with the ECGs from electrophysiology simulations.
prefix = "only_conductivities_"
dataset_file = f"data/{prefix}dataset_12lead.pkl"
output_folder = f"NNs/{prefix}"

dataset_file = f"data/{prefix}dataset_12lead.pkl"
BLNM_file_pth = f"{output_folder}BLNM_19-19-19-19-19-19-19_states10_disentanglement2_train-indices0:41_12lead.pth"
AT_results_file = f"../AT_predictions/AT_results.txt"

# Path to the figures folder.
figs_folder = f"{output_folder}figs_12lead/"
# Dataset settings
resample_dt = 1.0

# Read dataset.
dataset = read_pkl(dataset_file)
num_simulations = dataset["parameters"].shape[2]
num_training = num_simulations // 4 * 3  # 75% for training
num_testing = num_simulations - num_training
indices = range(num_training, num_simulations)  # Testing set indices


# Load trained Branched Latent Neural Map
print(f"Loading model from: {BLNM_file_pth}")
# Temporary fix for PyTorch 2.6: weights_only=False to allow loading range objects
# This will be fixed permanently in the training script
checkpoint = torch.load(BLNM_file_pth, map_location=device, weights_only=False)

# Extract architecture information from checkpoint
neurons_per_layer = checkpoint['neurons_per_layer']
num_states = checkpoint['num_states']
num_params = checkpoint['num_params']
num_outs = checkpoint.get('num_outs', num_params)  # Fallback for old checkpoints
disentanglement_level = checkpoint['disentanglement_level']

# Build model
NN = build_BLNM(neurons_per_layer, 1, num_params, num_outs, disentanglement_level)
NN.load_state_dict(checkpoint['model_state_dict'])
NN = NN.to(device)
NN.eval()
print("Model loaded successfully from .pth file")

# Extract normalization parameters from checkpoint if available
params_min = checkpoint.get('params_min', None)
params_max = checkpoint.get('params_max', None)
out_min = checkpoint.get('out_min', None)
out_max = checkpoint.get('out_max', None)
    
# Number of testing samples.
num_samples = len(indices)

# Import times in the original range [0, 600] milliseconds.
times = np.arange(dataset["times"][0], dataset["times"][-1] + resample_dt, resample_dt)
tspan = (dataset["times"][0], dataset["times"][-1])
num_times = len(times)
times_adim = np.zeros((1, num_times, num_simulations))
for idx in range(num_simulations):
    times_adim[0, :, idx] = times / tspan[1]

# Adimensionalize dataset
times_adim, params_adim, outputs_adim = adimensionalize_dataset(dataset, resample_dt)
num_params = params_adim.shape[0]
num_outs = outputs_adim.shape[0]

# Calculate maximum and minimum of parameters and outputs from the dataset
params_min = np.min(params_adim, axis=(1, 2), keepdims=True)
params_max = np.max(params_adim, axis=(1, 2), keepdims=True)

out_min = np.min(outputs_adim, axis=(1, 2), keepdims=True)
out_max = np.max(outputs_adim, axis=(1, 2), keepdims=True)

# Splitting between training and testing set.
# Convert Python range to list for indexing
indices_list = list(indices)
times_test = times_adim[:, :, indices_list]
params_test = params_adim[:, :, indices_list]
outputs_test = dimensionalize(outputs_adim[:, :, indices_list], out_min, out_max)

# Convert to torch tensors and move to device
times_test_t = torch.from_numpy(times_test).double().to(device)
params_test_t = torch.from_numpy(params_test).double().to(device)
outputs_test_adim_t = torch.from_numpy(outputs_adim[:, :, indices_list]).double().to(device)

# Generate all predictions.
with torch.no_grad():
    history_adim = NN((times_test_t, params_test_t))
    
# Move back to CPU and convert to numpy
history_adim = history_adim.cpu().numpy()
num_states = history_adim.shape[0]
outputs_BLNM = dimensionalize(history_adim[:num_outs, :, :], out_min, out_max)

# Compute testing loss function (MSE).
test_loss = loss_MSE_BLNM(NN, times_test_t, params_test_t, outputs_test_adim_t)
print(f"Testing MSE loss: {test_loss.item():.6e}")

# Create figures directory if it doesn't exist
os.makedirs(figs_folder, exist_ok=True)

# Plot all physical variables over time for the testing set.
for idx_out in range(num_outs):
    n_cols = int(np.ceil(np.sqrt(num_samples)))
    n_rows = int(np.ceil(num_samples / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 18))
    
    # Handle single subplot case
    if num_samples == 1:
        axes = [axes]
    elif n_rows == 1 or n_cols == 1:
        axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]
    else:
        axes = axes.flatten()
    
    for idx, sample_idx in enumerate(indices_list):
        ax = axes[idx]
        ax.plot(times, outputs_BLNM[idx_out, :, idx], label="Predicted", linewidth=2)
        ax.plot(times, outputs_test[idx_out, :, idx], label="True", linewidth=2, linestyle='--')
        ax.set_xlabel("Time (ms)", fontsize=10)
        ax.set_ylabel(f"Output {idx_out+1}", fontsize=10)
        ax.set_title(f"Sample {sample_idx+1}", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    # Hide extra subplots
    for idx in range(num_samples, len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    fig_file = os.path.join(figs_folder, 
                           f"test_physical{idx_out+1}_indices{indices_list[0]}:{indices_list[-1]}_12lead.pdf")
    plt.savefig(fig_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved figure: {fig_file}")

# Plot all latent variables over time for the testing set.
for idx_state in range(num_outs, num_states):
    n_cols = int(np.ceil(np.sqrt(num_samples)))
    n_rows = int(np.ceil(num_samples / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(18, 18))
    
    # Handle single subplot case
    if num_samples == 1:
        axes = [axes]
    elif n_rows == 1 or n_cols == 1:
        axes = axes.flatten() if hasattr(axes, 'flatten') else [axes]
    else:
        axes = axes.flatten()
    
    for idx, sample_idx in enumerate(indices_list):
        ax = axes[idx]
        ax.plot(times, history_adim[idx_state, :, idx], label="Predicted", linewidth=2)
        ax.set_xlabel("Time (ms)", fontsize=10)
        ax.set_ylabel(f"Latent State {idx_state+1}", fontsize=10)
        ax.set_title(f"Sample {sample_idx+1}", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    
    # Hide extra subplots
    for idx in range(num_samples, len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    fig_file = os.path.join(figs_folder, 
                           f"test_latent{idx_state+1}_indices{indices_list[0]}:{indices_list[-1]}_12lead.pdf")
    plt.savefig(fig_file, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved figure: {fig_file}")

print("\nTesting completed successfully!")

# Plot training loss from AT_results.txt file
print(f"\nPlotting training loss from: {AT_results_file}")
try:
    if os.path.exists(AT_results_file):
        epochs = []
        train_losses = []
        test_losses = []
        
        with open(AT_results_file, 'r') as f:
            lines = f.readlines()
            # Skip header lines and read data
            data_started = False
            for line in lines:
                if line.startswith('epoch'):
                    data_started = True
                    continue
                if data_started and line.strip():
                    parts = line.strip().split('\t')
                    if len(parts) == 3:
                        epochs.append(int(parts[0]))
                        train_losses.append(float(parts[1]))
                        test_losses.append(float(parts[2]))
        
        if len(epochs) > 0:
            plt.figure(figsize=(10, 6))
            plt.plot(epochs, train_losses, 'b-', linewidth=2, label='Training Loss')
            plt.plot(epochs, test_losses, 'r-', linewidth=2, label='Testing Loss')
            plt.xlabel('Epoch', fontsize=12)
            plt.ylabel('Loss', fontsize=12)
            plt.title('Training and Testing Loss Over Time', fontsize=14)
            plt.grid(True, alpha=0.3)
            plt.legend(fontsize=10)
            plt.yscale('log')
            plt.tight_layout()
            
            fig_file = os.path.join(figs_folder, "training_loss_12lead.png")
            plt.savefig(fig_file, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"Saved training loss plot: {fig_file}")
        else:
            print(f"Warning: No training data found in {AT_results_file}")
    else:
        print(f"Warning: Training results file not found: {AT_results_file}")
except Exception as e:
    print(f"Warning: Could not plot training loss: {e}")
