#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
Train a Branched Latent Neural Map on 12-lead ECG data.
"""

# External packages
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize
import time
import pickle
import os
import sys

# Import custom modules
from src.InOut import read_pkl
from src.BLNM import build_BLNM, loss_MSE_BLNM, loss_grad_initparams_BLNM
from src.Utils import interpolate_linear, resample_dataset

# Set random seed for reproducibility
seed = 1
np.random.seed(seed)
torch.manual_seed(seed)

# Check for GPU availability
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    
    print(f"  CUDA version: {torch.version.cuda}")
else:
    print("  No GPU available, using CPU")

### User-defined parameters ###
# Path to dataset with the ECGs from electrophysiology simulations.
prefix = "only_conductivities_"
dataset_file = f"data/{prefix}dataset_cilead.pkl"
output_folder = f"NNs/{prefix}"

# BLNM settings
neurons_per_layer = [19, 19, 19, 19, 19, 19, 19]
num_states = 220
disentanglement_level = 2

# Optimizer/training settings
num_epochs = 1000
out_freq = 10
learning_rate = 1e-3
num_points_train = 200
num_points_test = 200

# Dataset settings
resample_dt = 1.0

# Read dataset.
dataset = read_pkl(dataset_file)
num_simulations = dataset["parameters"].shape[2]
num_training = num_simulations // 4 * 3  # 75% for training
num_testing = num_simulations - num_training

# Training/Testing samples.
train_indices = range(0, num_training)  
test_indices = range(num_training, num_simulations)  
num_train = len(train_indices)
num_test = len(test_indices)
num_samples = num_train + num_test

# Adimensionalize dataset
times_adim, params_adim, outputs_adim = resample_dataset(dataset, resample_dt)
num_params = params_adim.shape[0]
num_outs = outputs_adim.shape[0]

# Get the ranges from the dataset (these are the original min/max before normalization)
param_ranges = dataset['param_ranges']  # Shape: (num_params, 2)
output_ranges = dataset['output_ranges']  # Shape: (num_outs, 2)

# Reshape ranges for use with dimensionalize/adimensionalize functions
params_min = param_ranges[:, 0].reshape(-1, 1, 1)
params_max = param_ranges[:, 1].reshape(-1, 1, 1)

out_min = output_ranges[:, 0].reshape(-1, 1, 1)
out_max = output_ranges[:, 1].reshape(-1, 1, 1)

# Get time span from dataset
tspan = times_adim[0, :, 0]

# Splitting between training and testing set.
params_train = params_adim[:, :, train_indices]
times_train = times_adim[:, :, train_indices]
outputs_train = outputs_adim[:, :, train_indices]
params_test = params_adim[:, :, test_indices]
times_test = times_adim[:, :, test_indices]
outputs_test = outputs_adim[:, :, test_indices]

def save_txt(epochs_list, train_loss_list, test_loss_list, best_train_loss, best_test_loss, config, output_path):
    """Save training history to a text file."""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# Training history\n")
        f.write(f"best_train_loss\t{best_train_loss:.6e}\n")
        f.write(f"best_test_loss\t{best_test_loss:.6e}\n")
        f.write(f"config\t{config}\n")
        f.write("epoch\ttrain_loss\ttest_loss\n")
        for ep, tr, te in zip(epochs_list, train_loss_list, test_loss_list):
            f.write(f"{ep}\t{tr:.6e}\t{te:.6e}\n")


def train(config):
    start_time = time.time()
    train_loss_list = []
    test_loss_list = []
    epochs_list = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    criterion = torch.nn.MSELoss()

    if "neurons_per_layer" in config:
        neurons_per_layer_local = config["neurons_per_layer"]
    else:
        neurons_per_layer_local = [config["neurons"]] * config["layers"]

    model = build_BLNM(
        neurons_per_layer_local,
        1,
        num_params,
        num_outs,
        config["disentanglement_level"],
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

    # Convert data to torch tensors and move to device
    times_train_t = torch.from_numpy(times_train).double().to(device)
    params_train_t = torch.from_numpy(params_train).double().to(device)
    outputs_train_t = torch.from_numpy(outputs_train).double().to(device)
    times_test_t = torch.from_numpy(times_test).double().to(device)
    params_test_t = torch.from_numpy(params_test).double().to(device)
    outputs_test_t = torch.from_numpy(outputs_test).double().to(device)

    num_times = times_train_t.shape[1]
    num_points_train_local = min(config["num_points_train"], num_times)
    num_points_test_local = min(config["num_points_test"], num_times)

    best_test_loss = float("inf")
    best_train_loss = float("inf")

    for epoch in range(config["num_epochs"]):
        model.train()
        train_loss = 0.0
        shuffled_indices = list(train_indices)
        np.random.shuffle(shuffled_indices)

        for ind in shuffled_indices:
            dofs_train = np.random.choice(num_times, num_points_train_local, replace=False)
            times_train_batch = times_train_t[:, dofs_train, ind]
            params_train_batch = params_train_t[:, dofs_train, ind]
            outputs_train_batch = outputs_train_t[:, dofs_train, ind]

            optimizer.zero_grad()
            predictions = model((times_train_batch, params_train_batch))
            loss = criterion(predictions, outputs_train_batch)

            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_indices)

        if avg_train_loss < best_train_loss:
            best_train_loss = avg_train_loss

        if (epoch + 1) % config["out_freq"] == 0:
            epochs_list.append(epoch)
            train_loss_list.append(avg_train_loss)

            test_loss = 0.0
            model.eval()
            with torch.no_grad():
                for ind in test_indices:
                    ind = ind - num_train  # Adjust index for test set
                    dofs_test = np.random.choice(num_times, num_points_test_local, replace=False)
                    times_test_batch = times_test_t[:, dofs_test, ind]
                    params_test_batch = params_test_t[:, dofs_test, ind]
                    outputs_test_batch = outputs_test_t[:, dofs_test, ind]

                    predictions = model((times_test_batch, params_test_batch))
                    loss = criterion(predictions, outputs_test_batch)
                    test_loss += loss.item()

            avg_test_loss = test_loss / len(test_indices)
            if avg_test_loss < best_test_loss:
                best_test_loss = avg_test_loss
                torch.save(model.state_dict(), "best_model_overall.pth")

            test_loss_list.append(avg_test_loss)

            print(
                f"Epoch {epoch}/{config['num_epochs']}, "
                f"Training Loss: {avg_train_loss:.4f}, "
                f"Testing Loss: {avg_test_loss:.4f}"
            )

    print(f"Training completed in {time.time() - start_time:.2f} seconds")
    print(
        f"Best Training Loss: {best_train_loss:.4f}, "
        f"Best Testing Loss: {best_test_loss:.4f}"
    )


    loss_results = f"{output_folder}/loss_{num_states}_disentanglement{disentanglement_level}_train-indices{train_indices.start}:{train_indices.stop-1}_cilead.txt"

    save_txt(
        epochs_list,
        train_loss_list,
        test_loss_list,
        best_train_loss,
        best_test_loss,
        config,
        loss_results,
    )

    return model, best_train_loss, best_test_loss


config = {
    "layers": len(neurons_per_layer),
    "neurons": neurons_per_layer[0],
    "neurons_per_layer": neurons_per_layer,
    "num_states": num_states,
    "disentanglement_level": disentanglement_level,
    "lr": learning_rate,
    "num_epochs": num_epochs,
    "num_points_train": num_points_train,
    "num_points_test": num_points_test,
    "out_freq": out_freq,
}

NN, final_train_loss, final_test_loss = train(config)

# Save neural network.
os.makedirs(output_folder, exist_ok=True)
output_file = output_folder + "BLNM_"
for neurons in neurons_per_layer:
    output_file += str(neurons) + "-"
output_file = output_file[:-1]  # Remove trailing dash
output_file += f"_states{num_states}_disentanglement{disentanglement_level}_train-indices{train_indices.start}:{train_indices.stop-1}_cilead.pth"

# Save model state dict
# Convert range objects to lists for PyTorch 2.6 compatibility (weights_only=True)
train_indices_list = list(train_indices) if isinstance(train_indices, range) else train_indices
test_indices_list = list(test_indices) if isinstance(test_indices, range) else test_indices

torch.save({
    'model_state_dict': NN.state_dict(),
    'neurons_per_layer': neurons_per_layer,
    'num_states': num_states,
    'num_params': num_params,
    'num_outs': num_outs,
    'disentanglement_level': disentanglement_level,
    'train_indices': train_indices_list,
    'test_indices': test_indices_list,
    'final_train_loss': float(final_train_loss),
    'final_test_loss': float(final_test_loss),
    'params_min': params_min,
    'params_max': params_max,
    'out_min': out_min,
    'out_max': out_max,
    'tspan': tspan,
}, output_file)

print(f"\nModel saved to: {output_file}")
