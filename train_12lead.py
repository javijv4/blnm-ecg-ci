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
from src.Utils import adimensionalize_dataset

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
dataset_file = f"data/{prefix}dataset_12lead.pkl"
output_folder = f"NNs/{prefix}"

# BLNM settings
neurons_per_layer = [19, 19, 19, 19, 19, 19, 19]
num_states = 10
disentanglement_level = 2

# Optimizer settings
optimizer_name = "L-BFGS-B"
max_iterations = 50000
out_freq = 100
max_time = 18000  # 5 hours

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
times_adim, params_adim, outputs_adim = adimensionalize_dataset(dataset, resample_dt)
num_params = params_adim.shape[0]
num_outs = outputs_adim.shape[0]

# Calculate maximum and minimum of parameters and outputs from the dataset
params_min = np.min(params_adim, axis=(1, 2), keepdims=True)
params_max = np.max(params_adim, axis=(1, 2), keepdims=True)

out_min = np.min(outputs_adim, axis=(1, 2), keepdims=True)
out_max = np.max(outputs_adim, axis=(1, 2), keepdims=True)

# Get time span from dataset
tspan = times_adim[0, :, 0]

# Splitting between training and testing set.
params_train = params_adim[:, :, train_indices]
times_train = times_adim[:, :, train_indices]
outputs_train = outputs_adim[:, :, train_indices]
params_test = params_adim[:, :, test_indices]
times_test = times_adim[:, :, test_indices]
outputs_test = outputs_adim[:, :, test_indices]

# Define the Branched Latent Neural Map for Float64 operations.
NN = build_BLNM(neurons_per_layer, 1, num_params, num_states, disentanglement_level)
NN = NN.to(device)
print(f"Model moved to: {next(NN.parameters()).device}")

# Convert data to torch tensors and move to device
times_train_t = torch.from_numpy(times_train).double().to(device)
params_train_t = torch.from_numpy(params_train).double().to(device)
outputs_train_t = torch.from_numpy(outputs_train).double().to(device)
times_test_t = torch.from_numpy(times_test).double().to(device)
params_test_t = torch.from_numpy(params_test).double().to(device)
outputs_test_t = torch.from_numpy(outputs_test).double().to(device)
print(f"Data tensors moved to: {times_train_t.device}")

# Compile Branched Latent Neural Map (first run).
print("Compiling BLNM (first forward pass)...")
start = time.time()
_ = NN((times_train_t, params_train_t))
print(f"  Time: {time.time() - start:.6f} seconds")

# Compile MSE loss function (first run).
print("Compiling loss function (first run)...")
start = time.time()
_ = loss_MSE_BLNM(NN, times_train_t, params_train_t, outputs_train_t)
print(f"  Time: {time.time() - start:.6f} seconds")

# Reset neural network parameters with random values.
print("Initializing network parameters with random values...")
for p in NN.parameters():
    p.data = torch.randn_like(p)

# Callback function.
iteration_counter = [0]
start_time = time.time()

def callback(x):
    """Callback function for optimizer."""
    iteration_counter[0] += 1
    
    if iteration_counter[0] % out_freq == 0:
        train_loss = loss_MSE_BLNM(NN, times_train_t, params_train_t, outputs_train_t)
        test_loss = loss_MSE_BLNM(NN, times_test_t, params_test_t, outputs_test_t)
        
        print(f"Training loss = {train_loss.item():.6e}, "
              f"testing loss = {test_loss.item():.6e}, "
              f"epoch = {iteration_counter[0]}")

# Prepare loss and gradient functions.
loss_fun, grad_fun, p0 = loss_grad_initparams_BLNM(
    loss_MSE_BLNM, NN, times_train, params_train, outputs_train
)

# Train the neural network.
print(f"\n***** {optimizer_name} OPTIMIZER FOR {max_iterations} EPOCHS OR A MAXIMUM TRAINING TIME OF {max_time // 60} MINUTES *****\n")

start_train = time.time()

# Map optimizer names
optimizer_map = {
    'Nelder-Mead': 'Nelder-Mead',
    'L-BFGS-B': 'L-BFGS-B',
    'BFGS': 'BFGS',
    'CG': 'CG',
}

method = optimizer_map.get(optimizer_name, 'L-BFGS-B')

# Options for the optimizer - set very loose tolerances to prevent early convergence
options = {
    'maxiter': max_iterations,
    'disp': False,  # We'll print our own messages
    'maxfun': 150000,  # Maximum function evaluations
}

# For L-BFGS-B, set very loose convergence tolerances to prevent early stopping
if method == 'L-BFGS-B':
    options['ftol'] = 1e-12  
    options['gtol'] = 1e-12 
    options['maxls'] = 20  # Maximum line search steps


current_params = p0.copy()
result = None
last_iteration_count = 0

result = minimize(
    loss_fun,
    current_params,
    method=method,
    jac=grad_fun,
    options=options,
    callback=callback
)
        
train_time = time.time() - start_train
print(f"\nTraining completed in {train_time:.2f} seconds ({train_time/60:.2f} minutes)")
if result is not None:
    print(f"Final training loss: {result.fun:.6e}")
    print(f"Number of iterations: {iteration_counter[0]}")
else:
    print(f"Number of iterations: {iteration_counter[0]}")

# Final evaluation
final_train_loss = loss_MSE_BLNM(NN, times_train_t, params_train_t, outputs_train_t)
final_test_loss = loss_MSE_BLNM(NN, times_test_t, params_test_t, outputs_test_t)
print(f"Final testing loss: {final_test_loss.item():.6e}")

# Save neural network.
os.makedirs(output_folder, exist_ok=True)
output_file = output_folder + "BLNM_"
for neurons in neurons_per_layer:
    output_file += str(neurons) + "-"
output_file = output_file[:-1]  # Remove trailing dash
output_file += f"_states{num_states}_disentanglement{disentanglement_level}_train-indices{train_indices.start}:{train_indices.stop-1}_12lead.pth"

# Save model state dict
# Convert range objects to lists for PyTorch 2.6 compatibility (weights_only=True)
train_indices_list = list(train_indices) if isinstance(train_indices, range) else train_indices
test_indices_list = list(test_indices) if isinstance(test_indices, range) else test_indices

torch.save({
    'model_state_dict': NN.state_dict(),
    'neurons_per_layer': neurons_per_layer,
    'num_states': num_states,
    'num_params': num_params,
    'disentanglement_level': disentanglement_level,
    'train_indices': train_indices_list,
    'test_indices': test_indices_list,
    'final_train_loss': final_train_loss.item(),
    'final_test_loss': final_test_loss.item(),
    'params_min': params_min,
    'params_max': params_max,
    'out_min': out_min,
    'out_max': out_max,
    'tspan': tspan,
}, output_file)

print(f"\nModel saved to: {output_file}")
