#!/usr/bin/env python
# -*-coding:utf-8 -*-
"""
Plot training and testing losses for both 12-lead and CI-lead cases.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

# Paths to loss files
# Path to dataset with the ECGs from electrophysiology simulations.
prefix = "only_conductivities_"
dataset_file = f"data/{prefix}dataset_12lead.pkl"
output_folder = f"NNs/{prefix}"

num_states = 10
disentanglement_level = 2
train_indices = range(0, 41)
results_12lead_file = f"{output_folder}/loss_{num_states}_disentanglement{disentanglement_level}_train-indices{train_indices.start}:{train_indices.stop}_12lead.txt"

num_states = 220
results_cilead_file = f"{output_folder}/loss_{num_states}_disentanglement{disentanglement_level}_train-indices{train_indices.start}:{train_indices.stop}_cilead.txt"

# Output directory for figures
figs_folder = f"{output_folder}figs_comparison/"
os.makedirs(figs_folder, exist_ok=True)

def read_loss_file(filepath):
    """
    Read training loss file.
    
    Parameters:
    -----------
    filepath : str
        Path to the loss file
        
    Returns:
    --------
    tuple
        (epochs, train_losses, test_losses, best_train_loss, best_test_loss)
    """
    if not os.path.exists(filepath):
        print(f"Warning: File not found: {filepath}")
        return None, None, None, None, None
    
    epochs = []
    train_losses = []
    test_losses = []
    best_train_loss = None
    best_test_loss = None
    
    with open(filepath, 'r') as f:
        lines = f.readlines()
        for line in lines:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            
            # Parse header lines
            if line.startswith('best_train_loss'):
                best_train_loss = float(line.split('\t')[1])
            elif line.startswith('best_test_loss'):
                best_test_loss = float(line.split('\t')[1])
            elif line.startswith('epoch'):
                # Skip header line
                continue
            else:
                # Parse data line
                parts = line.split('\t')
                if len(parts) >= 3:
                    try:
                        epochs.append(int(parts[0]))
                        train_losses.append(float(parts[1]))
                        test_losses.append(float(parts[2]))
                    except ValueError:
                        continue
    
    if len(epochs) == 0:
        print(f"Warning: No data found in {filepath}")
        return None, None, None, None, None
    
    return (np.array(epochs), np.array(train_losses), np.array(test_losses), 
            best_train_loss, best_test_loss)


# Read loss files
print("Reading loss files...")
epochs_12lead, train_losses_12lead, test_losses_12lead, best_train_12lead, best_test_12lead = read_loss_file(results_12lead_file)
epochs_cilead, train_losses_cilead, test_losses_cilead, best_train_cilead, best_test_cilead = read_loss_file(results_cilead_file)

# Check if we have data
if epochs_12lead is None and epochs_cilead is None:
    print("Error: No loss data found for either case!")
    exit(1)

# Also create a single combined plot
fig2, ax = plt.subplots(figsize=(12, 6))

if epochs_12lead is not None:
    ax.plot(epochs_12lead, train_losses_12lead, 'b-', linewidth=2, label='12-lead Training', alpha=0.7)
    ax.plot(epochs_12lead, test_losses_12lead, 'b--', linewidth=2, label='12-lead Testing', alpha=0.7)

if epochs_cilead is not None:
    ax.plot(epochs_cilead, train_losses_cilead, 'r-', linewidth=2, label='CI-lead Training', alpha=0.7)
    ax.plot(epochs_cilead, test_losses_cilead, 'r--', linewidth=2, label='CI-lead Testing', alpha=0.7)

ax.set_xlabel('Epoch', fontsize=14)
ax.set_ylabel('Loss', fontsize=14)
ax.set_title('Training and Testing Losses: 12-lead vs CI-lead', fontsize=16, fontweight='bold')
ax.set_yscale('log')
ax.grid(True, alpha=0.3)
ax.legend(fontsize=11, loc='best')

plt.tight_layout()

fig_file2 = os.path.join(figs_folder, "training_losses_combined.png")
plt.savefig(fig_file2, dpi=300, bbox_inches='tight')
print(f"Saved combined plot: {fig_file2}")

# Print summary statistics
print("\n" + "="*80)
print("SUMMARY STATISTICS")
print("="*80)

if epochs_12lead is not None:
    print("\n12-lead:")
    print(f"  Training Loss - Mean: {np.mean(train_losses_12lead):.6e}, "
          f"Min: {np.min(train_losses_12lead):.6e}, "
          f"Max: {np.max(train_losses_12lead):.6e}")
    print(f"  Testing Loss  - Mean: {np.mean(test_losses_12lead):.6e}, "
          f"Min: {np.min(test_losses_12lead):.6e}, "
          f"Max: {np.max(test_losses_12lead):.6e}")
    if best_train_12lead is not None:
        print(f"  Best Training Loss: {best_train_12lead:.6e}")
    if best_test_12lead is not None:
        print(f"  Best Testing Loss:  {best_test_12lead:.6e}")

if epochs_cilead is not None:
    print("\nCI-lead:")
    print(f"  Training Loss - Mean: {np.mean(train_losses_cilead):.6e}, "
          f"Min: {np.min(train_losses_cilead):.6e}, "
          f"Max: {np.max(train_losses_cilead):.6e}")
    print(f"  Testing Loss  - Mean: {np.mean(test_losses_cilead):.6e}, "
          f"Min: {np.min(test_losses_cilead):.6e}, "
          f"Max: {np.max(test_losses_cilead):.6e}")
    if best_train_cilead is not None:
        print(f"  Best Training Loss: {best_train_cilead:.6e}")
    if best_test_cilead is not None:
        print(f"  Best Testing Loss:  {best_test_cilead:.6e}")

print("="*80 + "\n")

plt.show()
