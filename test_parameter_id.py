#!/usr/bin/env python
# -*-coding:utf-8 -*-
'''
Created on 2026/02/16 10:33:03

@author: Javiera Jilberto Vallejos 
'''

# External packages
import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
from glob import glob
from scipy.optimize import minimize

# Import custom modules
from src.InOut import read_pkl
from src.BLNM import build_BLNM, loss_MSE_BLNM
from src.Utils import read_training_loss, interpolate_spline, resample_dataset, dimensionalize, adimensionalize

# Check for GPU availability
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

### User-defined parameters ###
num_trials = 100
patient_id = 'ci003'
patient_fldr = f'../../Patients/{patient_id}/'
sim_fldr = f'./{patient_fldr}/sims/sim_og/'

prefix = "only_conductivities_"
output_folder = f"NNs/{prefix}"
resample_dt = 1.0

# Config for each case
BLNM_CONFIG = {
    '12': {
        'dataset_file': f"data/{prefix}dataset_12lead.pkl",
        'BLNM_file_pth': f"{output_folder}BLNM_19-19-19-19-19-19-19_states10_disentanglement2_train-indices0:41_12lead.pth",
    },
    'ci': {
        'dataset_file': f"data/{prefix}dataset_cilead.pkl",
        'BLNM_file_pth': f"{output_folder}BLNM_19-19-19-19-19-19-19_states220_disentanglement2_train-indices0:41_cilead.pth",
    },
}

figs_folder = f"{output_folder}figs_parameter_id/"
os.makedirs(figs_folder, exist_ok=True)


def run_parameter_identification(which):
    """Run parameter identification for all test cases for one model (12 or ci)."""
    dataset_file = BLNM_CONFIG[which]['dataset_file']
    BLNM_file_pth = BLNM_CONFIG[which]['BLNM_file_pth']

    dataset = read_pkl(dataset_file)
    num_simulations = dataset["parameters"].shape[2]
    num_training = num_simulations // 4 * 3
    num_testing = num_simulations - num_training
    indices = range(num_training, num_simulations)
    indices_list = list(indices)
    num_samples = len(indices_list)

    checkpoint = torch.load(BLNM_file_pth, map_location=device, weights_only=False)
    neurons_per_layer = checkpoint['neurons_per_layer']
    num_states = checkpoint['num_states']
    num_params = checkpoint['num_params']
    num_outs = checkpoint.get('num_outs', num_params)
    disentanglement_level = checkpoint['disentanglement_level']

    NN = build_BLNM(neurons_per_layer, 1, num_params, num_outs, disentanglement_level)
    NN.load_state_dict(checkpoint['model_state_dict'])
    NN = NN.to(device)
    NN.eval()

    times = np.arange(dataset["times"][0], dataset["times"][-1] + resample_dt, resample_dt)
    tspan = (dataset["times"][0], dataset["times"][-1])
    num_times = len(times)
    times_adim, params_adim, outputs_adim = resample_dataset(dataset, resample_dt)
    num_params = params_adim.shape[0]
    num_outs = outputs_adim.shape[0]
    param_ranges = dataset['param_ranges']
    output_ranges = dataset['output_ranges']

    times_test = times_adim[:, :, indices_list]
    params_test = params_adim[:, :, indices_list]
    outputs_test_adim_t = torch.from_numpy(outputs_adim[:, :, indices_list]).double().to(device)
    times_adim_single = times_adim[:, :, 0]
    times_adim_t = torch.from_numpy(times_adim_single).double().to(device)

    all_param_errors = []
    all_errors = []
    all_found_params = []
    all_true_params = []

    for test_idx, sample_idx in enumerate(indices_list):
        if (test_idx + 1) % 4 == 0 or test_idx == 0:
            print(f"  Test case {test_idx + 1}/{num_samples} (sample {sample_idx})...")
        observations = outputs_test_adim_t[:, :, test_idx].cpu().numpy()
        true_params_adim = params_test[:, 0, test_idx]
        true_params_reshaped = true_params_adim.reshape(-1, 1)
        true_params_dimensional = dimensionalize(true_params_reshaped, param_ranges)
        true_params_dimensional = true_params_dimensional.flatten()

        def NN_optim(p, dummy=None):
            p = p.copy()
            p = np.clip(p, -1.0, 1.0)
            p_repeated = p.reshape(-1, 1)
            for index in range(num_times - 1):
                p_repeated = np.concatenate([p_repeated, p.reshape(-1, 1)], axis=1)
            p_repeated_t = torch.from_numpy(p_repeated).double().to(device)
            NN_out = NN((times_adim_t, p_repeated_t))
            NN_out_np = NN_out[:num_outs, :].detach().cpu().numpy()
            return np.mean((NN_out_np - observations) ** 2)

        p_found = np.zeros(num_params)
        left = -np.ones(num_params)
        right = np.ones(num_params)

        for i in range(num_trials):
            rndm = np.random.rand(num_params)
            p_0 = (right - left) * rndm + left
            result = minimize(NN_optim, p_0, method='Nelder-Mead', options={'maxiter': 20, 'disp': False})
            p_found = p_found + result.x
        p_found = p_found / num_trials

        p_found_reshaped = p_found.reshape(-1, 1)
        p_found_dimensional = dimensionalize(p_found_reshaped, param_ranges)
        p_found_dimensional = p_found_dimensional.flatten()

        param_mse = np.mean((p_found_dimensional - true_params_dimensional) ** 2)
        param_relative_errors = np.abs((p_found_dimensional - true_params_dimensional) / (np.abs(true_params_dimensional) + 1e-10)) * 100
        output_mse = NN_optim(p_found)

        all_errors.append(output_mse)
        all_param_errors.append(param_mse)
        all_found_params.append(p_found_dimensional.copy())
        all_true_params.append(true_params_dimensional.copy())

    found_arr = np.array(all_found_params)
    true_arr = np.array(all_true_params)
    rel_err = np.abs((found_arr - true_arr) / (np.abs(true_arr) + 1e-10)) * 100
    mean_relative_errors = np.mean(rel_err, axis=1)

    return {
        'indices_list': indices_list,
        'all_param_errors': np.array(all_param_errors),
        'all_errors': np.array(all_errors),
        'all_found_params': found_arr,
        'all_true_params': true_arr,
        'mean_relative_errors': mean_relative_errors,
    }


# Run for both 12-lead and CI-lead
print("\n" + "="*80)
print("Running parameter identification for 12-LEAD")
print("="*80)
results_12 = run_parameter_identification('12')

print("\n" + "="*80)
print("Running parameter identification for CI-LEAD")
print("="*80)
results_ci = run_parameter_identification('ci')

# Use parameter MSE for bar plot (or we could use mean relative error)
errors_12 = results_12['all_param_errors']
errors_ci = results_ci['all_param_errors']
indices_12 = results_12['indices_list']
indices_ci = results_ci['indices_list']

# Align by test case index (both have same number of test cases from same split)
n_bars = min(len(indices_12), len(indices_ci))
x = np.arange(n_bars)
width = 0.35

fig, ax = plt.subplots(figsize=(max(10, n_bars * 0.5), 6))
bars_12 = ax.bar(x - width/2, errors_12[:n_bars], width, label='12-lead', color='steelblue', alpha=0.9)
bars_ci = ax.bar(x + width/2, errors_ci[:n_bars], width, label='CI-lead', color='coral', alpha=0.9)

ax.set_xlabel('Test case (sample index)', fontsize=12)
ax.set_ylabel('Parameter MSE (dimensional)', fontsize=12)
ax.set_title('Parameter estimation error by test case: 12-lead vs CI-lead', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([str(indices_12[i]) for i in range(n_bars)])
ax.legend(fontsize=11)
ax.grid(True, axis='y', alpha=0.3)
plt.tight_layout()

fig_file = os.path.join(figs_folder, "parameter_estimation_error_comparison.png")
plt.savefig(fig_file, dpi=300, bbox_inches='tight')
print(f"Saved bar plot: {fig_file}")
plt.show()

# Optional: same plot using mean relative error (%)
rel_errors_12 = results_12['mean_relative_errors']
rel_errors_ci = results_ci['mean_relative_errors']

fig2, ax2 = plt.subplots(figsize=(max(10, n_bars * 0.5), 6))
ax2.bar(x - width/2, rel_errors_12[:n_bars], width, label='12-lead', color='steelblue', alpha=0.9)
ax2.bar(x + width/2, rel_errors_ci[:n_bars], width, label='CI-lead', color='coral', alpha=0.9)
ax2.set_xlabel('Test case (sample index)', fontsize=12)
ax2.set_ylabel('Mean relative parameter error (%)', fontsize=12)
ax2.set_title('Parameter estimation error by test case: 12-lead vs CI-lead', fontsize=14, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels([str(indices_12[i]) for i in range(n_bars)])
ax2.legend(fontsize=11)
ax2.grid(True, axis='y', alpha=0.3)
plt.tight_layout()

fig_file2 = os.path.join(figs_folder, "parameter_estimation_error_comparison_rel.png")
plt.savefig(fig_file2, dpi=300, bbox_inches='tight')
print(f"Saved relative error bar plot: {fig_file2}")
plt.show()

# Print summary for both
print("\n" + "="*80)
print("SUMMARY")
print("="*80)
print("\n12-lead:")
print(f"  Parameter MSE - Mean: {np.mean(errors_12):.6e}, Std: {np.std(errors_12):.6e}")
print(f"  Mean relative error - Mean: {np.mean(rel_errors_12):.2f}%")
print("\nCI-lead:")
print(f"  Parameter MSE - Mean: {np.mean(errors_ci):.6e}, Std: {np.std(errors_ci):.6e}")
print(f"  Mean relative error - Mean: {np.mean(rel_errors_ci):.2f}%")
print("="*80)
