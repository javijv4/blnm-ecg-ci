
import os
import pickle
from glob import glob

import numpy as np


def read_ecgs(path_to_sims_folder, parameters, selected_params=None):
    sim_fldrs = sorted([d for d in os.listdir(path_to_sims_folder) if os.path.isdir(os.path.join(path_to_sims_folder, d)) and d.startswith('sim_')])

    # Look at the first simulation folder to determine number of ECG leads
    results_fldr = sim_fldrs[0]
    ecg_files = glob(os.path.join(path_to_sims_folder, results_fldr, 'ecglead*'))
    num_ecg_files = len(ecg_files)

    # Read first ecg_file to get time vector
    ecg_data = np.loadtxt(ecg_files[0], delimiter=',')
    time = ecg_data[:, 0]
    max_time = time[-1]
    dt = time[1] - time[0]
    nsteps = int(max_time / dt) + 1
    time = np.linspace(0, max_time, nsteps)

    ecg_data = np.zeros((num_ecg_files, nsteps, len(sim_fldrs)))

    valid_sims = []
    for i, results_fldr in enumerate(sim_fldrs):
        valid = True
        for j in range(num_ecg_files):
            ecg_file = os.path.join(path_to_sims_folder, results_fldr, f'ecglead_{j+1}.txt')
            if not os.path.isfile(ecg_file):
                raise FileNotFoundError(f"ECG file {ecg_file} not found.")

            # Read first one
            data = np.loadtxt(ecg_file, delimiter=',')
            if data.shape[0] < nsteps:
                print(f"ECG file {ecg_file} for sim {results_fldr} has fewer data points than expected.")
                valid = False
                break
            ecg_data[j, :, i] = data[-nsteps:,1]

        if valid:
            valid_sims.append(i)

    print(f"Found {len(valid_sims)} valid simulations.")

    valid_sims = list(set(valid_sims))
    ecg_data = ecg_data[:, :, valid_sims]
    parameters = parameters[valid_sims]

    if selected_params is not None:
        parameters = parameters[:, selected_params]

    # Split into 12-lead and CI-lead ECGs
    ecg_12lead_data = ecg_data[-9:, :, :]
    ecg_cilead_data = ecg_data[:num_ecg_files - 9, :, :]

    # Prepare parameters to match expected shape (num_params, num_times, num_samples)
    num_params = parameters.shape[1]
    num_times = ecg_12lead_data.shape[1]
    num_samples = ecg_12lead_data.shape[2]
    params_expanded = np.zeros((num_params, num_times, num_samples))
    for i in range(num_samples):
        for j in range(num_params):
            params_expanded[j, :, i] = parameters[i, j]

    # Normalize parameters to [-1, 1]
    for j in range(num_params):
        min_val = np.min(params_expanded[j, :, :])
        max_val = np.max(params_expanded[j, :, :])
        if max_val > min_val:
            params_expanded[j, :, :] = 2 * (params_expanded[j, :, :] - min_val) / (max_val - min_val) - 1
        else:
            params_expanded[j, :, :] = 0.0
    
    # Normalize outputs to [-1, 1]
    for j in range(ecg_12lead_data.shape[0]):
        min_val = np.min(ecg_12lead_data[j, :, :])
        max_val = np.max(ecg_12lead_data[j, :, :])
        if max_val > min_val:
            ecg_12lead_data[j, :, :] = 2 * (ecg_12lead_data[j, :, :] - min_val) / (max_val - min_val) - 1
        else:
            ecg_12lead_data[j, :, :] = 0.0

    for j in range(ecg_cilead_data.shape[0]):
        min_val = np.min(ecg_cilead_data[j, :, :])
        max_val = np.max(ecg_cilead_data[j, :, :])
        if max_val > min_val:
            ecg_cilead_data[j, :, :] = 2 * (ecg_cilead_data[j, :, :] - min_val) / (max_val - min_val) - 1
        else:
            ecg_cilead_data[j, :, :] = 0.0

    return time, ecg_12lead_data, ecg_cilead_data, params_expanded
    

ref_dataset = "../BLNM_og/12lead/data/ECGs_HLHS.pkl"
with open(ref_dataset, 'rb') as f:
    data = pickle.load(f)

"""
The structure of data is as follows:
data = {
    'num': 200,  # number of samples
    'times': np.ndarray with time values (num_times,),
    'parameters': np.ndarray of shape (num_params, num_times, num_samples). 
                  Note that it repeats the parameters along the time axis.,
    'outputs': np.ndarray of shape (n_outputs, num_times, num_samples)
}
"""

patient_id = 'ci003'
patient_fldr = f'../../Patients/{patient_id}/'
sims_fldr = f'./{patient_fldr}/sims/'
dataset_fldr = './data/'
prefix = 'only_conductivities_'
selected_params = [3,4,5]   # Only conductivities: gNa, gK, gCal
os.makedirs(dataset_fldr, exist_ok=True)

# Read parameter combinations
parameters = np.loadtxt(f'{sims_fldr}/data/parameter_combinations.txt')

time, ecg_12lead_data, ecg_cilead_data, params_expanded = read_ecgs(sims_fldr, parameters, selected_params)
dataset_12lead = {
    'num': ecg_12lead_data.shape[2],
    'times': time,
    'parameters': params_expanded,
    'outputs': ecg_12lead_data
}

dataset_cilead = {
    'num': ecg_cilead_data.shape[2],
    'times': time,
    'parameters': params_expanded,
    'outputs': ecg_cilead_data
}

with open(f'{dataset_fldr}/{prefix}dataset_12lead.pkl', 'wb') as f:
    pickle.dump(dataset_12lead, f)

with open(f'{dataset_fldr}/{prefix}dataset_cilead.pkl', 'wb') as f:
    pickle.dump(dataset_cilead, f)


import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(data['outputs'][0])
axes[0].set_title('Example Data')
axes[1].plot(dataset_12lead['outputs'][0])
axes[1].set_title('New Simulation')
axes[0].set_xlabel('Time Steps')
axes[1].set_xlabel('Time Steps')
axes[0].set_ylabel('ECG Signal')
axes[1].set_ylabel('ECG Signal')
plt.savefig(f'example_ecg_comparison.png', dpi=300)