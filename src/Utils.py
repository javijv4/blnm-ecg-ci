"""
Utilities module for kernels, ECG leads, and interpolation.
"""

import numpy as np
from scipy.interpolate import interp1d, UnivariateSpline
import re
import os


def EQkernel(t1, t2, l, sigma):
    """
    Exponentiated quadratic kernel for gaussian process emulators.
    `t1` and `t2` define the two input vectors.
    `l` and `sigma` represent amplitude and correlation length, respectively.
    
    Parameters:
    -----------
    t1 : np.ndarray
        First input vector (2D array)
    t2 : np.ndarray
        Second input vector (2D array)
    l : float
        Correlation length
    sigma : float
        Amplitude
        
    Returns:
    --------
    np.ndarray
        Kernel matrix
    """
    t1_sq = np.sum(t1 ** 2, axis=1, keepdims=True)
    t2_sq = np.sum(t2 ** 2, axis=1, keepdims=True)
    t1_t2 = 2 * t1 @ t2.T
    t = (t1_sq + t2_sq.T) - t1_t2
    return sigma**2 * np.exp(-0.5 / l**2 * t)


def add_bipolar_and_augmented_limb_leads(sources):
    """
    Transform RA, LA and LL `sources` into bipolar (I, II, III) and augmented (aVR, aVL, aVF) leads.
    `sources` is a generic 2D `matrix` or 3D `tensor`.
    
    Parameters:
    -----------
    sources : np.ndarray
        2D matrix or 3D tensor with shape (num_leads, num_times) or (num_leads, num_times, num_samples)
        
    Returns:
    --------
    np.ndarray
        Sources with bipolar and augmented leads added
    """
    if sources.ndim == 2:
        # 2D case: (num_leads, num_times)
        # Julia indices (1-based): RA=7, LA=8, LL=9
        # Python indices (0-based): RA=6, LA=7, LL=8
        one = sources[7:8, :] - sources[6:7, :]  # I = LA - RA
        two = sources[8:9, :] - sources[6:7, :]   # II = LL - RA
        three = sources[8:9, :] - sources[7:8, :]  # III = LL - LA
        
        sources[6:7, :] = one
        sources[7:8, :] = two
        sources[8:9, :] = three
        
        aVR = -0.5 * (one + two)   # aVR = - (I + II) / 2
        aVL = 0.5 * (one - three)  # aVL = (I - III) / 2
        aVF = 0.5 * (two + three)  # aVF = (II + III) / 2
        
        sources = np.concatenate([sources, aVR, aVL, aVF], axis=0)
    else:
        # 3D case: (num_leads, num_times, num_samples)
        # Julia indices (1-based): RA=7, LA=8, LL=9
        # Python indices (0-based): RA=6, LA=7, LL=8
        one = sources[7:8, :, :] - sources[6:7, :, :]  # I = LA - RA
        two = sources[8:9, :, :] - sources[6:7, :, :]  # II = LL - RA
        three = sources[8:9, :, :] - sources[7:8, :, :]  # III = LL - LA
        
        sources[6:7, :, :] = one
        sources[7:8, :, :] = two
        sources[8:9, :, :] = three
        
        aVR = -0.5 * (one + two)   # aVR = - (I + II) / 2
        aVL = 0.5 * (one - three)  # aVL = (I - III) / 2
        aVF = 0.5 * (two + three)  # aVF = (II + III) / 2
        
        sources = np.concatenate([sources, aVR, aVL, aVF], axis=0)
    
    return sources


def interpolate_linear(tensor, times, times_interp):
    """
    Interpolate a generic 3D `tensor`, defined on a `times` vector, onto a different `times_interp` vector by using linear polynomials.
    
    Parameters:
    -----------
    tensor : np.ndarray
        3D tensor with shape (num_variables, num_times, num_samples)
    times : np.ndarray
        Original time vector
    times_interp : np.ndarray
        Target time vector for interpolation
        
    Returns:
    --------
    np.ndarray
        Interpolated 3D tensor with shape (num_variables, len(times_interp), num_samples)
    """
    num_variables, num_times, num_samples = tensor.shape
    tensor_interp = np.zeros((num_variables, len(times_interp), num_samples))
    
    for idx_s in range(num_samples):
        for idx_v in range(num_variables):
            linear_interp = interp1d(times, tensor[idx_v, :, idx_s], kind='linear', 
                                     bounds_error=False, fill_value='extrapolate')
            tensor_interp[idx_v, :, idx_s] = linear_interp(times_interp)
    
    return tensor_interp


def interpolate_spline(vector, times, times_interp):
    """
    Interpolate a generic 1D `vector`, defined on a `times` vector, onto a different `times_interp` vector by using cubic splines.
    
    Parameters:
    -----------
    vector : np.ndarray
        1D vector to interpolate
    times : np.ndarray
        Original time vector
    times_interp : np.ndarray
        Target time vector for interpolation
        
    Returns:
    --------
    np.ndarray
        Interpolated 1D vector
    """
    spline_interp = UnivariateSpline(times, vector, k=3, s=0)
    vector_interp = spline_interp(times_interp)
    
    return vector_interp


def adimensionalize(data, ranges):
    """
    Transform a 2D matrix or 3D tensor into the adimensional range [-1, 1] using ranges.
    
    Parameters:
    -----------
    data : np.ndarray or torch.Tensor
        2D matrix with shape (num_vars, num_times) or 
        3D tensor with shape (num_vars, num_times, num_samples)
    ranges : np.ndarray
        Array with shape (num_vars, 2) where ranges[:, 0] contains minimum values
        and ranges[:, 1] contains maximum values for each variable
        
    Returns:
    --------
    np.ndarray or torch.Tensor
        Adimensionalized data in range [-1, 1]
    """
    # Extract min and max from ranges
    data_min = ranges[:, 0]
    data_max = ranges[:, 1]
    
    # Reshape min/max to broadcast correctly
    if data.ndim == 2:
        # 2D case: (num_vars, num_times)
        data_min = data_min.reshape(-1, 1)
        data_max = data_max.reshape(-1, 1)
    elif data.ndim == 3:
        # 3D case: (num_vars, num_times, num_samples)
        data_min = data_min.reshape(-1, 1, 1)
        data_max = data_max.reshape(-1, 1, 1)
    else:
        raise ValueError(f"Data must be 2D or 3D, got {data.ndim}D")
    
    # Handle division by zero (when min == max)
    range_diff = data_max - data_min
    if isinstance(data, np.ndarray):
        # If min == max, set result to 0 (middle of [-1, 1] range)
        mask = (range_diff == 0)
        result = (2.0 * data - data_min - data_max) / np.where(mask, 1.0, range_diff)
        result = np.where(mask, 0.0, result)
        return result
    else:
        import torch
        # If min == max, set result to 0 (middle of [-1, 1] range)
        mask = (range_diff == 0)
        range_diff_safe = torch.where(mask, torch.tensor(1.0, dtype=range_diff.dtype, device=range_diff.device), range_diff)
        result = (2.0 * data - data_min - data_max) / range_diff_safe
        result = torch.where(mask, torch.tensor(0.0, dtype=result.dtype, device=result.device), result)
        return result


def dimensionalize(data, ranges):
    """
    Transform a 2D matrix or 3D tensor from adimensional range [-1, 1] back to original range using ranges.
    
    Parameters:
    -----------
    data : np.ndarray or torch.Tensor
        2D matrix with shape (num_vars, num_times) or 
        3D tensor with shape (num_vars, num_times, num_samples)
        Data should be in adimensional range [-1, 1]
    ranges : np.ndarray
        Array with shape (num_vars, 2) where ranges[:, 0] contains minimum values
        and ranges[:, 1] contains maximum values for each variable
        
    Returns:
    --------
    np.ndarray or torch.Tensor
        Dimensionalized data in original range
    """
    # Extract min and max from ranges
    data_min = ranges[:, 0]
    data_max = ranges[:, 1]
    
    # Reshape min/max to broadcast correctly
    if data.ndim == 2:
        # 2D case: (num_vars, num_times)
        data_min = data_min.reshape(-1, 1)
        data_max = data_max.reshape(-1, 1)
    elif data.ndim == 3:
        # 3D case: (num_vars, num_times, num_samples)
        data_min = data_min.reshape(-1, 1, 1)
        data_max = data_max.reshape(-1, 1, 1)
    else:
        raise ValueError(f"Data must be 2D or 3D, got {data.ndim}D")
    
    # Dimensionalize: (min + max + (max - min) * data) / 2.0
    return (data_min + data_max + (data_max - data_min) * data) / 2.0


def resample_dataset(dataset, resample_dt):
    """
    Resample/interpolate dataset to a new time resolution.
    Note: This function does NOT adimensionalize - it assumes data is already adimensionalized.
    The dataset parameters and outputs should already be in adimensional range [-1, 1].
    
    Parameters:
    -----------
    dataset : dict
        Dictionary containing:
        - 'num': number of simulations
        - 'times': original time vector
        - 'parameters': parameters array (already adimensionalized)
        - 'outputs': outputs array (already adimensionalized)
    resample_dt : float
        New time step for resampling
        
    Returns:
    --------
    tuple
        (times_adim, params_adim, outputs_adim) where:
        - times_adim: adimensionalized time (shape: (1, num_times, num_simulations))
        - params_adim: resampled parameters (shape: (num_params, num_times, num_simulations))
        - outputs_adim: resampled outputs (shape: (num_outs, num_times, num_simulations))
    """
    num_simulations = dataset["num"]
    
    # Import times in the original range [0, 300] milliseconds.
    times = np.arange(dataset["times"][0], dataset["times"][-1] + resample_dt, resample_dt)
    tspan = (dataset["times"][0], dataset["times"][-1])
    num_times = len(times)
    times_adim = np.zeros((1, num_times, num_simulations))
    for idx in range(num_simulations):
        times_adim[0, :, idx] = times / tspan[1]

    # Import parameters in the adimensional range [-1, 1].
    params_adim = interpolate_linear(dataset["parameters"], dataset["times"], times)

    # Import outputs in the adimensional range [-1, 1].
    outputs_adim = interpolate_linear(dataset["outputs"], dataset["times"], times)

    return times_adim, params_adim, outputs_adim


def read_training_loss(log_file):
    """
    Read training loss from a log file.
    
    Parameters:
    -----------
    log_file : str
        Path to the training log file
        
    Returns:
    --------
    tuple
        (epochs, training_losses) arrays extracted from the log file
    """
    if not os.path.exists(log_file):
        raise FileNotFoundError(f"Log file not found: {log_file}")
    
    epochs = []
    training_losses = []
    
    # Pattern to match: "Training loss = 1.326590e+02, testing loss = 1.560233e+02, epoch = 100"
    pattern = r'Training loss = ([\d\.e\+\-]+), testing loss = [\d\.e\+\-]+, epoch = (\d+)'
    
    with open(log_file, 'r') as f:
        for line in f:
            match = re.search(pattern, line)
            if match:
                loss_value = float(match.group(1))
                epoch = int(match.group(2))
                training_losses.append(loss_value)
                epochs.append(epoch)
    
    if len(epochs) == 0:
        raise ValueError(f"No training loss data found in log file: {log_file}")
    
    epochs = np.array(epochs)
    training_losses = np.array(training_losses)
    
    return epochs, training_losses