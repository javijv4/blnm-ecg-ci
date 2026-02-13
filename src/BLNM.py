"""
Branched Latent Neural Maps module.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def adimensionalize(data, data_min, data_max):
    """
    Transform a 3D `tensor` or a 2D `matrix` into the adimensional range [-1, 1].
    
    Parameters:
    -----------
    data : np.ndarray or torch.Tensor
        2D matrix or 3D tensor
    data_min : np.ndarray or torch.Tensor
        Minimum values for normalization
    data_max : np.ndarray or torch.Tensor
        Maximum values for normalization
        
    Returns:
    --------
    np.ndarray or torch.Tensor
        Adimensionalized data in range [-1, 1]
    """
    return (2.0 * data - data_min - data_max) / (data_max - data_min)


def dimensionalize(data, data_min, data_max):
    """
    Transform a 3D tensor or a 2D matrix `data` into the original range [`data_min`, `data_max`].
    
    Parameters:
    -----------
    data : np.ndarray or torch.Tensor
        2D matrix or 3D tensor in adimensional range [-1, 1]
    data_min : np.ndarray or torch.Tensor
        Minimum values for denormalization
    data_max : np.ndarray or torch.Tensor
        Maximum values for denormalization
        
    Returns:
    --------
    np.ndarray or torch.Tensor
        Dimensionalized data in original range
    """
    return (data_min + data_max + (data_max - data_min) * data) / 2.0




class BLNM(nn.Module):
    """
    Branched Latent Neural Map with two input branches that merge.
    """
    def __init__(self, neurons_per_layer, num_inps_1, num_inps_2, num_outs, disentanglement_level=1):
        """
        Build a Branched Latent Neural Map with (`num_inps_1` + `num_inps_2`) inputs and `num_outputs` outputs.
        The number of neurons per hidden layer are specified in the `neurons_per_layer` vector.
        The number of hidden layers where the first and second inputs are separated is specified by `disentanglement_level`.
        
        Parameters:
        -----------
        neurons_per_layer : list of int
            Number of neurons per hidden layer
        num_inps_1 : int
            Number of inputs for first branch
        num_inps_2 : int
            Number of inputs for second branch
        num_outs : int
            Number of outputs
        disentanglement_level : int, optional
            Number of hidden layers where inputs are separated (default: 1)
        """
        super(BLNM, self).__init__()
        
        n_layers = len(neurons_per_layer)
        
        if disentanglement_level < 1 or disentanglement_level > n_layers:
            raise ValueError("The disentanglement level must be between 1 and the total number of hidden layers")
        
        # Build first branch
        branch_1_layers = []
        inps_1 = num_inps_1
        for index in range(disentanglement_level):
            branch_inps_1 = neurons_per_layer[index] // 2
            branch_1_layers.append(nn.Linear(inps_1, branch_inps_1))
            inps_1 = branch_inps_1
        
        # Build second branch
        branch_2_layers = []
        inps_2 = num_inps_2
        for index in range(disentanglement_level):
            branch_inps_2 = neurons_per_layer[index] - (neurons_per_layer[index] // 2)
            branch_2_layers.append(nn.Linear(inps_2, branch_inps_2))
            inps_2 = branch_inps_2
        
        self.branch_1 = nn.ModuleList(branch_1_layers)
        self.branch_2 = nn.ModuleList(branch_2_layers)
        
        # Build merged layers
        # Julia: for index in disentanglement_level : (n_layers - 1)
        # Julia uses 1-indexed arrays, so with disentanglement_level=2, n_layers=7:
        #   index goes from 2 to 6 (1-indexed) = indices 1 to 5 (0-indexed)
        #   Creates: neurons[1]->neurons[2], neurons[2]->neurons[3], ..., neurons[5]->neurons[6]
        #   Then separately: neurons[6]->num_outs (output layer)
        merged_layers = []
        # Convert Julia 1-indexed to Python 0-indexed: disentanglement_level-1 to n_layers-1
        # range(disentanglement_level-1, n_layers-1) gives [1, 2, 3, 4, 5] for disentanglement_level=2, n_layers=7
        for index in range(disentanglement_level - 1, n_layers - 1):
            # Hidden layers: neurons[index] -> neurons[index + 1]
            merged_layers.append(nn.Linear(neurons_per_layer[index], neurons_per_layer[index + 1]))
        # Add output layer separately (matches Julia's separate push!)
        # Output layer: neurons[n_layers-1] -> num_outs
        merged_layers.append(nn.Linear(neurons_per_layer[n_layers - 1], num_outs))
        
        self.merged = nn.ModuleList(merged_layers)
        
    def forward(self, inputs):
        """
        Forward pass through the BLNM.
        
        Parameters:
        -----------
        inputs : tuple of torch.Tensor
            Tuple containing (input_1, input_2)
            input_1: shape (1, num_times) or (num_times, 1) - time dimension
            input_2: shape (num_params, num_times) or (num_times, num_params) - parameters
            
        Returns:
        --------
        torch.Tensor
            Network output
        """
        input_1, input_2 = inputs
        
        # Handle 3D inputs (with simulation/batch dimension)
        # Julia Flux processes (features, time, batch) directly
        # PyTorch needs to reshape to (time * batch, features) for processing
        is_3d = input_1.dim() == 3
        
        if is_3d:
            # Reshape 3D (features, time, batch) to 2D (time * batch, features)
            # This allows processing all simulations at once
            num_features_1, num_times, num_sims = input_1.shape
            num_features_2 = input_2.shape[0]
            input_1 = input_1.permute(1, 2, 0).contiguous()  # (time, batch, features)
            input_1 = input_1.view(-1, num_features_1)  # (time * batch, features)
            input_2 = input_2.permute(1, 2, 0).contiguous()  # (time, batch, features)
            input_2 = input_2.view(-1, num_features_2)  # (time * batch, features)
        else:
            # Handle 2D inputs - PyTorch Linear expects (batch/time, features)
            # Julia Flux expects (features, batch), so we need to transpose for PyTorch
            # If inputs are (features, time), transpose them to (time, features)
            if input_1.shape[0] < input_1.shape[1]:
                # (features, time) -> (time, features)
                input_1 = input_1.T
            if input_2.shape[0] < input_2.shape[1]:
                # (features, time) -> (time, features)  
                input_2 = input_2.T
        
        # Process first branch
        x1 = input_1
        for layer in self.branch_1:
            x1 = F.tanh(layer(x1))
        
        # Process second branch
        x2 = input_2
        for layer in self.branch_2:
            x2 = F.tanh(layer(x2))
        
        # Join branches along feature dimension
        x = torch.cat([x1, x2], dim=-1)
        
        # Process merged layers
        for i, layer in enumerate(self.merged):
            if i == len(self.merged) - 1:
                x = layer(x)  # Identity activation for output layer
            else:
                x = F.tanh(layer(x))
        
        # Reshape output back to match input format
        if is_3d:
            # Reshape from (time * batch, features) back to (features, time, batch)
            num_outs = x.shape[-1]
            x = x.view(num_times, num_sims, num_outs)  # (time, batch, features)
            x = x.permute(2, 0, 1)  # (features, time, batch)
        else:
            # Transpose back to (features, time) format to match Julia output
            # Julia always returns (features, batch) format
            if x.dim() == 2:
                x = x.T
        
        return x


def build_BLNM(neurons_per_layer, num_inps_1, num_inps_2, num_outs, disentanglement_level=1):
    """
    Build a Branched Latent Neural Map.
    
    Parameters:
    -----------
    neurons_per_layer : list of int
        Number of neurons per hidden layer
    num_inps_1 : int
        Number of inputs for first branch
    num_inps_2 : int
        Number of inputs for second branch
    num_outs : int
        Number of outputs
    disentanglement_level : int, optional
        Number of hidden layers where inputs are separated (default: 1)
        
    Returns:
    --------
    BLNM
        Initialized BLNM model
    """
    model = BLNM(neurons_per_layer, num_inps_1, num_inps_2, num_outs, disentanglement_level)
    return model.double()  # Use float64 (equivalent to Flux.f64)


def loss_MSE_BLNM(BLNM_model, input_1, input_2, output):
    """
    Mean Square Error (MSE) loss function for a `BLNM` receiving `input_1` and `input_2` as inputs,
    comparing the predictions with `output`, as 3D tensors or 2D matrices.
    
    Parameters:
    -----------
    BLNM_model : BLNM
        The BLNM model
    input_1 : torch.Tensor
        First input tensor
    input_2 : torch.Tensor
        Second input tensor
    output : torch.Tensor
        Target output tensor
        
    Returns:
    --------
    torch.Tensor
        MSE loss value
    """
    if isinstance(input_1, np.ndarray):
        input_1 = torch.from_numpy(input_1).double()
    if isinstance(input_2, np.ndarray):
        input_2 = torch.from_numpy(input_2).double()
    if isinstance(output, np.ndarray):
        output = torch.from_numpy(output).double()
    
    predicted = BLNM_model((input_1, input_2))
    
    # Handle different output shapes
    if output.ndim == 3:
        # 3D case: (num_outs, num_times, num_samples)
        output_size = output.shape[0]
        predicted = predicted[:output_size, :, :]
    else:
        # 2D case: (num_outs, num_times)
        output_size = output.shape[0]
        predicted = predicted[:output_size, :]
    
    return F.mse_loss(predicted, output)


def loss_grad_initparams_BLNM(loss_fn, BLNM_model, input_1, input_2, output):
    """
    Compile `loss` function and its gradients given a set of tunable parameters for a Branched Latent Neural Map `BLNM`.
    The `BLNM` receives `input_1` and `input_2` as inputs and compares the predictions with `output`.
    
    Parameters:
    -----------
    loss_fn : callable
        Loss function to use
    BLNM_model : BLNM
        The BLNM model
    input_1 : np.ndarray
        First input array (3D tensor)
    input_2 : np.ndarray
        Second input array (3D tensor)
    output : np.ndarray
        Target output array (3D tensor)
        
    Returns:
    --------
    tuple
        (loss_fun, grad_fun, p0) where:
        - loss_fun: function that computes loss given parameters
        - grad_fun: function that computes gradients given parameters
        - p0: initial parameter vector
    """
    # Get device from model (assumes model is already on the correct device)
    device = next(BLNM_model.parameters()).device
    
    # Convert inputs to torch tensors and move to same device as model
    if isinstance(input_1, np.ndarray):
        input_1_t = torch.from_numpy(input_1).double().to(device)
    else:
        input_1_t = input_1.double().to(device)
    
    if isinstance(input_2, np.ndarray):
        input_2_t = torch.from_numpy(input_2).double().to(device)
    else:
        input_2_t = input_2.double().to(device)
    
    if isinstance(output, np.ndarray):
        output_t = torch.from_numpy(output).double().to(device)
    else:
        output_t = output.double().to(device)
    
    # Get initial parameters
    params = list(BLNM_model.parameters())
    p0 = torch.cat([p.flatten() for p in params])
    p0_np = p0.detach().cpu().numpy()  # Move to CPU before converting to numpy
    
    def loss_fun(w):
        """Compute loss given parameter vector w."""
        # Reshape w back into model parameters
        idx = 0
        with torch.no_grad():
            for param in BLNM_model.parameters():
                param_size = param.numel()
                param.data = torch.from_numpy(w[idx:idx+param_size]).reshape(param.shape).double().to(device)
                idx += param_size
        
        BLNM_model.zero_grad()
        loss = loss_fn(BLNM_model, input_1_t, input_2_t, output_t)
        return loss.item()
    
    def grad_fun(w):
        """Compute gradients given parameter vector w. Returns gradient array."""
        # Reshape w back into model parameters
        idx = 0
        for param in BLNM_model.parameters():
            param_size = param.numel()
            param.data = torch.from_numpy(w[idx:idx+param_size]).reshape(param.shape).double().to(device)
            idx += param_size
        
        BLNM_model.zero_grad()
        loss = loss_fn(BLNM_model, input_1_t, input_2_t, output_t)
        loss.backward()
        
        # Flatten gradients
        grads = []
        for param in BLNM_model.parameters():
            if param.grad is not None:
                grads.append(param.grad.flatten())
            else:
                grads.append(torch.zeros_like(param).flatten())
        
        grad_flat = torch.cat(grads).detach().cpu().numpy()  # Move to CPU before converting to numpy
        return grad_flat
    
    return loss_fun, grad_fun, p0_np
