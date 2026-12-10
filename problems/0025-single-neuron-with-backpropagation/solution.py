import torch
import torch.nn as nn

def train_neuron(features: torch.Tensor, labels: torch.Tensor, initial_weights: torch.Tensor, initial_bias: float, learning_rate: float, epochs: int) -> tuple[list[float], float, list[float]]:
    """
    Simulates a single neuron with sigmoid activation and trains it using
    backpropagation with MSE loss via SGD.

    Args:
        features: Input feature tensor of shape (n_samples, n_features)
        labels: Binary label tensor of shape (n_samples,)
        initial_weights: Initial weight tensor of shape (n_features,)
        initial_bias: Initial bias scalar
        learning_rate: Learning rate for SGD
        epochs: Number of training epochs

    Returns:
        Tuple of (updated_weights, updated_bias, mse_values) all rounded to 4 decimal places
    """
    # Your code here
    x,y,w,b= features,labels,initial_weights,torch.tensor(initial_bias,dtype = torch.float32)
    w.requires_grad_(True)
    b.requires_grad_(True)
    mse = []
    for _ in range(epochs):
        z = x@w + b
        pro =torch.sigmoid(z)
        criterion = nn.MSELoss()
        loss = criterion(pro,y)
        mse.append(loss.item())
        loss.backward()

        with torch.no_grad():
            w -= w.grad * learning_rate
            b -= b.grad *learning_rate
            w.grad.zero_()
            b.grad.zero_()
        
    w = [round(t,4) for t in w.detach().tolist()]
    b = round(b.item(),4)
    return w,b,[round(v,4) for v in mse]


    pass