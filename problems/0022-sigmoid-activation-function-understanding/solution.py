import torch

def sigmoid(z: float) -> float:
    """
    Compute the sigmoid activation function.
    Input:
      - z: float or torch scalar tensor
    Returns:
      - sigmoid(z) as Python float rounded to 4 decimals.
    """
    z = torch.as_tensor(z,dtype  = torch.float32)
    result = torch.sigmoid(z)
    return result.item()
    pass
