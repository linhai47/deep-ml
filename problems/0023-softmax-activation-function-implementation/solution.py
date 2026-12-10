import torch
import torch.nn.functional as F

def softmax(scores: list[float]) -> list[float]:
    """
    Compute the softmax activation function using PyTorch's built-in API.
    Input:
      - scores: list of floats (logits)
    Returns:
      - list of floats representing the softmax probabilities.
    """
    # Your implementation here
    x  = torch.tensor(scores,dtype = torch.float32)

    pro = F.softmax(x,dim = 0)

    return [round(v, 4) for v in pro.tolist()]
   
