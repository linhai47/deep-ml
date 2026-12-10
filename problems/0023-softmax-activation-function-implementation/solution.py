import torch
import torch.nn.functional as F

def softmax(scores: list[float]) -> list[float]:
    x = torch.tensor(scores, dtype=torch.float32)

    pro = F.softmax(x, dim=0)

    return [round(v, 4) for v in pro.tolist()]
