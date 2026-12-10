
import numpy as np
import torch
import torch.nn.functional as F
import math
from typing import Tuple

# DO NOT CHANGE SEED
np.random.seed(42)


def _to_tensor(x):
    return x if isinstance(x, torch.Tensor) else torch.as_tensor(x, dtype=torch.float32)


class Layer:
    def set_input_shape(self, shape):
        self.input_shape = shape

    def layer_name(self):
        return self.__class__.__name__

    def parameters(self):
        return 0

    def forward_pass(self, X, training=True):
        raise NotImplementedError

    def backward_pass(self, accum_grad):
        raise NotImplementedError

    def output_shape(self):
        raise NotImplementedError


class Dense(Layer):
    def __init__(self, n_units, input_shape=None):
        self.layer_input = None
        self.layer_output = None
        self.input_shape = input_shape
        self.n_units = n_units
        self.trainable = True
        self.W = None
        self.b = None
        self._opt = None

    def initialize(self, optimizer):
        n_in = self.input_shape[0]
        limit = 1 / math.sqrt(n_in)

        W_np = np.random.uniform(
            -limit, limit, (n_in, self.n_units)
        ).astype(np.float32)

        self.W = torch.tensor(
            W_np, requires_grad=True
        )

        self.b = torch.zeros(
            self.n_units, dtype=torch.float32,
            requires_grad=True
        )

        self._opt = optimizer

    def number_of_parameters(self):
        return self.W.numel() + self.b.numel()

    def parameters(self):
        return self.number_of_parameters()

    def forward_pass(self, X, training=True):
        self.layer_input = _to_tensor(X)

        self.layer_output = F.linear(
            self.layer_input,
            self.W.T,
            self.b
        )

        return self.layer_output

    def backward_pass(self, accum_grad):
        G = _to_tensor(accum_grad).to(self.layer_output)

        grad_W, grad_b = torch.autograd.grad(
            outputs=self.layer_output,
            inputs=(self.W, self.b),
            grad_outputs=G
        )

        # 先计算传给上一层的梯度
        grad_X = G @ self.W.detach().T

        if self.trainable:
            with torch.no_grad():
                new_W = self._opt.update(self.W, grad_W)
                new_b = self._opt.update(self.b, grad_b)

                if new_W is not None:
                    self.W.copy_(new_W)
                if new_b is not None:
                    self.b.copy_(new_b)

        return grad_X

    def output_shape(self):
        return (self.n_units,)
