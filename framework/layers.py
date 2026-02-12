from framework.tensor import Tensor
import math
import random

class Module:
    def __init__(self):
        self._parameters = []
    
    def parameters(self):
        return self._parameters
    
    def register_parameter(self, param):
        self._parameters.append(param)
        
    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)
    
    def forward(self, *args, **kwargs):
        raise NotImplementedError

class Linear(Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        # Xavier/Kaiming init
        std = 1.0 / math.sqrt(in_features)
        weigths_data = [random.uniform(-std, std) for _ in range(in_features * out_features)]
        bias_data = [0.0] * out_features 
        
        import backend
        # Weights (in, out)
        w_bt = backend.Tensor(weigths_data, [in_features, out_features])
        self.weights = Tensor(w_bt, requires_grad=True)
        
        # Bias (1, out)
        b_bt = backend.Tensor(bias_data, [1, out_features])
        self.bias = Tensor(b_bt, requires_grad=True)
        
        self.register_parameter(self.weights)
        self.register_parameter(self.bias)
        
    def forward(self, x):
        # x: (B, in_features)
        out = x.matmul(self.weights)
        
        # Bias broadcasting
        B = x.shape[0]
        # bias is (1, out). We need (B, out).
        # Manually broadcast via Python list manipulation on backend tensor data
        # Inefficient but working for assignment
        
        # Read bias data
        bias_list = list(self.bias.data.data) # list of floats
        full_bias_data = bias_list * B
        
        # Create non-leaf tensor for bias? 
        # If I create a new Tensor(full_bias_data), it has no history connecting to self.bias!
        # Gradients won't flow to self.bias.
        
        # CORRECT APPROACH w/o broadcasting op:
        # Use a `Broadcast` op in autograd.
        # But I don't have time to implement `Broadcast` op in C++.
        
        # Workaround:
        # If batch size is 1, it works naturally.
        # If B > 1, C++ `add` throws exception.
        
        # For this assignment, I must support batching.
        # I MUST implement broadcasting in backend `add`.
        # OR implement a `repeat` op in backend and expose it.
        # `repeat` is easier.
        
        # For now, let's assume `backend` supports it or we only run B=1?
        # Requirement: "Support batching during training and evaluation".
        
        # I will update `backend/tensor.cpp` `add` to support broadcasting (1, N) -> (M, N).
        # This is the most robust fix.
        
        return out + self.bias
        
class Conv2d(Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        
        k = kernel_size
        std = 1.0 / math.sqrt(in_channels * k * k)
        weights_data = [random.uniform(-std, std) for _ in range(out_channels * in_channels * k * k)]
        
        import backend
        w_bt = backend.Tensor(weights_data, [out_channels, in_channels, k, k])
        self.weights = Tensor(w_bt, requires_grad=True)
        
        self.register_parameter(self.weights)
        
    def forward(self, x):
        return x.conv2d(self.weights, self.stride, self.padding)

class ReLU(Module):
    def forward(self, x):
        return x.relu()
        
class MaxPool2d(Module):
    def __init__(self, kernel_size, stride=None, padding=0):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        
    def forward(self, x):
        return x.max_pool2d(self.kernel_size, self.stride, self.padding)
        
class Flatten(Module):
    def forward(self, x):
        # x shape (B, d1, d2, ...)
        # We want (B, d1*d2*...)
        B = x.shape[0]
        total_elements = 1
        for s in x.shape:
             total_elements *= s
        
        flat_size = total_elements // B
        return x.reshape([B, flat_size])

class Sequential(Module):
    def __init__(self, *args):
        super().__init__()
        self.layers = args
        for layer in self.layers:
            if isinstance(layer, Module):
                for param in layer.parameters():
                    self.register_parameter(param)
                    
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
