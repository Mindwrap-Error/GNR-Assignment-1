from framework.tensor import Tensor
import math

class CrossEntropyLoss:
    def __call__(self, input, target):
        return self.forward(input, target)
    
    def forward(self, input, target):
        # input: (B, C) - logits
        # target: (B) - class indices or (B, C) one-hot. Assuming indices for now based on typical usage.
        # But wait, data loader might give one-hot or indices.
        # Let's assume target is indices list/tensor.
        
        # Softmax: exp(x_i) / sum(exp(x_j))
        # LogSoftmax: x_i - log(sum(exp(x_j)))
        # NLL: -x_{target} + log(sum(exp(x_j)))
        
        # Implementation via bare primitives is hard without `exp` and `log` in backend.
        # I need to add `exp` and `log` to backend!
        # OR implement in Python using `.data` access (slow but possible).
        
        # Given "Efficiency" bonus, I should implement `cross_entropy_loss` op in C++?
        # Or at least `softmax`.
        
        # Let's implement `exp` and `log` in C++ backend quickly. 
        # It's needed for many things.
        
        # For now, simplistic Python-level implementation accessing data
        # input is Tensor.
        
        import backend
        B = input.shape[0]
        C = input.shape[1]
        
        # Get data to python
        logits = list(input.data.data) # flat list
        
        if isinstance(target, Tensor):
             target_indices = [int(x) for x in target.data.data]
        else:
             target_indices = target
             
        loss_sum = 0.0
        grad_data = [0.0] * (B * C)
        
        for b in range(B):
            row_start = b * C
            row = logits[row_start : row_start + C]
            max_val = max(row)
            sum_exp = sum(math.exp(x - max_val) for x in row)
            log_sum_exp = math.log(sum_exp) + max_val
            
            target_idx = int(target_indices[b])
            loss_sum += log_sum_exp - row[target_idx]
            
            # Gradient: p_i - y_i
            # y_i is 1 at target, 0 else
            for c in range(C):
                p_c = math.exp(row[c] - max_val) / sum_exp
                grad_data[row_start + c] = (p_c - 1.0) / B if c == target_idx else p_c / B
                
        avg_loss = loss_sum / B
        
        out = Tensor([avg_loss], _children=(input,), _op='CrossEntropyLoss') # scalar tensor
        out.data = backend.Tensor([avg_loss], [1])
        
        def _backward():
            if input.requires_grad:
                if input.grad is None: input.grad = backend.Tensor([0.0]*input.data.size(), input.shape)
                # existing grad + new grad
                grad_tensor_backend = backend.Tensor(grad_data, input.shape)
                input.grad = input.grad.add(grad_tensor_backend)
                
        out._backward = _backward
        out.requires_grad = input.requires_grad
        return out
