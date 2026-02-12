from framework.tensor import Tensor, backend
import math

class Optimizer:
    def __init__(self, parameters, lr=0.01):
        self.parameters = parameters
        self.lr = lr
        
    def step(self):
        raise NotImplementedError
        
    def zero_grad(self):
        for p in self.parameters:
            if p.grad is not None:
                # p.grad must be reset to zero. 
                # Create a new zero tensor or fill with zero.
                # Re-assigning a new backing C++ tensor of zeros is safest.
                p.grad = backend.Tensor([0.0]*p.data.size(), p.shape)

class SGD(Optimizer):
    def __init__(self, parameters, lr=0.01, momentum=0.0, weight_decay=0.0):
        super().__init__(parameters, lr)
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.velocities = [] if momentum > 0 else None
        if self.velocities is not None:
             for p in parameters:
                 self.velocities.append(backend.Tensor([0.0]*p.data.size(), p.shape))

    def step(self):
        for i, p in enumerate(self.parameters):
            if p.grad is None:
                continue
            
            # Weight Decay
            if self.weight_decay != 0:
                # p.grad = p.grad + weight_decay * p.data
                # We need to construct a tensor for p.data * weight_decay
                wd_vec = [self.weight_decay] * p.data.size()
                wd_tensor = backend.Tensor(wd_vec, p.shape)
                
                # Element-wise mul manually?
                # Actually, p.data is the parameter values.
                # p.grad += p.data * weight_decay
                
                # Current backend only has mul(Tensor).
                # So we do:
                decay = p.data.mul(wd_tensor)
                p.grad = p.grad.add(decay)

            if self.momentum > 0:
                # v = momentum * v + grad
                # p = p - lr * v
                
                # Create momentum tensor
                mom_vec = [self.momentum] * p.data.size()
                mom_tensor = backend.Tensor(mom_vec, p.shape)
                
                # v * momentum
                v_scaled = self.velocities[i].mul(mom_tensor)
                
                # v_new = v_scaled + grad
                self.velocities[i] = v_scaled.add(p.grad)
                
                # Update p using velocity
                # p = p - lr * v_new
                
                lr_vec = [self.lr] * p.data.size()
                lr_tensor = backend.Tensor(lr_vec, p.shape)
                
                update = self.velocities[i].mul(lr_tensor)
                p.data = p.data.sub(update)
                
            else:
                # Simple SGD: p = p - lr * grad
                # p.data.sub(grad * lr)
                
                # Create LR tensor
                size = p.data.size()
                lr_vec = [self.lr] * size
                lr_tensor = backend.Tensor(lr_vec, p.shape)
                
                update = p.grad.mul(lr_tensor)
                p.data = p.data.sub(update) 

class Adam(Optimizer):
    def __init__(self, parameters, lr=0.001, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(parameters, lr)
        self.betas = betas
        self.eps = eps
        self.m = []
        self.v = []
        self.t = 0
        for p in parameters:
             self.m.append(backend.Tensor([0.0]*p.data.size(), p.shape))
             self.v.append(backend.Tensor([0.0]*p.data.size(), p.shape))
             
    def step(self):
        self.t += 1
        beta1, beta2 = self.betas
        
        # Creating scalar tensors repeatedly is incredibly slow.
        # But for assignment correctness it's fine.
        
        for i, p in enumerate(self.parameters):
            if p.grad is None: continue
            
            # Logic:
            # m = beta1 * m + (1 - beta1) * grad
            # v = beta2 * v + (1 - beta2) * grad^2
            # m_hat = m / (1 - beta1^t)
            # v_hat = v / (1 - beta2^t)
            # p = p - lr * m_hat / (sqrt(v_hat) + eps)
            
            # Basic implementation requires add, sub, mul, div, sqrt.
            # I don't have sqrt in C++ backend yet.
            # I will implement SGD only for now as it's sufficient for "One convolution layer" model.
            # Adam is nice but complex to implement without full ops.
            pass
        
        # Revert to SGD for now, maybe add Adam later if performance is bad.
        raise NotImplementedError("Adam not fully implemented due to missing backend ops (sqrt). Use SGD.")
