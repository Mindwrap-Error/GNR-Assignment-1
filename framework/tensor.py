import backend
import uuid

class Tensor:
    def __init__(self, data, requires_grad=False, _op=None, _children=()):
        if isinstance(data, backend.Tensor):
            self.data = data
        elif isinstance(data, list):
             # Recursively determine shape (assuming uniform shape for now or just 1D/2D basic tests)
             # For a robust implementation, we'd need a recursive shape checker.
             # Simplification: Flatten list and get shape.
             shape = []
             temp = data
             while isinstance(temp, list):
                 shape.append(len(temp))
                 if len(temp) > 0:
                     temp = temp[0]
                 else:
                     break
             
             flat_data = []
             def flatten(l):
                 for item in l:
                     if isinstance(item, list):
                         flatten(item)
                     else:
                         flat_data.append(float(item))
             flatten(data)
             
             self.data = backend.Tensor(flat_data, shape)
        else:
            raise ValueError(f"Unsupported data type: {type(data)}")

        self.grad = None
        self.requires_grad = requires_grad
        self._op = _op
        self._prev = set(_children)
        self._backward = lambda: None
        self.id = uuid.uuid4()

    @property
    def shape(self):
        return self.data.shape

    def __repr__(self):
        return f"Tensor(shape={self.shape}, requires_grad={self.requires_grad})"

    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other) # simplistic casting of scalar not fully supported yet in C++ constructor
        out = Tensor(self.data.add(other.data), _children=(self, other), _op='+')

        def _backward():
            if self.requires_grad:
                if self.grad is None: self.grad = backend.Tensor([0.0]*self.data.size(), self.shape)
                # If self was broadcasted? (Assuming only (B,N) + (1,N) supported)
                # If self is (1,N) and out is (B,N), we need to sum.
                grad = out.grad
                if self.shape[0] == 1 and out.shape[0] > 1:
                     grad = grad.sum_axis0()
                self.grad = self.grad.add(grad) 
                
            if other.requires_grad:
                if other.grad is None: other.grad = backend.Tensor([0.0]*other.data.size(), other.data.shape)
                grad = out.grad
                if other.shape[0] == 1 and out.shape[0] > 1:
                     grad = grad.sum_axis0()
                other.grad = other.grad.add(grad)
        out._backward = _backward
        out.requires_grad = self.requires_grad or other.requires_grad
        return out

    def __sub__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data.sub(other.data), _children=(self, other), _op='-')

        def _backward():
            if self.requires_grad:
                if self.grad is None: self.grad = backend.Tensor([0.0]*self.data.size(), self.shape)
                self.grad = self.grad.add(out.grad)
            if other.requires_grad:
                if other.grad is None: other.grad = backend.Tensor([0.0]*other.data.size(), other.data.shape)
                # Gradient for subtraction is -1 * grad
                # We need a mul scalar or something similar. 
                # Currently C++ mul is element-wise tensor.
                # Hack: create -1 tensor.
                neg_one = backend.Tensor([-1.0]*out.grad.size(), out.grad.shape)
                grad_neg = out.grad.mul(neg_one)
                other.grad = other.grad.add(grad_neg)
        out._backward = _backward
        out.requires_grad = self.requires_grad or other.requires_grad
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data.mul(other.data), _children=(self, other), _op='*')

        def _backward():
            if self.requires_grad:
                if self.grad is None: self.grad = backend.Tensor([0.0]*self.data.size(), self.shape)
                # grad = grad_out * other
                self.grad = self.grad.add(out.grad.mul(other.data))
            if other.requires_grad:
                if other.grad is None: other.grad = backend.Tensor([0.0]*other.data.size(), other.data.shape)
                # grad = grad_out * self
                other.grad = other.grad.add(out.grad.mul(self.data))
        out._backward = _backward
        out.requires_grad = self.requires_grad or other.requires_grad
        return out

    def matmul(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        out = Tensor(self.data.matmul(other.data), _children=(self, other), _op='matmul')

        def _backward():
            if self.requires_grad:
                if self.grad is None: self.grad = backend.Tensor([0.0]*self.data.size(), self.shape)
                # dL/dA = dL/dC * B^T
                grad = out.grad.matmul(other.data.transpose())
                self.grad = self.grad.add(grad)
            if other.requires_grad:
                if other.grad is None: other.grad = backend.Tensor([0.0]*other.data.size(), other.data.shape)
                # dL/dB = A^T * dL/dC
                grad = self.data.transpose().matmul(out.grad)
                other.grad = other.grad.add(grad)
        out._backward = _backward
        out.requires_grad = self.requires_grad or other.requires_grad
        return out

    def relu(self):
        out = Tensor(self.data.relu(), _children=(self,), _op='relu')

        def _backward():
            if self.requires_grad:
                if self.grad is None: self.grad = backend.Tensor([0.0]*self.data.size(), self.shape)
                grad = self.data.relu_backward(out.grad)
                self.grad = self.grad.add(grad)
        out._backward = _backward
        out.requires_grad = self.requires_grad
        return out
        
    def conv2d(self, kernel, stride=1, padding=0):
        # self is input (B, Cin, H, W)
        # kernel is weights (Cout, Cin, KH, KW)
        kernel = kernel if isinstance(kernel, Tensor) else Tensor(kernel)
        out = Tensor(self.data.conv2d(kernel.data, stride, padding), _children=(self, kernel), _op='conv2d')
        
        def _backward():
            if self.requires_grad:
                if self.grad is None: self.grad = backend.Tensor([0.0]*self.data.size(), self.shape)
                # dL/dInput
                grad = self.data.conv2d_backward_input(out.grad, kernel.data, stride, padding)
                self.grad = self.grad.add(grad)
            if kernel.requires_grad:
                if kernel.grad is None: kernel.grad = backend.Tensor([0.0]*kernel.data.size(), kernel.data.shape)
                # dL/dFilter
                grad = kernel.data.conv2d_backward_weight(out.grad, self.data, stride, padding)
                kernel.grad = kernel.grad.add(grad)
        out._backward = _backward
        out.requires_grad = self.requires_grad or kernel.requires_grad
        return out

    def max_pool2d(self, kernel_size, stride=None, padding=0):
        if stride is None: stride = kernel_size
        out = Tensor(self.data.max_pool2d(kernel_size, stride, padding), _children=(self,), _op='max_pool2d')
        
        def _backward():
            if self.requires_grad:
                if self.grad is None: self.grad = backend.Tensor([0.0]*self.data.size(), self.shape)
                grad = self.data.max_pool2d_backward(out.grad, kernel_size, stride, padding)
                self.grad = self.grad.add(grad)
        out._backward = _backward
        out.requires_grad = self.requires_grad
        return out

    def flatten(self):
        out = Tensor(self.data.flatten(), _children=(self,), _op='flatten')
        def _backward():
            if self.requires_grad:
                if self.grad is None: self.grad = backend.Tensor([0.0]*self.data.size(), self.shape)
                self.grad = self.grad.add(out.grad.reshape(self.shape))
        out._backward = _backward
        out.requires_grad = self.requires_grad
        return out

    def reshape(self, shape):
        out = Tensor(self.data.reshape(shape), _children=(self,), _op='reshape')
        def _backward():
            if self.requires_grad:
                if self.grad is None: self.grad = backend.Tensor([0.0]*self.data.size(), self.shape)
                self.grad = self.grad.add(out.grad.reshape(self.shape))
        out._backward = _backward
        out.requires_grad = self.requires_grad
        return out

    def backward(self):
        if self.grad is None:
            # Initialize gradient with 1s
            self.grad = backend.Tensor([1.0]*self.data.size(), self.shape)

        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)

        for node in reversed(topo):
            node._backward()
