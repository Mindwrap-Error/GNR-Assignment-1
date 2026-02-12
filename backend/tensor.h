#ifndef TENSOR_H
#define TENSOR_H

#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

class Tensor {
public:
  std::vector<float> data;
  std::vector<int> shape;

  Tensor();
  Tensor(const std::vector<float> &data, const std::vector<int> &shape);
  Tensor(const std::vector<int> &shape); // Initialize with zeros

  // Element-wise operations
  Tensor add(const Tensor &other) const;
  Tensor sub(const Tensor &other) const;
  Tensor mul(const Tensor &other) const;
  Tensor div(const Tensor &other) const;

  // Matrix multiplication
  Tensor matmul(const Tensor &other) const;

  // Convolution 2D
  Tensor conv2d(const Tensor &kernel, int stride = 1, int padding = 0) const;

  // Max Pool 2D
  Tensor max_pool2d(int kernel_size, int stride = 1, int padding = 0) const;

  // Activation
  Tensor relu() const;
  Tensor relu_backward(const Tensor &grad_output) const;

  // Backward helpers
  Tensor transpose() const; // 2D transpose
  Tensor conv2d_backward_input(const Tensor &grad_output, const Tensor &kernel,
                               int stride = 1, int padding = 0) const;
  Tensor conv2d_backward_weight(const Tensor &grad_output, const Tensor &input,
                                int stride = 1, int padding = 0) const;
  Tensor max_pool2d_backward(const Tensor &grad_output, int kernel_size,
                             int stride = 1, int padding = 0) const;

  // Utilities
  Tensor flatten() const;
  Tensor reshape(const std::vector<int> &new_shape) const;
  int size() const;
  Tensor sum_axis0() const;

  // For debugging
  void print() const;
};

#endif // TENSOR_H
