#include "tensor.h"
#include <algorithm>

Tensor::Tensor() {}

Tensor::Tensor(const std::vector<float> &data, const std::vector<int> &shape)
    : data(data), shape(shape) {
  int total_size = 1;
  for (int s : shape)
    total_size *= s;
  if (data.size() != (size_t)total_size) {
    throw std::invalid_argument("Data size does not match shape");
  }
}

Tensor::Tensor(const std::vector<int> &shape) : shape(shape) {
  int total_size = 1;
  for (int s : shape)
    total_size *= s;
  data.resize(total_size, 0.0f);
}

int Tensor::size() const { return data.size(); }

Tensor Tensor::add(const Tensor &other) const {
  if (shape == other.shape) {
    Tensor result(shape);
    for (size_t i = 0; i < data.size(); ++i) {
      result.data[i] = data[i] + other.data[i];
    }
    return result;
  } else if (shape.size() == 2 && other.shape.size() == 2 &&
             other.shape[0] == 1 && shape[1] == other.shape[1]) {
    // Broadcasting (B, N) + (1, N)
    Tensor result(shape);
    int B = shape[0];
    int N = shape[1];
    for (int i = 0; i < B; ++i) {
      for (int j = 0; j < N; ++j) {
        result.data[i * N + j] = data[i * N + j] + other.data[j];
      }
    }
    return result;
  } else {
    throw std::invalid_argument(
        "Shape mismatch in add (broadcasting only supported for (B,N)+(1,N))");
  }
}

Tensor Tensor::sub(const Tensor &other) const {
  if (shape != other.shape)
    throw std::invalid_argument("Shape mismatch in sub");
  Tensor result(shape);
  for (size_t i = 0; i < data.size(); ++i) {
    result.data[i] = data[i] - other.data[i];
  }
  return result;
}

Tensor Tensor::mul(const Tensor &other) const {
  if (shape != other.shape)
    throw std::invalid_argument("Shape mismatch in mul");
  Tensor result(shape);
  for (size_t i = 0; i < data.size(); ++i) {
    result.data[i] = data[i] * other.data[i];
  }
  return result;
}

Tensor Tensor::div(const Tensor &other) const {
  if (shape != other.shape)
    throw std::invalid_argument("Shape mismatch in div");
  Tensor result(shape);
  for (size_t i = 0; i < data.size(); ++i) {
    result.data[i] = data[i] / other.data[i];
  }
  return result;
}

Tensor Tensor::matmul(const Tensor &other) const {
  // Assuming 2D matrices for simplicity for now, or broadcasting appropriately
  if (shape.size() != 2 || other.shape.size() != 2)
    throw std::invalid_argument("Matmul only supports 2D tensors for now");
  if (shape[1] != other.shape[0])
    throw std::invalid_argument("Incompatible dimensions for matmul");

  int M = shape[0];
  int K = shape[1];
  int N = other.shape[1];

  Tensor result({M, N});

  for (int i = 0; i < M; ++i) {
    for (int j = 0; j < N; ++j) {
      float sum = 0;
      for (int k = 0; k < K; ++k) {
        sum += data[i * K + k] * other.data[k * N + j];
      }
      result.data[i * N + j] = sum;
    }
  }
  return result;
}

Tensor Tensor::conv2d(const Tensor &kernel, int stride, int padding) const {
  // Basic implementation of conv2d. Very slow but correct.
  // Input shape: (Batch, InChannels, Height, Width)
  // Kernel shape: (OutChannels, InChannels, KernelHeight, KernelWidth)

  if (shape.size() != 4 || kernel.shape.size() != 4)
    throw std::invalid_argument("Conv2d expects 4D input and kernel");
  if (shape[1] != kernel.shape[1])
    throw std::invalid_argument(
        "Input channels must match kernel input channels");

  int B = shape[0];
  int C_in = shape[1];
  int H_in = shape[2];
  int W_in = shape[3];

  int C_out = kernel.shape[0];
  int KH = kernel.shape[2];
  int KW = kernel.shape[3];

  int H_out = (H_in + 2 * padding - KH) / stride + 1;
  int W_out = (W_in + 2 * padding - KW) / stride + 1;

  Tensor result({B, C_out, H_out, W_out});

  // Loop galore
  for (int b = 0; b < B; ++b) {
    for (int cout = 0; cout < C_out; ++cout) {
      for (int h = 0; h < H_out; ++h) {
        for (int w = 0; w < W_out; ++w) {
          float sum = 0;
          for (int cin = 0; cin < C_in; ++cin) {
            for (int kh = 0; kh < KH; ++kh) {
              for (int kw = 0; kw < KW; ++kw) {
                int h_in_idx = h * stride + kh - padding;
                int w_in_idx = w * stride + kw - padding;

                if (h_in_idx >= 0 && h_in_idx < H_in && w_in_idx >= 0 &&
                    w_in_idx < W_in) {
                  float val = data[((b * C_in + cin) * H_in + h_in_idx) * W_in +
                                   w_in_idx];
                  float k_val =
                      kernel.data[((cout * C_in + cin) * KH + kh) * KW + kw];
                  sum += val * k_val;
                }
              }
            }
          }
          result.data[((b * C_out + cout) * H_out + h) * W_out + w] = sum;
        }
      }
    }
  }
  return result;
}

Tensor Tensor::max_pool2d(int kernel_size, int stride, int padding) const {
  if (shape.size() != 4)
    throw std::invalid_argument("MaxPool2d expects 4D input");

  int B = shape[0];
  int C = shape[1];
  int H_in = shape[2];
  int W_in = shape[3];

  int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
  int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;

  Tensor result({B, C, H_out, W_out});

  for (int b = 0; b < B; ++b) {
    for (int c = 0; c < C; ++c) {
      for (int h = 0; h < H_out; ++h) {
        for (int w = 0; w < W_out; ++w) {
          float max_val = -1e9; // Should really be min float
          bool found = false;
          for (int kh = 0; kh < kernel_size; ++kh) {
            for (int kw = 0; kw < kernel_size; ++kw) {
              int h_in_idx = h * stride + kh - padding;
              int w_in_idx = w * stride + kw - padding;

              if (h_in_idx >= 0 && h_in_idx < H_in && w_in_idx >= 0 &&
                  w_in_idx < W_in) {
                float val =
                    data[((b * C + c) * H_in + h_in_idx) * W_in + w_in_idx];
                if (val > max_val)
                  max_val = val;
                found = true;
              }
            }
          }
          if (!found)
            max_val = 0; // Padding area
          result.data[((b * C + c) * H_out + h) * W_out + w] = max_val;
        }
      }
    }
  }
  return result;
}

Tensor Tensor::relu() const {
  Tensor result(shape);
  for (size_t i = 0; i < data.size(); ++i) {
    result.data[i] = std::max(0.0f, data[i]);
  }
  return result;
}

Tensor Tensor::reshape(const std::vector<int> &new_shape) const {
  int new_total = 1;
  for (int s : new_shape)
    new_total *= s;
  if (new_total != size())
    throw std::invalid_argument("Reshape total size mismatch");
  return Tensor(data, new_shape);
}

Tensor Tensor::flatten() const { return reshape({(int)data.size()}); }

void Tensor::print() const {
  std::cout << "Tensor shape: [";
  for (size_t i = 0; i < shape.size(); ++i)
    std::cout << shape[i] << (i < shape.size() - 1 ? ", " : "");
  std::cout << "]" << std::endl;
}

Tensor Tensor::transpose() const {
  if (shape.size() != 2)
    throw std::invalid_argument("Transpose only supports 2D tensors");
  int M = shape[0];
  int N = shape[1];
  Tensor result({N, M});
  for (int i = 0; i < M; ++i) {
    for (int j = 0; j < N; ++j) {
      result.data[j * M + i] = data[i * N + j];
    }
  }
  return result;
}

Tensor Tensor::relu_backward(const Tensor &grad_output) const {
  if (shape != grad_output.shape)
    throw std::invalid_argument("Shape mismatch in relu_backward");
  Tensor result(shape);
  for (size_t i = 0; i < data.size(); ++i) {
    result.data[i] = (data[i] > 0) ? grad_output.data[i] : 0.0f;
  }
  return result;
}

Tensor Tensor::conv2d_backward_input(const Tensor &grad_output,
                                     const Tensor &kernel, int stride,
                                     int padding) const {
  // this is INPUT tensor
  int B = shape[0];
  int C_in = shape[1];
  int H_in = shape[2];
  int W_in = shape[3];

  int C_out = kernel.shape[0];
  int KH = kernel.shape[2];
  int KW = kernel.shape[3];

  int H_out = grad_output.shape[2];
  int W_out = grad_output.shape[3];

  Tensor grad_input({B, C_in, H_in, W_in}); // initialized to 0

  for (int b = 0; b < B; ++b) {
    for (int cout = 0; cout < C_out; ++cout) {
      for (int h = 0; h < H_out; ++h) {
        for (int w = 0; w < W_out; ++w) {
          float grad_val =
              grad_output.data[((b * C_out + cout) * H_out + h) * W_out + w];
          for (int cin = 0; cin < C_in; ++cin) {
            for (int kh = 0; kh < KH; ++kh) {
              for (int kw = 0; kw < KW; ++kw) {
                int h_in_idx = h * stride + kh - padding;
                int w_in_idx = w * stride + kw - padding;
                if (h_in_idx >= 0 && h_in_idx < H_in && w_in_idx >= 0 &&
                    w_in_idx < W_in) {
                  float k_val =
                      kernel.data[((cout * C_in + cin) * KH + kh) * KW + kw];
                  grad_input.data[((b * C_in + cin) * H_in + h_in_idx) * W_in +
                                  w_in_idx] += grad_val * k_val;
                }
              }
            }
          }
        }
      }
    }
  }
  return grad_input;
}

Tensor Tensor::conv2d_backward_weight(const Tensor &grad_output,
                                      const Tensor &input, int stride,
                                      int padding) const {
  // this is KERNEL tensor
  int C_out = shape[0];
  int C_in = shape[1];
  int KH = shape[2];
  int KW = shape[3];

  int B = input.shape[0];
  int H_in = input.shape[2];
  int W_in = input.shape[3];

  int H_out = grad_output.shape[2];
  int W_out = grad_output.shape[3];

  Tensor grad_weight({C_out, C_in, KH, KW});

  for (int b = 0; b < B; ++b) {
    for (int cout = 0; cout < C_out; ++cout) {
      for (int h = 0; h < H_out; ++h) {
        for (int w = 0; w < W_out; ++w) {
          float grad_val =
              grad_output.data[((b * C_out + cout) * H_out + h) * W_out + w];
          for (int cin = 0; cin < C_in; ++cin) {
            for (int kh = 0; kh < KH; ++kh) {
              for (int kw = 0; kw < KW; ++kw) {
                int h_in_idx = h * stride + kh - padding;
                int w_in_idx = w * stride + kw - padding;
                if (h_in_idx >= 0 && h_in_idx < H_in && w_in_idx >= 0 &&
                    w_in_idx < W_in) {
                  float val =
                      input.data[((b * C_in + cin) * H_in + h_in_idx) * W_in +
                                 w_in_idx];
                  grad_weight.data[((cout * C_in + cin) * KH + kh) * KW + kw] +=
                      grad_val * val;
                }
              }
            }
          }
        }
      }
    }
  }
  return grad_weight;
}

Tensor Tensor::max_pool2d_backward(const Tensor &grad_output, int kernel_size,
                                   int stride, int padding) const {
  // this is INPUT tensor
  int B = shape[0];
  int C = shape[1];
  int H_in = shape[2];
  int W_in = shape[3];

  int H_out = grad_output.shape[2];
  int W_out = grad_output.shape[3];

  Tensor grad_input({B, C, H_in, W_in});

  for (int b = 0; b < B; ++b) {
    for (int c = 0; c < C; ++c) {
      for (int h = 0; h < H_out; ++h) {
        for (int w = 0; w < W_out; ++w) {
          float max_val = -1e9;
          int max_h_idx = -1;
          int max_w_idx = -1;

          for (int kh = 0; kh < kernel_size; ++kh) {
            for (int kw = 0; kw < kernel_size; ++kw) {
              int h_in_idx = h * stride + kh - padding;
              int w_in_idx = w * stride + kw - padding;
              if (h_in_idx >= 0 && h_in_idx < H_in && w_in_idx >= 0 &&
                  w_in_idx < W_in) {
                float val =
                    data[((b * C + c) * H_in + h_in_idx) * W_in + w_in_idx];
                if (val > max_val) {
                  max_val = val;
                  max_h_idx = h_in_idx;
                  max_w_idx = w_in_idx;
                }
              }
            }
          }
          if (max_h_idx != -1) {
            float grad =
                grad_output.data[((b * C + c) * H_out + h) * W_out + w];
            grad_input
                .data[((b * C + c) * H_in + max_h_idx) * W_in + max_w_idx] +=
                grad;
          }
        }
      }
    }
  }
  return grad_input;
}

Tensor Tensor::sum_axis0() const {
  if (shape.size() != 2)
    throw std::invalid_argument("sum_axis0 only supports 2D tensors");
  int B = shape[0];
  int N = shape[1];
  Tensor result({1, N}); // Keep as 2D (1, N) for bias

  for (int j = 0; j < N; ++j) {
    float sum = 0;
    for (int i = 0; i < B; ++i) {
      sum += data[i * N + j];
    }
    result.data[j] = sum;
  }
  return result;
}
