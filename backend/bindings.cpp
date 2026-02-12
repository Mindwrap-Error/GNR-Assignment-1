#include "tensor.h"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(backend, m) {
  py::class_<Tensor>(m, "Tensor")
      .def(py::init<std::vector<float>, std::vector<int>>())
      .def(py::init<std::vector<int>>())
      .def_readwrite("data", &Tensor::data)
      .def_readwrite("shape", &Tensor::shape)
      .def("add", &Tensor::add)
      .def("sub", &Tensor::sub)
      .def("mul", &Tensor::mul)
      .def("div", &Tensor::div)
      .def("matmul", &Tensor::matmul)
      .def("conv2d", &Tensor::conv2d)
      .def("max_pool2d", &Tensor::max_pool2d)
      .def("relu", &Tensor::relu)
      .def("reshape", &Tensor::reshape)
      .def("flatten", &Tensor::flatten)
      .def("print", &Tensor::print)
      .def("transpose", &Tensor::transpose)
      .def("relu_backward", &Tensor::relu_backward)
      .def("conv2d_backward_input", &Tensor::conv2d_backward_input)
      .def("conv2d_backward_weight", &Tensor::conv2d_backward_weight)
      .def("max_pool2d_backward", &Tensor::max_pool2d_backward)
      .def("size", &Tensor::size)
      .def("sum_axis0", &Tensor::sum_axis0);
}
