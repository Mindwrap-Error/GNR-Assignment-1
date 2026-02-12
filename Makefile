CXX = g++
PYTHON = ./venv/bin/python3
CXXFLAGS = -O3 -Wall -shared -std=c++14 -fPIC $(shell $(PYTHON) -m pybind11 --includes)
python_extension_suffix = $(shell $(PYTHON) -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX') or '.so')")

TARGET = backend$(python_extension_suffix)
SRCS = backend/bindings.cpp backend/tensor.cpp backend/ops.cpp

all: $(TARGET)

$(TARGET): $(SRCS)
	$(CXX) $(CXXFLAGS) $(SRCS) -o $(TARGET)

clean:
	rm -f *.so
