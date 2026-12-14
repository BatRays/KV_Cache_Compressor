# Build the XRT host application (Linux, XRT installed and sourced: source /opt/xilinx/xrt/setup.sh).
XILINX_XRT ?= /opt/xilinx/xrt
CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra
ss_host: host.cpp
	$(CXX) $(CXXFLAGS) -I$(XILINX_XRT)/include -o $@ $< -L$(XILINX_XRT)/lib -lxrt_coreutil -pthread
clean:
	rm -f ss_host
.PHONY: clean
