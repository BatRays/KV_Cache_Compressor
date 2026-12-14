// Port list shared by ss_u55c_kernel and the Vitis kernel top modules (no include guard: included
// inside module headers).
  input  logic          ap_clk,
  input  logic          ap_rst_n,
  output logic          interrupt,
  // AXI4-Lite control
  input  logic          s_axi_control_awvalid, output logic s_axi_control_awready, input logic [11:0] s_axi_control_awaddr,
  input  logic          s_axi_control_wvalid,  output logic s_axi_control_wready,  input logic [31:0] s_axi_control_wdata,
  input  logic [3:0]    s_axi_control_wstrb,
  output logic          s_axi_control_bvalid,  input  logic s_axi_control_bready,  output logic [1:0] s_axi_control_bresp,
  input  logic          s_axi_control_arvalid, output logic s_axi_control_arready, input logic [11:0] s_axi_control_araddr,
  output logic          s_axi_control_rvalid,  input  logic s_axi_control_rready,  output logic [31:0] s_axi_control_rdata,
  output logic [1:0]    s_axi_control_rresp,
  // AXI4 gmem (256b)
  output logic          m_axi_gmem_awvalid, input logic m_axi_gmem_awready, output logic [63:0] m_axi_gmem_awaddr,
  output logic [7:0]    m_axi_gmem_awlen,   output logic [2:0] m_axi_gmem_awsize, output logic [1:0] m_axi_gmem_awburst,
  output logic          m_axi_gmem_wvalid,  input logic m_axi_gmem_wready, output logic [255:0] m_axi_gmem_wdata,
  output logic [31:0]   m_axi_gmem_wstrb,   output logic m_axi_gmem_wlast,
  input  logic          m_axi_gmem_bvalid,  output logic m_axi_gmem_bready, input logic [1:0] m_axi_gmem_bresp,
  output logic          m_axi_gmem_arvalid, input logic m_axi_gmem_arready, output logic [63:0] m_axi_gmem_araddr,
  output logic [7:0]    m_axi_gmem_arlen,   output logic [2:0] m_axi_gmem_arsize, output logic [1:0] m_axi_gmem_arburst,
  input  logic          m_axi_gmem_rvalid,  output logic m_axi_gmem_rready, input logic [255:0] m_axi_gmem_rdata,
  input  logic          m_axi_gmem_rlast,   input logic [1:0] m_axi_gmem_rresp,
  // AXI4 kv (128b)
  output logic          m_axi_kv_awvalid, input logic m_axi_kv_awready, output logic [63:0] m_axi_kv_awaddr,
  output logic [7:0]    m_axi_kv_awlen,   output logic [2:0] m_axi_kv_awsize, output logic [1:0] m_axi_kv_awburst,
  output logic          m_axi_kv_wvalid,  input logic m_axi_kv_wready, output logic [127:0] m_axi_kv_wdata,
  output logic [15:0]   m_axi_kv_wstrb,   output logic m_axi_kv_wlast,
  input  logic          m_axi_kv_bvalid,  output logic m_axi_kv_bready, input logic [1:0] m_axi_kv_bresp,
  output logic          m_axi_kv_arvalid, input logic m_axi_kv_arready, output logic [63:0] m_axi_kv_araddr,
  output logic [7:0]    m_axi_kv_arlen,   output logic [2:0] m_axi_kv_arsize, output logic [1:0] m_axi_kv_arburst,
  input  logic          m_axi_kv_rvalid,  output logic m_axi_kv_rready, input logic [127:0] m_axi_kv_rdata,
  input  logic          m_axi_kv_rlast,   input logic [1:0] m_axi_kv_rresp
