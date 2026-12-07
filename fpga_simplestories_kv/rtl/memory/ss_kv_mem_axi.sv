// ss_kv_mem_axi: adapts the ss_kv_cache word-memory port to an AXI4 master (HBM on the U55C).
//
// * Read: each (addr, len) burst request becomes one AXI INCR burst
//         (ARADDR = base + 16*addr, ARLEN = len-1, ARSIZE = 16 B). The cache controller
//         guarantees len <= 256 beats... (MAXB) and that bursts never cross 4 KB, and it only
//         requests what its response FIFO can hold, so RREADY is tied high.
// * Write: each word write becomes a single-beat AXI write (AW + W with WSTRB); writes are
//         pipelined with up to 16 outstanding B responses.
// * 128-bit data. Wider HBM ports are adapted by the platform interconnect (SmartConnect).
module ss_kv_mem_axi #(
  parameter int AW      = 20,      // word address width
  parameter int AXI_AW  = 64
) (
  input  logic              clk,
  input  logic              rst,
  input  logic [AXI_AW-1:0] base,
  // word-memory side
  input  logic              mrq_valid,
  output logic              mrq_ready,
  input  logic [AW-1:0]     mrq_addr,
  input  logic [7:0]        mrq_len,
  output logic              mrs_valid,
  output logic [127:0]      mrs_data,
  input  logic              mw_valid,
  output logic              mw_ready,
  input  logic [AW-1:0]     mw_addr,
  input  logic [127:0]      mw_data,
  input  logic [15:0]       mw_strb,
  // AXI4 master
  output logic              m_axi_arvalid,
  input  logic              m_axi_arready,
  output logic [AXI_AW-1:0] m_axi_araddr,
  output logic [7:0]        m_axi_arlen,
  output logic [2:0]        m_axi_arsize,
  output logic [1:0]        m_axi_arburst,
  input  logic              m_axi_rvalid,
  output logic              m_axi_rready,
  input  logic [127:0]      m_axi_rdata,
  input  logic              m_axi_rlast,
  input  logic [1:0]        m_axi_rresp,
  output logic              m_axi_awvalid,
  input  logic              m_axi_awready,
  output logic [AXI_AW-1:0] m_axi_awaddr,
  output logic [7:0]        m_axi_awlen,
  output logic [2:0]        m_axi_awsize,
  output logic [1:0]        m_axi_awburst,
  output logic              m_axi_wvalid,
  input  logic              m_axi_wready,
  output logic [127:0]      m_axi_wdata,
  output logic [15:0]       m_axi_wstrb,
  output logic              m_axi_wlast,
  input  logic              m_axi_bvalid,
  output logic              m_axi_bready,
  input  logic [1:0]        m_axi_bresp
);
  // ---------------- read ----------------
  assign m_axi_arvalid = mrq_valid;
  assign mrq_ready     = m_axi_arready;
  assign m_axi_araddr  = base + {{(AXI_AW-AW-4){1'b0}}, mrq_addr, 4'd0};
  assign m_axi_arlen   = mrq_len - 8'd1;
  assign m_axi_arsize  = 3'd4;
  assign m_axi_arburst = 2'b01;
  assign m_axi_rready  = 1'b1;
  assign mrs_valid     = m_axi_rvalid;
  assign mrs_data      = m_axi_rdata;

  // ---------------- write ----------------
  logic aw_done, w_done;
  logic [4:0] b_out;                        // outstanding B responses
  logic can_issue;
  assign can_issue     = mw_valid && (b_out < 5'd16);
  assign m_axi_awvalid = can_issue && !aw_done;
  assign m_axi_wvalid  = can_issue && !w_done;
  assign m_axi_awaddr  = base + {{(AXI_AW-AW-4){1'b0}}, mw_addr, 4'd0};
  assign m_axi_awlen   = 8'd0;
  assign m_axi_awsize  = 3'd4;
  assign m_axi_awburst = 2'b01;
  assign m_axi_wdata   = mw_data;
  assign m_axi_wstrb   = mw_strb;
  assign m_axi_wlast   = 1'b1;
  assign m_axi_bready  = 1'b1;
  logic aw_fire, w_fire;
  assign aw_fire  = m_axi_awvalid && m_axi_awready;
  assign w_fire   = m_axi_wvalid && m_axi_wready;
  assign mw_ready = can_issue && (aw_done || aw_fire) && (w_done || w_fire);
  always_ff @(posedge clk) begin
    if (rst) begin
      aw_done <= 1'b0; w_done <= 1'b0; b_out <= '0;
    end else begin
      if (mw_ready) begin aw_done <= 1'b0; w_done <= 1'b0; end
      else begin
        if (aw_fire) aw_done <= 1'b1;
        if (w_fire)  w_done  <= 1'b1;
      end
      b_out <= b_out + (mw_ready ? 5'd1 : 5'd0) - (m_axi_bvalid ? 5'd1 : 5'd0);
    end
  end
endmodule
