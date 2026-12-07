// ss_kvbench_kernel: Vitis RTL kernel for the SYNTHETIC KV-cache / attention memory benchmark.
// ss_kvbench_top (synthetic xorshift K/V/q data, the model's real ss_kv_cache + ss_attention)
// with the KV cache in HBM through ss_kv_mem_axi. Results measure KV memory traffic and codec
// overhead only; they are NOT model token-generation measurements.
//
// Register map: 0x10/0x14 out_ptr, 0x18/0x1C kv_ptr (>= 2 MiB), 0x20 n_ctx (1..16384),
//               0x24 mode (0..6), 0x28 seed, 0x2C amps {amp_q[11:8], amp_v[7:4], amp_k[3:0]}
// Result buffer (32-byte beats, little-endian 32-bit words):
//   beat 0: magic 0x4B564247, n_ctx, mode, seed, c_fill lo, c_attn lo, c_kpass lo, c_vpass lo
//   beat 1: kv_words_rd, kv_rd_bursts, kv_words_wr, kv_bytes_wr                 (64-bit each)
//   beat 2: kv_logical_wr, kv_logical_rd, kv_rd_stall, kv_comp_cycles           (64-bit each)
//   beat 3: kv_append_cycles (64b), kv_phys_bytes, c_kernel, 0, 0, 0, 0
//   beats 4..7: o[0..63] (int16; o[head*32 + d])
module ss_kvbench_kernel #(
  parameter EXP_INIT = "exp2_lut.hex"
) (
  input  logic          ap_clk,
  input  logic          ap_rst_n,
  output logic          interrupt,
  input  logic          s_axi_control_awvalid, output logic s_axi_control_awready, input logic [11:0] s_axi_control_awaddr,
  input  logic          s_axi_control_wvalid,  output logic s_axi_control_wready,  input logic [31:0] s_axi_control_wdata,
  input  logic [3:0]    s_axi_control_wstrb,
  output logic          s_axi_control_bvalid,  input  logic s_axi_control_bready,  output logic [1:0] s_axi_control_bresp,
  input  logic          s_axi_control_arvalid, output logic s_axi_control_arready, input logic [11:0] s_axi_control_araddr,
  output logic          s_axi_control_rvalid,  input  logic s_axi_control_rready,  output logic [31:0] s_axi_control_rdata,
  output logic [1:0]    s_axi_control_rresp,
  output logic          m_axi_gmem_awvalid, input logic m_axi_gmem_awready, output logic [63:0] m_axi_gmem_awaddr,
  output logic [7:0]    m_axi_gmem_awlen,   output logic [2:0] m_axi_gmem_awsize, output logic [1:0] m_axi_gmem_awburst,
  output logic          m_axi_gmem_wvalid,  input logic m_axi_gmem_wready, output logic [255:0] m_axi_gmem_wdata,
  output logic [31:0]   m_axi_gmem_wstrb,   output logic m_axi_gmem_wlast,
  input  logic          m_axi_gmem_bvalid,  output logic m_axi_gmem_bready, input logic [1:0] m_axi_gmem_bresp,
  output logic          m_axi_gmem_arvalid, input logic m_axi_gmem_arready, output logic [63:0] m_axi_gmem_araddr,
  output logic [7:0]    m_axi_gmem_arlen,   output logic [2:0] m_axi_gmem_arsize, output logic [1:0] m_axi_gmem_arburst,
  input  logic          m_axi_gmem_rvalid,  output logic m_axi_gmem_rready, input logic [255:0] m_axi_gmem_rdata,
  input  logic          m_axi_gmem_rlast,   input logic [1:0] m_axi_gmem_rresp,
  output logic          m_axi_kv_awvalid, input logic m_axi_kv_awready, output logic [63:0] m_axi_kv_awaddr,
  output logic [7:0]    m_axi_kv_awlen,   output logic [2:0] m_axi_kv_awsize, output logic [1:0] m_axi_kv_awburst,
  output logic          m_axi_kv_wvalid,  input logic m_axi_kv_wready, output logic [127:0] m_axi_kv_wdata,
  output logic [15:0]   m_axi_kv_wstrb,   output logic m_axi_kv_wlast,
  input  logic          m_axi_kv_bvalid,  output logic m_axi_kv_bready, input logic [1:0] m_axi_kv_bresp,
  output logic          m_axi_kv_arvalid, input logic m_axi_kv_arready, output logic [63:0] m_axi_kv_araddr,
  output logic [7:0]    m_axi_kv_arlen,   output logic [2:0] m_axi_kv_arsize, output logic [1:0] m_axi_kv_arburst,
  input  logic          m_axi_kv_rvalid,  output logic m_axi_kv_rready, input logic [127:0] m_axi_kv_rdata,
  input  logic          m_axi_kv_rlast,   input logic [1:0] m_axi_kv_rresp
);
  localparam int CTX = 16384, AW = 20;
  logic rst;
  always_ff @(posedge ap_clk) rst <= !ap_rst_n;

  logic ap_start, ap_ready, ap_done, ap_idle;
  logic [8*32-1:0] args;
  ss_axil_ctrl #(.NARGS(8)) u_ctrl (
    .clk(ap_clk), .rst(rst),
    .awvalid(s_axi_control_awvalid), .awready(s_axi_control_awready), .awaddr(s_axi_control_awaddr),
    .wvalid(s_axi_control_wvalid), .wready(s_axi_control_wready), .wdata(s_axi_control_wdata), .wstrb(s_axi_control_wstrb),
    .bvalid(s_axi_control_bvalid), .bready(s_axi_control_bready), .bresp(s_axi_control_bresp),
    .arvalid(s_axi_control_arvalid), .arready(s_axi_control_arready), .araddr(s_axi_control_araddr),
    .rvalid(s_axi_control_rvalid), .rready(s_axi_control_rready), .rdata(s_axi_control_rdata), .rresp(s_axi_control_rresp),
    .ap_start(ap_start), .ap_ready(ap_ready), .ap_done(ap_done), .ap_idle(ap_idle), .args(args), .interrupt(interrupt));
  logic [63:0] a_out, a_kv; logic [31:0] a_n, a_mode, a_seed, a_amp;

  // results are only written (no gmem reads)
  assign m_axi_gmem_arvalid = 1'b0; assign m_axi_gmem_araddr = '0; assign m_axi_gmem_arlen = '0;
  assign m_axi_gmem_arsize = 3'd5; assign m_axi_gmem_arburst = 2'b01; assign m_axi_gmem_rready = 1'b1;
  logic wr_valid, wr_ready, wr_idle; logic [63:0] wr_addr; logic [255:0] wr_data;
  ss_axi_wr_engine u_wr (.clk(ap_clk), .rst(rst), .i_valid(wr_valid), .i_ready(wr_ready), .i_addr(wr_addr), .i_data(wr_data),
    .idle(wr_idle), .awvalid(m_axi_gmem_awvalid), .awready(m_axi_gmem_awready), .awaddr(m_axi_gmem_awaddr),
    .awlen(m_axi_gmem_awlen), .awsize(m_axi_gmem_awsize), .awburst(m_axi_gmem_awburst), .wvalid(m_axi_gmem_wvalid),
    .wready(m_axi_gmem_wready), .wdata(m_axi_gmem_wdata), .wstrb(m_axi_gmem_wstrb), .wlast(m_axi_gmem_wlast),
    .bvalid(m_axi_gmem_bvalid), .bready(m_axi_gmem_bready));

  logic b_rst, b_start, b_busy, b_done; logic [5:0] o_idx; logic [15:0] o_val;
  logic [63:0] c_fill, c_attn, c_kpass, c_vpass, kv_words_rd, kv_rd_bursts, kv_words_wr, kv_bytes_wr, kv_logical_wr,
               kv_logical_rd, kv_rd_stall, kv_comp_cycles, kv_append_cycles;
  logic [AW+5:0] kv_phys_bytes;
  logic mrq_valid, mrq_ready, mrs_valid, mw_valid, mw_ready; logic [AW-1:0] mrq_addr, mw_addr; logic [7:0] mrq_len;
  logic [127:0] mrs_data, mw_data; logic [15:0] mw_strb;
  ss_kvbench_top #(.CTX(CTX), .AW(AW), .FD(128), .MAXB(16), .EXP_INIT(EXP_INIT)) u_bench (
    .clk(ap_clk), .rst(b_rst), .start(b_start), .mode(a_mode[2:0]), .n_ctx(a_n[$clog2(CTX):0]), .seed(a_seed),
    .amp_k(a_amp[3:0]), .amp_v(a_amp[7:4]), .amp_q(a_amp[11:8]), .busy(b_busy), .done(b_done),
    .o_idx(o_idx), .o_val(o_val), .c_fill(c_fill), .c_attn(c_attn), .c_kpass(c_kpass), .c_vpass(c_vpass),
    .kv_words_rd(kv_words_rd), .kv_rd_bursts(kv_rd_bursts), .kv_words_wr(kv_words_wr), .kv_bytes_wr(kv_bytes_wr),
    .kv_logical_wr(kv_logical_wr), .kv_logical_rd(kv_logical_rd), .kv_rd_stall(kv_rd_stall),
    .kv_comp_cycles(kv_comp_cycles), .kv_append_cycles(kv_append_cycles), .kv_phys_bytes(kv_phys_bytes),
    .mrq_valid(mrq_valid), .mrq_ready(mrq_ready), .mrq_addr(mrq_addr), .mrq_len(mrq_len),
    .mrs_valid(mrs_valid), .mrs_data(mrs_data), .mw_valid(mw_valid), .mw_ready(mw_ready), .mw_addr(mw_addr),
    .mw_data(mw_data), .mw_strb(mw_strb));
  ss_kv_mem_axi #(.AW(AW), .AXI_AW(64)) u_kvaxi (
    .clk(ap_clk), .rst(b_rst), .base(a_kv),
    .mrq_valid(mrq_valid), .mrq_ready(mrq_ready), .mrq_addr(mrq_addr), .mrq_len(mrq_len),
    .mrs_valid(mrs_valid), .mrs_data(mrs_data),
    .mw_valid(mw_valid), .mw_ready(mw_ready), .mw_addr(mw_addr), .mw_data(mw_data), .mw_strb(mw_strb),
    .m_axi_arvalid(m_axi_kv_arvalid), .m_axi_arready(m_axi_kv_arready), .m_axi_araddr(m_axi_kv_araddr),
    .m_axi_arlen(m_axi_kv_arlen), .m_axi_arsize(m_axi_kv_arsize), .m_axi_arburst(m_axi_kv_arburst),
    .m_axi_rvalid(m_axi_kv_rvalid), .m_axi_rready(m_axi_kv_rready), .m_axi_rdata(m_axi_kv_rdata),
    .m_axi_rlast(m_axi_kv_rlast), .m_axi_rresp(m_axi_kv_rresp),
    .m_axi_awvalid(m_axi_kv_awvalid), .m_axi_awready(m_axi_kv_awready), .m_axi_awaddr(m_axi_kv_awaddr),
    .m_axi_awlen(m_axi_kv_awlen), .m_axi_awsize(m_axi_kv_awsize), .m_axi_awburst(m_axi_kv_awburst),
    .m_axi_wvalid(m_axi_kv_wvalid), .m_axi_wready(m_axi_kv_wready), .m_axi_wdata(m_axi_kv_wdata),
    .m_axi_wstrb(m_axi_kv_wstrb), .m_axi_wlast(m_axi_kv_wlast),
    .m_axi_bvalid(m_axi_kv_bvalid), .m_axi_bready(m_axi_kv_bready), .m_axi_bresp(m_axi_kv_bresp));

  localparam logic [2:0] B_IDLE = 0, B_RST = 1, B_RUN = 2, B_WAIT = 3, B_OUT = 4, B_FLUSH = 5, B_DONE = 6;
  logic [2:0] bs, rc, beat;
  logic [4:0] oj;                    // o element within beat (16 per beat), read with latency 0 (async array)
  logic [31:0] c_kernel;
  logic [255:0] obuf;
  assign ap_idle = (bs == B_IDLE);
  assign ap_ready = (bs == B_IDLE) && ap_start;
  assign b_rst = rst || (bs == B_RST);
  assign o_idx = {beat[1:0], oj[3:0]};                // beats 4..7: o[(beat-4)*16 + oj]
  always @* begin
    case (beat)
      3'd0: obuf = {c_vpass[31:0], c_kpass[31:0], c_attn[31:0], c_fill[31:0], a_seed, a_mode, a_n, 32'h4B564247};
      3'd1: obuf = {kv_bytes_wr, kv_words_wr, kv_rd_bursts, kv_words_rd};
      3'd2: obuf = {kv_comp_cycles, kv_rd_stall, kv_logical_rd, kv_logical_wr};
      3'd3: obuf = {128'd0, c_kernel, 32'(kv_phys_bytes), kv_append_cycles};
      default: obuf = '0;                // filled from o_mem below
    endcase
  end
  logic [255:0] obeat;
  always_ff @(posedge ap_clk) begin
    b_start <= 1'b0; ap_done <= 1'b0;
    if (rst) begin bs <= B_IDLE; wr_valid <= 1'b0; c_kernel <= '0; end
    else begin
      if (bs != B_IDLE && bs != B_DONE) c_kernel <= c_kernel + 1;
      case (bs)
        B_IDLE: if (ap_start) begin
          a_out <= args[0 +: 64]; a_kv <= args[64 +: 64]; a_n <= args[128 +: 32]; a_mode <= args[160 +: 32];
          a_seed <= args[192 +: 32]; a_amp <= args[224 +: 32]; rc <= '0; c_kernel <= '0; bs <= B_RST;
        end
        B_RST: begin rc <= rc + 1'b1; if (rc == 3'd3) bs <= B_RUN; end
        B_RUN: begin b_start <= 1'b1; bs <= B_WAIT; end
        B_WAIT: if (b_done) begin beat <= '0; oj <= '0; bs <= B_OUT; end
        B_OUT: begin
          if (beat >= 3'd4 && !wr_valid && oj != 5'd16) begin       // gather 16 o values for this beat
            obeat[oj[3:0] * 16 +: 16] <= o_val; oj <= oj + 1'b1;
          end else if (!wr_valid) begin
            wr_valid <= 1'b1; wr_addr <= a_out + {beat, 5'd0}; wr_data <= (beat >= 3'd4) ? obeat : obuf;
          end else if (wr_ready) begin
            wr_valid <= 1'b0; oj <= '0;
            if (beat == 3'd7) bs <= B_FLUSH; else beat <= beat + 1'b1;
          end
        end
        B_FLUSH: if (wr_idle && !wr_valid) bs <= B_DONE;
        B_DONE: begin ap_done <= 1'b1; bs <= B_IDLE; end
        default: bs <= B_IDLE;
      endcase
    end
  end
endmodule
