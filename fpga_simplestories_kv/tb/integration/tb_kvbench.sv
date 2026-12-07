// Testbench for the SYNTHETIC KV-cache/attention benchmark (ss_kvbench_top).
// Default: on-chip BRAM storage (ss_kv_mem_bram). With +define+SS_BENCH_AXI the cache is
// placed behind ss_kv_mem_axi and an AXI4 memory MODEL with +lat=<cycles> read latency
// (first beat) and one 16-byte beat per cycle. The AXI model is a simple latency/bandwidth
// model, not HBM; real HBM numbers must come from the U55C.
// Plusargs: +mode=M +n=N +seed=S +out=<file> [+lat=L]
`timescale 1ns/1ps
module tb_kvbench;
  localparam int CTX = 16384, AW = 20;
  logic clk = 0, rst = 1; always #1.667 clk = ~clk;
  logic start, busy, done; logic [2:0] mode; logic [$clog2(CTX):0] n_ctx; logic [31:0] seed;
  logic [5:0] o_idx; logic [15:0] o_val;
  logic [63:0] c_fill, c_attn, c_kpass, c_vpass, kv_words_rd, kv_rd_bursts, kv_words_wr, kv_bytes_wr,
               kv_logical_wr, kv_logical_rd, kv_rd_stall, kv_comp_cycles, kv_append_cycles;
  logic [AW+5:0] kv_phys_bytes;
  logic mrq_valid, mrq_ready, mrs_valid, mw_valid, mw_ready; logic [AW-1:0] mrq_addr, mw_addr; logic [7:0] mrq_len;
  logic [127:0] mrs_data, mw_data; logic [15:0] mw_strb;
`ifdef SS_BENCH_AXI
  localparam int FD = 128;
`else
  localparam int FD = 8;
`endif
  ss_kvbench_top #(.CTX(CTX), .AW(AW), .FD(FD), .MAXB(16), .EXP_INIT("weights/quant/exp2_lut.hex")) dut (
    .clk, .rst, .start, .mode, .n_ctx, .seed, .amp_k(4'd4), .amp_v(4'd4), .amp_q(4'd5), .busy, .done, .o_idx, .o_val,
    .c_fill, .c_attn, .c_kpass, .c_vpass, .kv_words_rd, .kv_rd_bursts, .kv_words_wr, .kv_bytes_wr, .kv_logical_wr,
    .kv_logical_rd, .kv_rd_stall, .kv_comp_cycles, .kv_append_cycles, .kv_phys_bytes,
    .mrq_valid, .mrq_ready, .mrq_addr, .mrq_len, .mrs_valid, .mrs_data, .mw_valid, .mw_ready, .mw_addr, .mw_data, .mw_strb);
`ifdef SS_BENCH_AXI
  // ---------------- AXI path + memory model ----------------
  logic arvalid, arready, rvalid, rready, rlast, awvalid, awready, wvalid, wready, wlast, bvalid, bready;
  logic [63:0] araddr, awaddr; logic [7:0] arlen, awlen; logic [2:0] arsize, awsize; logic [1:0] arburst, awburst, rresp, bresp;
  logic [127:0] rdata, wdata; logic [15:0] wstrb;
  ss_kv_mem_axi #(.AW(AW)) u_axi (.clk, .rst, .base(64'h0),
    .mrq_valid, .mrq_ready, .mrq_addr, .mrq_len, .mrs_valid, .mrs_data, .mw_valid, .mw_ready, .mw_addr, .mw_data, .mw_strb,
    .m_axi_arvalid(arvalid), .m_axi_arready(arready), .m_axi_araddr(araddr), .m_axi_arlen(arlen), .m_axi_arsize(arsize),
    .m_axi_arburst(arburst), .m_axi_rvalid(rvalid), .m_axi_rready(rready), .m_axi_rdata(rdata), .m_axi_rlast(rlast),
    .m_axi_rresp(rresp), .m_axi_awvalid(awvalid), .m_axi_awready(awready), .m_axi_awaddr(awaddr), .m_axi_awlen(awlen),
    .m_axi_awsize(awsize), .m_axi_awburst(awburst), .m_axi_wvalid(wvalid), .m_axi_wready(wready), .m_axi_wdata(wdata),
    .m_axi_wstrb(wstrb), .m_axi_wlast(wlast), .m_axi_bvalid(bvalid), .m_axi_bready(bready), .m_axi_bresp(bresp));
  logic [127:0] mem [0:(1<<17)-1];
  // in-order burst queue as circular buffers (queues are avoided for simulator portability)
  int lat, cyc;
  int qa [0:63]; int ql [0:63]; int qd [0:63]; int qh, qt, qn;
  int bd [0:255]; int bh, bt, bn;
  int r_beat;
  assign arready = (qn < 32);
  assign awready = 1'b1; assign wready = 1'b1; assign rresp = 0; assign bresp = 0;
  always @(posedge clk) begin
    int pop_r, pop_b;
    pop_r = 0; pop_b = 0;
    cyc = cyc + 1;
    rvalid <= 1'b0; rlast <= 1'b0; bvalid <= 1'b0;
    // one beat per cycle from the head burst once its latency has elapsed
    if (qn > 0 && qd[qh] <= cyc) begin
      rvalid <= 1'b1; rdata <= mem[qa[qh] + r_beat];
      if (r_beat + 1 == ql[qh]) begin rlast <= 1'b1; r_beat = 0; qh = (qh + 1) % 64; pop_r = 1; end
      else r_beat = r_beat + 1;
    end
    if (bn > 0 && bd[bh] <= cyc) begin bvalid <= 1'b1; bh = (bh + 1) % 256; pop_b = 1; end
    if (arvalid && arready) begin
      qa[qt] = araddr >> 4; ql[qt] = arlen + 1; qd[qt] = cyc + lat; qt = (qt + 1) % 64; qn = qn + 1;
      if ((araddr[11:0] >> 4) + arlen + 1 > 256) $display("ERROR: AXI burst crosses 4KB");
    end
    if (awvalid && wvalid) begin
      for (int b = 0; b < 16; b++) if (wstrb[b]) mem[awaddr >> 4][b*8 +: 8] = wdata[b*8 +: 8];
      bd[bt] = cyc + lat; bt = (bt + 1) % 256; bn = bn + 1;
    end
    qn = qn - pop_r; bn = bn - pop_b;
  end
  initial begin
    r_beat = 0; cyc = 0; qh = 0; qt = 0; qn = 0; bh = 0; bt = 0; bn = 0;
    if (!$value$plusargs("lat=%d", lat)) lat = 80;
  end
`else
  ss_kv_mem_bram #(.DEPTH(1 << 17), .AW(AW)) u_mem (.clk, .rst, .mrq_valid, .mrq_ready, .mrq_addr, .mrq_len,
    .mrs_valid, .mrs_data, .mw_valid, .mw_ready, .mw_addr, .mw_data, .mw_strb);
  int lat = 1;
`endif
  int md, n, sd, fo; string out_f;
  task automatic kv(input string k, input longint v); $fwrite(fo, "%s %0d\n", k, v); endtask
  initial begin
    if (!$value$plusargs("mode=%d", md)) md = 0;
    if (!$value$plusargs("n=%d", n)) n = 512;
    if (!$value$plusargs("seed=%d", sd)) sd = 12345;
    if (!$value$plusargs("out=%s", out_f)) out_f = "logs/kvbench_out.txt";
    mode = md[2:0]; n_ctx = n; seed = sd; start = 0; o_idx = 0;
    repeat (4) @(negedge clk); rst = 0;
    @(negedge clk); start = 1; @(negedge clk); start = 0;
    while (!done) @(posedge clk);
    @(negedge clk);
    fo = $fopen(out_f, "w");
`ifdef SS_BENCH_AXI
    kv("memory_axi_model", 1);
`else
    kv("memory_axi_model", 0);
`endif
    kv("latency", lat); kv("mode", md); kv("n", n); kv("seed", sd);
    kv("c_fill", c_fill); kv("c_attn", c_attn); kv("c_kpass", c_kpass); kv("c_vpass", c_vpass);
    kv("kv_words_rd", kv_words_rd); kv("kv_rd_bursts", kv_rd_bursts); kv("kv_words_wr", kv_words_wr);
    kv("kv_bytes_wr", kv_bytes_wr); kv("kv_logical_wr", kv_logical_wr); kv("kv_logical_rd", kv_logical_rd);
    kv("kv_rd_stall", kv_rd_stall); kv("kv_comp_cycles", kv_comp_cycles); kv("kv_append_cycles", kv_append_cycles);
    kv("kv_phys_bytes", kv_phys_bytes);
    $fwrite(fo, "o");
    for (int i = 0; i < 64; i++) begin o_idx = i[5:0]; #0.1; $fwrite(fo, " %0d", $signed(o_val)); end
    $fwrite(fo, "\n"); $fclose(fo);
    $display("KVBENCH DONE mode=%0d n=%0d attn=%0d", md, n, c_attn);
    $finish;
  end
endmodule
