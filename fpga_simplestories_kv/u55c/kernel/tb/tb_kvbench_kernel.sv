// tb_kvbench_kernel: simulates the synthetic-benchmark Vitis kernel (ss_kvbench_kernel) as XRT
// drives it. gmem: write-only 256-bit slave with random ready; kv: 128-bit AXI slave with +lat read
// latency, random AW/W ready (accepted independently), delayed B. Runs every mode in +modes
// (default all 7) for +n contexts, back to back, and dumps each result buffer to +out_prefix<mode>.txt.
`timescale 1ns/1ps
`ifndef SS_QDIR
`define SS_QDIR "weights/quant/"
`endif
module tb_kvbench_kernel;
  logic clk = 0, rst_n = 0;
  always #1.667 clk = ~clk;
  int cyc = 0;
  always @(posedge clk) cyc <= cyc + 1;

  logic interrupt;
  logic c_awvalid, c_awready, c_wvalid, c_wready, c_bvalid, c_bready, c_arvalid, c_arready, c_rvalid, c_rready;
  logic [11:0] c_awaddr, c_araddr; logic [31:0] c_wdata, c_rdata; logic [3:0] c_wstrb; logic [1:0] c_bresp, c_rresp;
  logic g_awvalid, g_awready, g_wvalid, g_wready, g_wlast, g_bvalid, g_bready, g_arvalid, g_arready, g_rvalid, g_rready, g_rlast;
  logic [63:0] g_awaddr, g_araddr; logic [7:0] g_awlen, g_arlen; logic [2:0] g_awsize, g_arsize; logic [1:0] g_awburst, g_arburst;
  logic [255:0] g_wdata, g_rdata; logic [31:0] g_wstrb; logic [1:0] g_bresp, g_rresp;
  logic k_awvalid, k_awready, k_wvalid, k_wready, k_wlast, k_bvalid, k_bready, k_arvalid, k_arready, k_rvalid, k_rready, k_rlast;
  logic [63:0] k_awaddr, k_araddr; logic [7:0] k_awlen, k_arlen; logic [2:0] k_awsize, k_arsize; logic [1:0] k_awburst, k_arburst;
  logic [127:0] k_wdata, k_rdata; logic [15:0] k_wstrb; logic [1:0] k_bresp, k_rresp;

  ss_kvbench_kernel #(.EXP_INIT({`SS_QDIR, "exp2_lut.hex"})) dut (
    .ap_clk(clk), .ap_rst_n(rst_n), .interrupt(interrupt),
    .s_axi_control_awvalid(c_awvalid), .s_axi_control_awready(c_awready), .s_axi_control_awaddr(c_awaddr),
    .s_axi_control_wvalid(c_wvalid), .s_axi_control_wready(c_wready), .s_axi_control_wdata(c_wdata),
    .s_axi_control_wstrb(c_wstrb), .s_axi_control_bvalid(c_bvalid), .s_axi_control_bready(c_bready),
    .s_axi_control_bresp(c_bresp), .s_axi_control_arvalid(c_arvalid), .s_axi_control_arready(c_arready),
    .s_axi_control_araddr(c_araddr), .s_axi_control_rvalid(c_rvalid), .s_axi_control_rready(c_rready),
    .s_axi_control_rdata(c_rdata), .s_axi_control_rresp(c_rresp),
    .m_axi_gmem_awvalid(g_awvalid), .m_axi_gmem_awready(g_awready), .m_axi_gmem_awaddr(g_awaddr), .m_axi_gmem_awlen(g_awlen),
    .m_axi_gmem_awsize(g_awsize), .m_axi_gmem_awburst(g_awburst), .m_axi_gmem_wvalid(g_wvalid), .m_axi_gmem_wready(g_wready),
    .m_axi_gmem_wdata(g_wdata), .m_axi_gmem_wstrb(g_wstrb), .m_axi_gmem_wlast(g_wlast), .m_axi_gmem_bvalid(g_bvalid),
    .m_axi_gmem_bready(g_bready), .m_axi_gmem_bresp(g_bresp), .m_axi_gmem_arvalid(g_arvalid), .m_axi_gmem_arready(g_arready),
    .m_axi_gmem_araddr(g_araddr), .m_axi_gmem_arlen(g_arlen), .m_axi_gmem_arsize(g_arsize), .m_axi_gmem_arburst(g_arburst),
    .m_axi_gmem_rvalid(g_rvalid), .m_axi_gmem_rready(g_rready), .m_axi_gmem_rdata(g_rdata), .m_axi_gmem_rlast(g_rlast),
    .m_axi_gmem_rresp(g_rresp),
    .m_axi_kv_awvalid(k_awvalid), .m_axi_kv_awready(k_awready), .m_axi_kv_awaddr(k_awaddr), .m_axi_kv_awlen(k_awlen),
    .m_axi_kv_awsize(k_awsize), .m_axi_kv_awburst(k_awburst), .m_axi_kv_wvalid(k_wvalid), .m_axi_kv_wready(k_wready),
    .m_axi_kv_wdata(k_wdata), .m_axi_kv_wstrb(k_wstrb), .m_axi_kv_wlast(k_wlast), .m_axi_kv_bvalid(k_bvalid),
    .m_axi_kv_bready(k_bready), .m_axi_kv_bresp(k_bresp), .m_axi_kv_arvalid(k_arvalid), .m_axi_kv_arready(k_arready),
    .m_axi_kv_araddr(k_araddr), .m_axi_kv_arlen(k_arlen), .m_axi_kv_arsize(k_arsize), .m_axi_kv_arburst(k_arburst),
    .m_axi_kv_rvalid(k_rvalid), .m_axi_kv_rready(k_rready), .m_axi_kv_rdata(k_rdata), .m_axi_kv_rlast(k_rlast),
    .m_axi_kv_rresp(k_rresp));

  int errors = 0;
  localparam logic [63:0] A_OUT = 64'h0000_0040_0001_0000;
  localparam logic [63:0] A_KV  = 64'h0000_0080_0000_0000;

  // ---------------- gmem (write-only) ----------------
  logic [255:0] omem [0:15];
  logic [63:0] g_aw_a; logic g_have_aw = 0, g_have_w = 0; logic [255:0] g_w_d;
  assign g_rresp = 0; assign g_bresp = 0; assign g_arready = 0; assign g_rvalid = 0; assign g_rdata = 0; assign g_rlast = 0;
  always @(posedge clk) begin
    if (!rst_n) begin g_awready <= 0; g_wready <= 0; g_bvalid <= 0; end
    else begin
      if (g_arvalid) begin errors++; $display("ERROR unexpected gmem read"); end
      g_awready <= !g_have_aw && ($urandom % 3 != 0);
      g_wready  <= !g_have_w && ($urandom % 3 != 0);
      if (g_awvalid && g_awready) begin g_have_aw = 1; g_aw_a = g_awaddr; end
      if (g_wvalid && g_wready) begin g_have_w = 1; g_w_d = g_wdata; end
      if (g_bvalid && g_bready) g_bvalid <= 0;
      if (g_have_aw && g_have_w && !g_bvalid) begin
        if (g_aw_a[63:9] != A_OUT[63:9]) begin errors++; $display("ERROR gmem write outside result buffer"); end
        else omem[g_aw_a[8:5]] = g_w_d;
        g_have_aw = 0; g_have_w = 0; g_bvalid <= 1; g_awready <= 0; g_wready <= 0;
      end
    end
  end

  // ---------------- kv (128-bit, 4 MiB window) ----------------
  logic [127:0] kmem [0:262143];
  int lat;
  int qa [0:63]; int ql [0:63]; int qd [0:63]; int qh = 0, qt = 0, qn = 0, r_beat = 0;
  logic [63:0] awq [0:63]; int awh = 0, awt = 0, awn = 0;
  logic [127:0] wq [0:63]; logic [15:0] wsq [0:63]; int wh = 0, wt = 0, wn = 0;
  int bd [0:255]; int bh = 0, bt = 0, bn = 0;
  assign k_rresp = 0; assign k_bresp = 0;
  always @(posedge clk) begin
    int pop_r, pop_b;
    pop_r = 0; pop_b = 0;
    if (!rst_n) begin k_rvalid <= 0; k_bvalid <= 0; k_arready <= 0; k_awready <= 0; k_wready <= 0; end
    else begin
      k_arready <= (qn < 32);
      k_awready <= (awn < 32) && ($urandom % 4 != 0);
      k_wready  <= (wn < 32) && ($urandom % 4 != 0);
      if (!k_rvalid || k_rready) begin
        k_rvalid <= 1'b0; k_rlast <= 1'b0;
        if (qn > 0 && qd[qh] <= cyc) begin
          k_rvalid <= 1'b1; k_rdata <= kmem[qa[qh] + r_beat];
          if (r_beat + 1 == ql[qh]) begin k_rlast <= 1'b1; r_beat = 0; qh = (qh + 1) % 64; pop_r = 1; end
          else r_beat = r_beat + 1;
        end
      end
      if (k_bvalid && k_bready) k_bvalid <= 1'b0;
      if (!k_bvalid || k_bready) if (bn > 0 && bd[bh] <= cyc) begin k_bvalid <= 1'b1; bh = (bh + 1) % 256; pop_b = 1; end
      if (k_arvalid && k_arready) begin
        if (k_araddr[63:22] != A_KV[63:22]) begin errors++; $display("ERROR kv AR outside buffer"); end
        if ((k_araddr[11:0] >> 4) + k_arlen + 1 > 256) begin errors++; $display("ERROR kv burst crosses 4KB"); end
        qa[qt] = int'(k_araddr[21:4]); ql[qt] = k_arlen + 1; qd[qt] = cyc + lat; qt = (qt + 1) % 64; qn = qn + 1;
      end
      if (k_awvalid && k_awready) begin awq[awt] = k_awaddr; awt = (awt + 1) % 64; awn = awn + 1; end
      if (k_wvalid && k_wready) begin wq[wt] = k_wdata; wsq[wt] = k_wstrb; wt = (wt + 1) % 64; wn = wn + 1; end
      if (awn > 0 && wn > 0) begin
        for (int b = 0; b < 16; b++) if (wsq[wh][b]) kmem[int'(awq[awh][21:4])][b*8 +: 8] = wq[wh][b*8 +: 8];
        awh = (awh + 1) % 64; awn = awn - 1; wh = (wh + 1) % 64; wn = wn - 1;
        bd[bt] = cyc + lat / 2; bt = (bt + 1) % 256; bn = bn + 1;
      end
      qn = qn - pop_r; bn = bn - pop_b;
    end
  end

  // ---------------- host ----------------
  task automatic reg_wr(input logic [11:0] a, input logic [31:0] d);
    @(negedge clk); c_awvalid = 1; c_awaddr = a; c_wvalid = 1; c_wdata = d; c_wstrb = 4'hf;
    fork
      begin @(posedge clk); while (!c_awready) @(posedge clk); @(negedge clk); c_awvalid = 0; end
      begin @(posedge clk); while (!c_wready) @(posedge clk); @(negedge clk); c_wvalid = 0; end
    join
    c_bready = 1; while (!c_bvalid) @(negedge clk); @(negedge clk); c_bready = 0;
  endtask
  task automatic reg_rd(input logic [11:0] a, output logic [31:0] d);
    @(negedge clk); c_arvalid = 1; c_araddr = a;
    @(posedge clk); while (!c_arready) @(posedge clk); @(negedge clk); c_arvalid = 0;
    c_rready = 1; while (!c_rvalid) @(negedge clk); d = c_rdata; @(negedge clk); c_rready = 0;
  endtask

  string pre; int n, seed, fo, m1; logic [31:0] r; int modes [0:6]; int nm;
  initial begin
    c_awvalid = 0; c_wvalid = 0; c_bready = 0; c_arvalid = 0; c_rready = 0; c_awaddr = 0; c_araddr = 0; c_wdata = 0; c_wstrb = 0;
    if (!$value$plusargs("lat=%d", lat)) lat = 64;
    if (!$value$plusargs("n=%d", n)) n = 64;
    if (!$value$plusargs("seed=%d", seed)) seed = 12345;
    if (!$value$plusargs("out_prefix=%s", pre)) pre = "logs/u55c/kvbench_m";
    nm = 7; for (int i = 0; i < 7; i++) modes[i] = i;
    if ($value$plusargs("mode=%d", m1)) begin nm = 1; modes[0] = m1; end
    repeat (10) @(posedge clk); rst_n = 1; repeat (5) @(posedge clk);
    for (int i = 0; i < nm; i++) begin
      for (int b = 0; b < 16; b++) omem[b] = {8{32'hDEADBEEF}};
      reg_wr(12'h010, A_OUT[31:0]); reg_wr(12'h014, A_OUT[63:32]); reg_wr(12'h018, A_KV[31:0]); reg_wr(12'h01C, A_KV[63:32]);
      reg_wr(12'h020, n); reg_wr(12'h024, modes[i]); reg_wr(12'h028, seed); reg_wr(12'h02C, 32'h544);   // amp q=5 v=4 k=4
      reg_wr(12'h000, 32'h1);
      do begin repeat (500) @(posedge clk); reg_rd(12'h000, r); end while (!r[1]);
      fo = $fopen($sformatf("%s%0d.txt", pre, modes[i]), "w");
      for (int b = 0; b < 9; b++) for (int w = 0; w < 8; w++) $fwrite(fo, "%0d\n", omem[b][w*32 +: 32]);
      $fclose(fo);
      $display("KVBENCH kernel mode=%0d n=%0d done", modes[i], n);
    end
    $display("RESULT %s kvbench_kernel %0d/1", errors == 0 ? "PASS" : "FAIL", errors == 0);
    $finish;
  end
endmodule
