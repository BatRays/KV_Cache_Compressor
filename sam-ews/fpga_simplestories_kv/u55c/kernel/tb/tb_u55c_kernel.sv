// tb_u55c_kernel: simulates the complete Vitis RTL kernel top (ss_llm_bram / ss_llm_hbm) the way XRT drives it:
// AXI4-Lite register writes, ap_start, polling ap_done, results read back from "device memory".
//
// * gmem model: 256-bit AXI4 slave, random AR/AW/W ready and random R-valid gaps, honours RREADY,
//   checks every burst against the 4 KB rule. Holds model_image.bin (read byte-by-byte from the
//   file the host would load), the prompt and the results buffer.
// * kv model (KV_HBM build): 128-bit AXI4 slave with +lat read latency, random AW/W ready with
//   AW and W accepted independently (paired in order), delayed B responses.
//
// Two kernel calls in one simulation:
//   call 1: flags = 1 (load model image), +prompt/+n_prompt, +n_gen, +mode
//   call 2: flags = 0 (image already resident), +prompt2/+n_prompt2, +mode2
// Results are dumped (32-bit words, decimal) to +out1 / +out2 for python checking.
// Build with -DKV_HBM_TB for the HBM-KV variant.
`timescale 1ns/1ps
`ifndef SS_QDIR
`define SS_QDIR "weights/quant/"
`endif
module tb_u55c_kernel;
`ifdef KV_HBM_TB
  localparam bit KV_HBM = 1'b1;
`else
  localparam bit KV_HBM = 1'b0;
`endif
  logic clk = 0, rst_n = 0;
  always #1.667 clk = ~clk;
  int cyc = 0;
  always @(posedge clk) cyc <= cyc + 1;

  // ---------------- DUT ----------------
  logic interrupt;
  logic c_awvalid, c_awready, c_wvalid, c_wready, c_bvalid, c_bready, c_arvalid, c_arready, c_rvalid, c_rready;
  logic [11:0] c_awaddr, c_araddr; logic [31:0] c_wdata, c_rdata; logic [3:0] c_wstrb; logic [1:0] c_bresp, c_rresp;
  logic g_awvalid, g_awready, g_wvalid, g_wready, g_wlast, g_bvalid, g_bready, g_arvalid, g_arready, g_rvalid, g_rready, g_rlast;
  logic [63:0] g_awaddr, g_araddr; logic [7:0] g_awlen, g_arlen; logic [2:0] g_awsize, g_arsize; logic [1:0] g_awburst, g_arburst;
  logic [255:0] g_wdata, g_rdata; logic [31:0] g_wstrb; logic [1:0] g_bresp, g_rresp;
  logic k_awvalid, k_awready, k_wvalid, k_wready, k_wlast, k_bvalid, k_bready, k_arvalid, k_arready, k_rvalid, k_rready, k_rlast;
  logic [63:0] k_awaddr, k_araddr; logic [7:0] k_awlen, k_arlen; logic [2:0] k_awsize, k_arsize; logic [1:0] k_awburst, k_arburst;
  logic [127:0] k_wdata, k_rdata; logic [15:0] k_wstrb; logic [1:0] k_bresp, k_rresp;

`ifdef KV_HBM_TB
  ss_llm_hbm #(.LUT_DIR(`SS_QDIR)) dut (
`elsif GROUPED_CACHE_TB
  ss_llm_grouped #(.LUT_DIR(`SS_QDIR)) dut (
`else
  ss_llm_bram #(.LUT_DIR(`SS_QDIR)) dut (
`endif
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

  // ---------------- gmem model (2 MiB window, address bits [20:5]) ----------------
  localparam logic [63:0] BASE_HI   = 64'h0000_0040_0000_0000;   // exercise 64-bit pointers
  localparam logic [63:0] A_MODEL   = BASE_HI + 64'h0;
  localparam logic [63:0] A_PROMPT  = BASE_HI + 64'h18_0000;
  localparam logic [63:0] A_OUT     = BASE_HI + 64'h19_0000;
  localparam logic [63:0] A_KV      = 64'h0000_0080_0000_0000;
  logic [255:0] gmem [0:65535];
  function automatic int gidx(input logic [63:0] a); return int'(a[20:5]); endfunction
  int ga [0:15]; int gl [0:15]; int gh = 0, gt = 0, gn = 0, gbeat = 0;
  logic [63:0] g_aw_a; logic g_have_aw = 0, g_have_w = 0; logic [255:0] g_w_d; logic [31:0] g_w_s;
  assign g_rresp = 0; assign g_bresp = 0;
  always @(posedge clk) begin
    if (!rst_n) begin g_arready <= 0; g_rvalid <= 0; g_awready <= 0; g_wready <= 0; g_bvalid <= 0; end
    else begin
      // AR
      g_arready <= (gn < 4) && ($urandom % 4 != 0);
      if (g_arvalid && g_arready) begin
        if (g_arsize != 3'd5 || g_arburst != 2'b01) begin errors++; $display("ERROR gmem AR size/burst"); end
        if ((g_araddr[11:0] >> 5) + g_arlen + 1 > 128) begin errors++; $display("ERROR gmem burst crosses 4KB"); end
        if (g_araddr[4:0] != 0) begin errors++; $display("ERROR gmem unaligned AR"); end
        ga[gt] = gidx(g_araddr); gl[gt] = g_arlen + 1; gt = (gt + 1) % 16; gn = gn + 1;
      end
      // R: advance when the current beat (if any) is accepted
      if (!g_rvalid || g_rready) begin
        if (gn > 0 && ($urandom % 5 != 0)) begin
          g_rvalid <= 1; g_rdata <= gmem[ga[gh] + gbeat]; g_rlast <= (gbeat + 1 == gl[gh]);
          if (gbeat + 1 == gl[gh]) begin gbeat = 0; gh = (gh + 1) % 16; gn = gn - 1; end else gbeat = gbeat + 1;
        end else g_rvalid <= 0;
      end
      // AW / W (independent), B after both
      g_awready <= !g_have_aw && ($urandom % 3 != 0);
      g_wready  <= !g_have_w && ($urandom % 3 != 0);
      if (g_awvalid && g_awready) begin
        g_have_aw = 1; g_aw_a = g_awaddr;
        if (g_awlen != 0 || g_awsize != 3'd5) begin errors++; $display("ERROR gmem AW len/size"); end
      end
      if (g_wvalid && g_wready) begin
        g_have_w = 1; g_w_d = g_wdata; g_w_s = g_wstrb;
        if (!g_wlast) begin errors++; $display("ERROR gmem WLAST"); end
      end
      if (g_bvalid && g_bready) g_bvalid <= 0;
      if (g_have_aw && g_have_w && !g_bvalid) begin
        for (int b = 0; b < 32; b++) if (g_w_s[b]) gmem[gidx(g_aw_a)][b*8 +: 8] = g_w_d[b*8 +: 8];
        g_have_aw = 0; g_have_w = 0; g_bvalid <= 1; g_awready <= 0; g_wready <= 0;
      end
    end
  end

  // ---------------- kv model (128-bit, 1 MiB window) ----------------
  logic [127:0] kmem [0:65535];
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
        if (k_araddr[63:20] != A_KV[63:20]) begin errors++; $display("ERROR kv AR outside buffer"); end
        if ((k_araddr[11:0] >> 4) + k_arlen + 1 > 256) begin errors++; $display("ERROR kv burst crosses 4KB"); end
        qa[qt] = int'(k_araddr[19:4]); ql[qt] = k_arlen + 1; qd[qt] = cyc + lat; qt = (qt + 1) % 64; qn = qn + 1;
      end
      if (k_awvalid && k_awready) begin awq[awt] = k_awaddr; awt = (awt + 1) % 64; awn = awn + 1; end
      if (k_wvalid && k_wready) begin wq[wt] = k_wdata; wsq[wt] = k_wstrb; wt = (wt + 1) % 64; wn = wn + 1; end
      if (awn > 0 && wn > 0) begin
        for (int b = 0; b < 16; b++) if (wsq[wh][b]) kmem[int'(awq[awh][19:4])][b*8 +: 8] = wq[wh][b*8 +: 8];
        awh = (awh + 1) % 64; awn = awn - 1; wh = (wh + 1) % 64; wn = wn - 1;
        bd[bt] = cyc + lat / 2; bt = (bt + 1) % 256; bn = bn + 1;
      end
      qn = qn - pop_r; bn = bn - pop_b;
    end
  end

  // ---------------- AXI4-Lite host ----------------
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

  task automatic put_prompt(input string f, input int n);
    logic [15:0] p [0:1023];
    $readmemh(f, p, 0, n - 1);
    for (int i = 0; i < 64 * 16; i++) gmem[gidx(A_PROMPT) + i / 16][(i % 16) * 16 +: 16] = (i < n) ? p[i] : 16'h0;
  endtask

  task automatic run_call(input int n_prompt, input int n_gen, input int mode, input int flags, input string outf);
    logic [31:0] r; int t0, fo, nb;
    for (int i = 0; i < 256; i++) gmem[gidx(A_OUT) + i] = {8{32'hDEADBEEF}};
    reg_wr(12'h010, A_MODEL[31:0]);  reg_wr(12'h014, A_MODEL[63:32]);
    reg_wr(12'h018, A_PROMPT[31:0]); reg_wr(12'h01C, A_PROMPT[63:32]);
    reg_wr(12'h020, A_OUT[31:0]);    reg_wr(12'h024, A_OUT[63:32]);
    reg_wr(12'h028, A_KV[31:0]);     reg_wr(12'h02C, A_KV[63:32]);
    reg_wr(12'h030, n_prompt); reg_wr(12'h034, n_gen); reg_wr(12'h038, mode); reg_wr(12'h03C, flags);
    reg_rd(12'h038, r); if (r != mode) begin errors++; $display("ERROR register readback"); end
    reg_rd(12'h000, r); if (!r[2]) begin errors++; $display("ERROR kernel not idle before start"); end
    t0 = cyc;
    reg_wr(12'h000, 32'h1);
    do begin repeat (2000) @(posedge clk); reg_rd(12'h000, r); end while (!r[1]);
    $display("KERNEL call done: mode=%0d flags=%0d host-observed cycles=%0d", mode, flags, cyc - t0);
    reg_rd(12'h000, r); if (r[1]) begin errors++; $display("ERROR ap_done not cleared on read"); end
    if (!r[2]) begin errors++; $display("ERROR kernel not idle after done"); end
    nb = 5 + (n_gen + 3) / 4 + 1;                      // one extra beat: must stay untouched (DEADBEEF)
    fo = $fopen(outf, "w");
    for (int b = 0; b < nb; b++) for (int w = 0; w < 8; w++) $fwrite(fo, "%0d\n", gmem[gidx(A_OUT) + b][w*32 +: 32]);
    $fclose(fo);
  endtask

  // ---------------- main ----------------
  string pf, pf2, of1, of2; int np, ng, md, np2, md2, fd, c, nbytes;
  initial begin
    c_awvalid = 0; c_wvalid = 0; c_bready = 0; c_arvalid = 0; c_rready = 0; c_awaddr = 0; c_araddr = 0; c_wdata = 0; c_wstrb = 0;
    if (!$value$plusargs("lat=%d", lat)) lat = 64;
    if (!$value$plusargs("prompt=%s", pf)) $fatal(1, "+prompt");
    if (!$value$plusargs("n_prompt=%d", np)) $fatal(1, "+n_prompt");
    if (!$value$plusargs("n_gen=%d", ng)) ng = 4;
    if (!$value$plusargs("mode=%d", md)) md = 0;
    if (!$value$plusargs("prompt2=%s", pf2)) pf2 = pf;
    if (!$value$plusargs("n_prompt2=%d", np2)) np2 = np;
    if (!$value$plusargs("mode2=%d", md2)) md2 = md;
    if (!$value$plusargs("out1=%s", of1)) of1 = "logs/u55c_out1.txt";
    if (!$value$plusargs("out2=%s", of2)) of2 = "logs/u55c_out2.txt";
    // load model_image.bin into gmem exactly as the host would copy it
    for (int i = 0; i < 65536; i++) gmem[i] = '0;
    fd = $fopen({`SS_QDIR, "model_image.bin"}, "rb");
    if (fd == 0) $fatal(1, "cannot open model_image.bin");
    nbytes = 0;
    c = $fgetc(fd);
    while (c != -1) begin
      gmem[gidx(A_MODEL) + nbytes / 32][(nbytes % 32) * 8 +: 8] = c[7:0]; nbytes++; c = $fgetc(fd);
    end
    $fclose(fd);
    $display("model_image.bin: %0d bytes", nbytes);
    put_prompt(pf, np);
    repeat (10) @(posedge clk); rst_n = 1; repeat (5) @(posedge clk);
    run_call(np, ng, md, 32'h1, of1);
    put_prompt(pf2, np2);
    run_call(np2, ng, md2, 32'h0, of2);
`ifdef KV_HBM_TB
    $display("RESULT %s u55c_kernel_hbm %0d/1", errors == 0 ? "PASS" : "FAIL", errors == 0);
`elsif GROUPED_CACHE_TB
    $display("RESULT %s ss_llm_grouped %0d/1", errors == 0 ? "PASS" : "FAIL", errors == 0);
`else
    $display("RESULT %s u55c_kernel_bram %0d/1", errors == 0 ? "PASS" : "FAIL", errors == 0);
`endif
    $finish;
  end
endmodule
