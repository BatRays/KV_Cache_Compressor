// Unit test: ss_attention (2 query heads sharing one KV head, causal context n) against
// numerics.attention_fx. The testbench plays the KV-cache stream with random valid gaps
// and checks the valid/ready handshake (a vector is consumed only when valid && ready).
`timescale 1ns/1ps
module tb_attention;
`include "tb_common.svh"
  logic clk = 0, rst = 1; always #1 clk = ~clk;
  logic [15:0] qs [0:1023], ks [0:65535], vs [0:65535], ye [0:1023], ns [0:15];
  logic start, busy, done, kv_req, kv_kind, kv_valid, kv_ready, o_valid; logic [10:0] n_ctx;
  logic [511:0] q0, q1, kv_vec; logic [5:0] o_idx; logic signed [15:0] o_val; logic [31:0] ck, cv;
  logic signed [15:0] o [0:63];
  ss_attention #(.CTX(1024), .EXP_INIT("weights/quant/exp2_lut.hex")) dut (.clk, .rst, .start, .n_ctx, .q0, .q1,
    .busy, .done, .kv_req, .kv_kind, .kv_valid, .kv_ready, .kv_vec, .o_valid, .o_idx, .o_val, .cnt_kpass(ck), .cnt_vpass(cv));
  int kvbase, t, n, kind, active;
  // stream model: after kv_req, present vectors 0..n-1 with random bubbles
  always_ff @(posedge clk) begin
    if (kv_req) begin active <= 1; t <= 0; kind <= kv_kind; kv_valid <= 0; end
    else if (active) begin
      if (kv_valid && kv_ready) begin
        if (t + 1 == n) begin active <= 0; kv_valid <= 0; end
        t <= t + 1;
      end
      if (!(kv_valid && kv_ready && t + 1 == n)) kv_valid <= ($urandom % 4 != 0);
    end
    if (o_valid) o[o_idx] <= o_val;
  end
  // explicit sensitivity: ks/vs are loaded once at time 0 (always @* over 64K-entry arrays makes Icarus elaboration very slow)
  always @(kind or t or kvbase) begin for (int d = 0; d < 32; d++)
    kv_vec[d*16 +: 16] = (kind == 0) ? ks[kvbase + t * 32 + d] : vs[kvbase + t * 32 + d]; end
  int nc, fd, qb, ob;
  initial begin
    fd = $fopen({`TV, "attention/params.txt"}, "r"); rc_ = $fscanf(fd, "%d", nc); $fclose(fd);
    $readmemh({`TV, "attention/q.hex"}, qs); $readmemh({`TV, "attention/k.hex"}, ks); $readmemh({`TV, "attention/v.hex"}, vs);
    $readmemh({`TV, "attention/y.hex"}, ye); $readmemh({`TV, "attention/n.hex"}, ns);
    start = 0; active = 0; kv_valid = 0; kvbase = 0; repeat (3) @(negedge clk); rst = 0;
    for (int c = 0; c < nc; c++) begin
      n = ns[c]; n_ctx = n[10:0];
      for (int d = 0; d < 32; d++) begin q0[d*16 +: 16] = qs[c*64 + d]; q1[d*16 +: 16] = qs[c*64 + 32 + d]; end
      @(negedge clk); start = 1; @(negedge clk); start = 0;
      while (!done) @(negedge clk);
      @(negedge clk);
      for (int i = 0; i < 64; i++) `CHECK(o[i] == $signed(ye[c*64+i]), $sformatf("case %0d (n=%0d) idx %0d got %0d exp %0d", c, n, i, o[i], $signed(ye[c*64+i])))
      kvbase += n * 32;
    end
    `FINISH("attention")
  end
endmodule
