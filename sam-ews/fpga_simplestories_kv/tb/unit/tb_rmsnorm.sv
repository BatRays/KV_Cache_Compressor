// Unit test: ss_rmsnorm against numerics.rmsnorm_fx (normal, tiny, huge, saturating, zero vectors).
`timescale 1ns/1ps
module tb_rmsnorm;
`include "tb_common.svh"
  logic clk = 0, rst = 1; always #1 clk = ~clk;
  logic [15:0] xs [0:1023], gs [0:1023], ye [0:1023]; logic [7:0] fo [0:7];
  logic start, busy, done, g_re, y_valid; logic [10:0] g_addr; logic [6:0] x_idx, y_idx;
  logic signed [15:0] g_data, y_val; logic [4:0] f_out; int base, nc, fd, got;
  ss_rmsnorm #(.RSQRT_INIT("weights/quant/rsqrt_lut.hex")) dut (.clk, .rst, .start, .g_base(11'(base)), .f_out,
    .busy, .done, .x_idx, .x_val(xs[base + x_idx]), .g_re, .g_addr, .g_data, .y_valid, .y_idx, .y_val);
  always_ff @(posedge clk) if (g_re) g_data <= gs[g_addr];
  initial begin
    fd = $fopen({`TV, "rmsnorm/params.txt"}, "r"); rc_ = $fscanf(fd, "%d", nc); $fclose(fd);
    $readmemh({`TV, "rmsnorm/x.hex"}, xs); $readmemh({`TV, "rmsnorm/g.hex"}, gs);
    $readmemh({`TV, "rmsnorm/y.hex"}, ye); $readmemh({`TV, "rmsnorm/fo.hex"}, fo);
    start = 0; base = 0; repeat (3) @(negedge clk); rst = 0;
    for (int c = 0; c < nc; c++) begin
      base = c * 128; f_out = fo[c][4:0];
      @(negedge clk); start = 1; @(negedge clk); start = 0; got = 0;
      while (!done) begin
        @(posedge clk); #0.1;
        if (y_valid) begin
          `CHECK(y_idx == got[6:0], "index order")
          `CHECK(y_val == $signed(ye[base + y_idx]), $sformatf("case %0d idx %0d got %0d exp %0d", c, y_idx, y_val, $signed(ye[base+y_idx])))
          got++;
        end
      end
      `CHECK(got == 128, "element count")
    end
    `FINISH("rmsnorm")
  end
endmodule
