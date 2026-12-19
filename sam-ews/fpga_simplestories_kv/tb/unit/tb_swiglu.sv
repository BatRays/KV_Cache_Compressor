// Unit test: ss_swiglu (SiLU via sigmoid LUT, gating) against numerics.swiglu_fx.
`timescale 1ns/1ps
module tb_swiglu;
`include "tb_common.svh"
  logic clk = 0, rst = 1; always #1 clk = ~clk;
  logic [15:0] gu [0:4095], ye [0:2047]; logic signed [15:0] a [0:340];
  logic start, busy, done, w_valid; logic [9:0] rg, ru; logic [8:0] wi; logic signed [15:0] wv; int base;
  ss_swiglu #(.SIG_INIT("weights/quant/sigmoid_lut.hex")) dut (.clk, .rst, .start, .busy, .done,
    .rg_idx(rg), .rg_val(gu[base + rg]), .ru_idx(ru), .ru_val(gu[base + ru]), .w_valid, .w_idx(wi), .w_val(wv));
  always_ff @(posedge clk) if (w_valid) a[wi] <= wv;
  int nc, fd;
  initial begin
    fd = $fopen({`TV, "swiglu/params.txt"}, "r"); rc_ = $fscanf(fd, "%d", nc); $fclose(fd);
    $readmemh({`TV, "swiglu/gu.hex"}, gu); $readmemh({`TV, "swiglu/y.hex"}, ye);
    start = 0; base = 0; repeat (3) @(negedge clk); rst = 0;
    for (int c = 0; c < nc; c++) begin
      base = c * 682;
      @(negedge clk); start = 1; @(negedge clk); start = 0;
      while (!done) @(negedge clk);
      @(negedge clk);
      for (int i = 0; i < 341; i++) `CHECK(a[i] == $signed(ye[c*341+i]), $sformatf("case %0d i %0d got %0d exp %0d", c, i, a[i], $signed(ye[c*341+i])))
    end
    `FINISH("swiglu")
  end
endmodule
