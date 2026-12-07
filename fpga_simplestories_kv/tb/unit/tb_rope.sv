// Unit test: ss_rope (in-place rotation of 4 q + 2 k heads) against numerics.rope_fx.
`timescale 1ns/1ps
module tb_rope;
`include "tb_common.svh"
  logic clk = 0, rst = 1; always #1 clk = ~clk;
  logic [15:0] xs [0:1023], ye [0:1023], ps [0:7];
  logic signed [15:0] buf_ [0:191];
  logic start, busy, done, w_valid; logic [8:0] pos; logic [7:0] ra, rb, wa, wb; logic signed [15:0] va, vb;
  ss_rope #(.ROPE_INIT("weights/quant/rope_lut.hex")) dut (.clk, .rst, .start, .pos, .busy, .done,
    .ra_idx(ra), .ra_val(buf_[ra]), .rb_idx(rb), .rb_val(buf_[rb]),
    .w_valid, .wa_idx(wa), .wa_val(va), .wb_idx(wb), .wb_val(vb));
  always_ff @(posedge clk) if (w_valid) begin buf_[wa] <= va; buf_[wb] <= vb; end
  int nc, fd;
  initial begin
    fd = $fopen({`TV, "rope/params.txt"}, "r"); rc_ = $fscanf(fd, "%d", nc); $fclose(fd);
    $readmemh({`TV, "rope/x.hex"}, xs); $readmemh({`TV, "rope/y.hex"}, ye); $readmemh({`TV, "rope/pos.hex"}, ps);
    start = 0; repeat (3) @(negedge clk); rst = 0;
    for (int c = 0; c < nc; c++) begin
      for (int i = 0; i < 192; i++) buf_[i] = xs[c*192 + i];
      pos = ps[c][8:0];
      @(negedge clk); start = 1; @(negedge clk); start = 0;
      while (!done) @(negedge clk);
      @(negedge clk);
      for (int i = 0; i < 192; i++) `CHECK(buf_[i] == $signed(ye[c*192+i]), $sformatf("pos %0d idx %0d got %0d exp %0d", pos, i, buf_[i], $signed(ye[c*192+i])))
    end
    `FINISH("rope")
  end
endmodule
