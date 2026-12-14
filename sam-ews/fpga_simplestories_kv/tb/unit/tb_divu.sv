// Unit test: ss_divu (sequential restoring divider), random + edge cases, self-checking.
`timescale 1ns/1ps
module tb_divu;
`include "tb_common.svh"
  logic clk = 0, rst = 1; always #1 clk = ~clk;
  logic start, busy, done; logic [40:0] n, q; logic [25:0] d;
  ss_divu #(.NW(41), .DW(26)) dut (.*);
  task automatic one(input logic [40:0] nn, input logic [25:0] dd);
    @(negedge clk); n = nn; d = dd; start = 1; @(negedge clk); start = 0;
    while (!done) @(negedge clk);
    if (dd != 0) `CHECK(q == nn / dd, $sformatf("%0d / %0d -> %0d", nn, dd, q))
    else `CHECK(q == {41{1'b1}}, "div by zero must return all ones")
  endtask
  initial begin
    start = 0; repeat (3) @(negedge clk); rst = 0;
    one(41'h100_0000_0000, 26'd32768); one(41'h100_0000_0000, 26'd16777216); one(41'h100_0000_0000, 26'd1);
    one(41'd5, 26'd7); one(41'd0, 26'd3); one(41'd12345, 26'd0); one({41{1'b1}}, 26'h3ffffff);
    for (int i = 0; i < 300; i++) one({$urandom, $urandom} & {41{1'b1}}, ($urandom % 26'h3ffffff) + 1);
    `FINISH("divu")
  end
endmodule
