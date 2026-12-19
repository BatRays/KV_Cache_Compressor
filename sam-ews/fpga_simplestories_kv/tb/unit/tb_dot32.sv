// Unit test: ss_dot32. Compile with and without +define+SS_DOT_TREE to check both the
// synthesis (balanced tree) and simulation (accumulate) forms against a reference loop.
`timescale 1ns/1ps
module tb_dot32;
`include "tb_common.svh"
  logic [511:0] a; logic [255:0] b; logic [511:0] b16; logic signed [39:0] y; logic signed [47:0] y16;
  ss_dot32 #(.AW(16), .BW(8),  .OW(40)) d8  (.a(a), .b(b),   .y(y));
  ss_dot32 #(.AW(16), .BW(16), .OW(48)) d16 (.a(a), .b(b16), .y(y16));
  // U55C: check the registered outputs independently of the combinational dot.
  // Both widths must carry the right tag through bubbles and a midstream reset.
  logic clk = 0, rst, valid, v8, v16;
  logic [10:0] tag_in, tag8, tag16;
  logic signed [39:0] pipe8;
  logic signed [47:0] pipe16;
  logic [6:0] exp_v;
  logic [10:0] exp_tag [0:6];
  logic signed [47:0] exp8 [0:6], exp16 [0:6];
  ss_dot32_pipe #(.BW(8), .OW(40), .TAG_W(11)) p8 (
    .clk, .rst, .in_valid(valid), .in_tag(tag_in), .a, .b,
    .out_valid(v8), .out_tag(tag8), .y(pipe8));
  ss_dot32_pipe #(.BW(16), .OW(48), .TAG_W(11)) p16 (
    .clk, .rst, .in_valid(valid), .in_tag(tag_in), .a, .b(b16),
    .out_valid(v16), .out_tag(tag16), .y(pipe16));

  task automatic tick(input logic signed [47:0] ref8, ref16);
    exp_v = rst ? 7'b0 : {exp_v[5:0], valid};
    for (int k = 6; k > 0; k--) begin
      exp8[k] = exp8[k-1]; exp16[k] = exp16[k-1]; exp_tag[k] = exp_tag[k-1];
    end
    exp8[0] = ref8; exp16[0] = ref16; exp_tag[0] = tag_in;
    #1; clk = 1; #1; clk = 0;
    `CHECK({v8,v16} === {2{exp_v[6]}}, "wrong output valid")
    if (exp_v[6]) begin
      `CHECK(tag8 === exp_tag[6] && tag16 === exp_tag[6], "misaligned tag")
      `CHECK(pipe8 === exp8[6], $sformatf("pipelined int8 mismatch tag %0d", tag8))
      `CHECK(pipe16 === exp16[6], $sformatf("pipelined int16 mismatch tag %0d", tag16))
    end
  endtask
  initial begin
    rst = 1; valid = 0; tag_in = 0; tick(0, 0);
    for (int it = 0; it < 2000; it++) begin
      logic signed [47:0] r8, r16;
      for (int j = 0; j < 32; j++) begin
        a[j*16 +: 16] = (it < 4) ? ((it[0]) ? 16'h8000 : 16'h7fff) : $urandom;
        b[j*8 +: 8]   = (it < 4) ? ((it[1]) ? 8'h80 : 8'h7f) : $urandom;
        b16[j*16 +: 16] = (it < 4) ? 16'h8000 : $urandom;
      end
      #1; r8 = 0; r16 = 0;
      for (int j = 0; j < 32; j++) begin
        r8  = r8  + $signed(a[j*16 +: 16]) * $signed(b[j*8 +: 8]);
        r16 = r16 + $signed(a[j*16 +: 16]) * $signed(b16[j*16 +: 16]);
      end
      `CHECK(y == r8, $sformatf("int8 dot mismatch %0d vs %0d", y, r8))
      `CHECK(y16 == r16, $sformatf("int16 dot mismatch %0d vs %0d", y16, r16))
      rst = (it == 1000);
      valid = (it % 11 != 8) && (it % 11 != 9);
      tag_in = it[10:0];
      tick(r8, r16);
    end
    valid = 0;
    repeat (7) tick(0, 0);
`ifdef SS_DOT_TREE
    `FINISH("dot32_tree")
`else
    `FINISH("dot32_loop")
`endif
  end
endmodule
