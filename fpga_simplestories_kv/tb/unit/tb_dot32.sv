// Unit test: ss_dot32. Compile with and without +define+SS_DOT_TREE to check both the
// synthesis (balanced tree) and simulation (accumulate) forms against a reference loop.
`timescale 1ns/1ps
module tb_dot32;
`include "tb_common.svh"
  logic [511:0] a; logic [255:0] b; logic [511:0] b16; logic signed [39:0] y; logic signed [47:0] y16;
  ss_dot32 #(.AW(16), .BW(8),  .OW(40)) d8  (.a(a), .b(b),   .y(y));
  ss_dot32 #(.AW(16), .BW(16), .OW(48)) d16 (.a(a), .b(b16), .y(y16));
  initial begin
    for (int it = 0; it < 2000; it++) begin
      logic signed [47:0] r8, r16;
      for (int j = 0; j < 32; j++) begin
        a[j*16 +: 16] = (it < 4) ? ((it[0]) ? 16'h8000 : 16'h7fff) : $urandom;
        b[j*8 +: 8]   = (it < 4) ? ((it[1]) ? 8'h81 : 8'h7f) : $urandom;
        b16[j*16 +: 16] = (it < 4) ? 16'h8000 : $urandom;
      end
      #1; r8 = 0; r16 = 0;
      for (int j = 0; j < 32; j++) begin
        r8  = r8  + $signed(a[j*16 +: 16]) * $signed(b[j*8 +: 8]);
        r16 = r16 + $signed(a[j*16 +: 16]) * $signed(b16[j*16 +: 16]);
      end
      `CHECK(y == r8, $sformatf("int8 dot mismatch %0d vs %0d", y, r8))
      `CHECK(y16 == r16, $sformatf("int16 dot mismatch %0d vs %0d", y16, r16))
    end
`ifdef SS_DOT_TREE
    `FINISH("dot32_tree")
`else
    `FINISH("dot32_loop")
`endif
  end
endmodule
