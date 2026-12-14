// ss_dot32: combinational 32-lane signed dot product.
//   y = sum_j a[j] * b[j],  a: AW-bit signed lanes, b: BW-bit signed lanes.
// OW is chosen so the exact sum always fits, so every summation order gives the same
// integer result:
//  * SYNTHESIS (defined automatically by Vivado) or SS_DOT_TREE: 32 multipliers and a
//    5-level balanced pairwise adder tree (short critical path).
//  * otherwise (event-driven simulation): a sequential accumulate loop, which Icarus
//    executes ~1.6x faster. tb/unit/tb_dot32.sv checks both forms against each other.
module ss_dot32 #(
  parameter int AW = 16,
  parameter int BW = 8,
  parameter int OW = 40
) (
  input  logic [32*AW-1:0]       a,
  input  logic [32*BW-1:0]       b,
  output logic signed [OW-1:0]   y
);
`ifdef SYNTHESIS
`define SS_DOT_TREE
`endif
`ifdef SS_DOT_TREE
  always @* begin : tree
    logic signed [OW-1:0] t [0:31];
    for (int j = 0; j < 32; j++) t[j] = $signed(a[j*AW +: AW]) * $signed(b[j*BW +: BW]);
    for (int step = 1; step < 32; step = step * 2)
      for (int j = 0; j < 32; j = j + 2 * step) t[j] = t[j] + t[j + step];
    y = t[0];
  end
`else
  always @* begin
    y = '0;
    for (int j = 0; j < 32; j++) y = y + $signed(a[j*AW +: AW]) * $signed(b[j*BW +: BW]);
  end
`endif
endmodule
