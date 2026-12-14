// ss_dot32: combinational reference for the registered ss_dot32_pipe below.
//   y = sum_j a[j] * b[j],  a: AW-bit signed lanes, b: BW-bit signed lanes.
// OW is chosen so the exact sum always fits, so every summation order gives the same
// integer result:
//  * SYNTHESIS (defined automatically by Vivado) or SS_DOT_TREE: 32 multipliers and a
//    5-level balanced pairwise adder tree in the RTL.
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

// U55C timing change. Keep ss_dot32 above as the combinational reference.
// The original combinational sum mapped to a chain of 32 DSP ALUs in one
// cycle. Register both inputs (including weight RAM data), the products,
// and every reduction level. Accept one vector per clock, including gaps.
// A tag travels with its vector so a gap cannot shift a row or score index.
module ss_dot32_pipe #(
  parameter int AW = 16,
  parameter int BW = 8,
  parameter int OW = 40,
  parameter int TAG_W = 1
) (
  input  logic                 clk, rst,
  input  logic                 in_valid,
  input  logic [TAG_W-1:0]     in_tag,
  input  logic [32*AW-1:0]     a,
  input  logic [32*BW-1:0]     b,
  output logic                 out_valid,
  output logic [TAG_W-1:0]     out_tag,
  output logic signed [OW-1:0] y
);
  localparam int P = AW + BW;
  localparam int STAGES = 7;  // inputs, products, then 2/4/8/16/32-term sums
  logic [STAGES-1:0] valid_q;
  logic [TAG_W-1:0] tag_q [0:STAGES-1];
  logic [32*AW-1:0] a_q;
  logic [32*BW-1:0] b_q;
  logic signed [P-1:0] products [0:31];
  logic signed [P  :0] sum2     [0:15];
  logic signed [P+1:0] sum4     [0:7];
  logic signed [P+2:0] sum8     [0:3];
  logic signed [P+3:0] sum16    [0:1];
  logic signed [P+4:0] sum32;

  // Only validity needs reset. Keeping resets off the multiplier data path
  // lets synthesis use the DSP input and output registers.
  always_ff @(posedge clk) begin
    valid_q <= rst ? '0 : {valid_q[STAGES-2:0], in_valid};
    tag_q[0] <= in_tag;
    for (int i = 1; i < STAGES; i++) tag_q[i] <= tag_q[i-1];
    a_q <= a;
    b_q <= b;
    for (int i = 0; i < 32; i++)
      products[i] <= $signed(a_q[i*AW +: AW]) * $signed(b_q[i*BW +: BW]);
    // Each registered level gains one signed bit. No intermediate rounding.
    for (int i = 0; i < 16; i++) sum2[i]  <= products[2*i] + products[2*i+1];
    for (int i = 0; i <  8; i++) sum4[i]  <= sum2[2*i] + sum2[2*i+1];
    for (int i = 0; i <  4; i++) sum8[i]  <= sum4[2*i] + sum4[2*i+1];
    for (int i = 0; i <  2; i++) sum16[i] <= sum8[2*i] + sum8[2*i+1];
    sum32 <= sum16[0] + sum16[1];
  end
  assign out_valid = valid_q[STAGES-1];
  assign out_tag   = tag_q[STAGES-1];
  assign y         = OW'(sum32);
endmodule
