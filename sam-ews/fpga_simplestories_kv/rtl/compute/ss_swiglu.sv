// ss_swiglu: a[i] = sat16(rsr(g[i] * sigmoid_lut(g[i]) * u[i], 15 + F_GU + F_GU - F_A)), i < 341
// g = GU[i], u = GU[341 + i] (Q3.12). sigmoid LUT: 1024 x UQ1.15 entries over g in [-8, 8)
// at 1/64 resolution, index = (g >>> 6) + 512 (bin midpoints).
// One element per cycle, pipelined; result written to A[i].
module ss_swiglu #(
  parameter SIG_INIT = "sigmoid_lut.hex"
) (
  input  logic               clk,
  input  logic               rst,
  input  logic               start,
  output logic               busy,
  output logic               done,
  output logic [9:0]         rg_idx,
  input  logic signed [15:0] rg_val,
  output logic [9:0]         ru_idx,
  input  logic signed [15:0] ru_val,
  output logic               w_valid,
  output logic [8:0]         w_idx,
  output logic signed [15:0] w_val
);
`include "ss_params.svh"
`include "ss_func.svh"
  logic       run;
  logic [8:0] i;
  logic [9:0] lut_addr;
  logic [15:0] sig;
  ss_ram #(.W(16), .DEPTH(1024), .INIT(SIG_INIT)) u_lut (
    .clk(clk), .we(1'b0), .waddr('0), .wdata('0), .re(1'b1), .raddr(lut_addr), .rdata(sig));
  logic signed [15:0] gsh;
  always @* begin
    gsh = $signed(rg_val) >>> (F_GU - 6);
    lut_addr = gsh[9:0] + 10'd512;
  end
  assign rg_idx = {1'b0, i};
  assign ru_idx = {1'b0, i} + D_FF[9:0];
  assign busy = run || p_v;

  logic p_v; logic [8:0] p_i; logic signed [15:0] p_g, p_u;
  logic signed [63:0] prod;
  always @* prod = $signed(p_g) * $signed({1'b0, sig}) * $signed(p_u);
  always_ff @(posedge clk) begin
    done <= 1'b0;
    p_v  <= 1'b0;
    w_valid <= p_v;
    w_idx   <= p_i;
    w_val   <= sat16(rsr64(prod, 7'(15 + F_GU + F_GU - F_A)));
    if (p_v && !run) done <= 1'b1;
    if (rst) begin
      run <= 1'b0; w_valid <= 1'b0; done <= 1'b0;
    end else if (start && !busy) begin
      run <= 1'b1; i <= '0;
    end else if (run) begin
      p_v <= 1'b1; p_i <= i; p_g <= rg_val; p_u <= ru_val;
      i <= i + 1'b1;
      if (i == D_FF - 1) run <= 1'b0;
    end
  end
endmodule
