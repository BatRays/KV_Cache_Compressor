// ss_rope: rotary positional embedding, applied in place to the 4 query heads
// (QKV[0..127]) and 2 key heads (QKV[128..191]) for token position `pos`.
// HF Llama rotate_half pairing: element i pairs with element i+16 (i < 16):
//   a' = sat16(rsr(a*cos - b*sin, 14)),  b' = sat16(rsr(b*cos + a*sin, 14))
// cos/sin from a ROM of Q1.14 values indexed by pos*16 + i  ({sin, cos} per word).
// One pair per cycle, 96 pairs, pipelined (read pair n while writing pair n-1).
module ss_rope #(
  parameter ROPE_INIT = "rope_lut.hex",
  parameter int MAXPOS = 512
) (
  input  logic               clk,
  input  logic               rst,
  input  logic               start,
  input  logic [8:0]         pos,
  output logic               busy,
  output logic               done,
  // two combinational read ports into the QKV buffer
  output logic [7:0]         ra_idx,
  input  logic signed [15:0] ra_val,
  output logic [7:0]         rb_idx,
  input  logic signed [15:0] rb_val,
  // paired write port
  output logic               w_valid,
  output logic [7:0]         wa_idx,
  output logic signed [15:0] wa_val,
  output logic [7:0]         wb_idx,
  output logic signed [15:0] wb_val
);
`include "ss_func.svh"
  logic        run;
  logic [6:0]  n;          // pair counter 0..95: head = n/16, i = n%16
  logic [31:0] cs;
  logic [$clog2(MAXPOS*16)-1:0] rom_addr;
  ss_ram #(.W(32), .DEPTH(MAXPOS*16), .INIT(ROPE_INIT)) u_rom (
    .clk(clk), .we(1'b0), .waddr('0), .wdata('0), .re(1'b1), .raddr(rom_addr), .rdata(cs));

  assign ra_idx  = {n[6:4], 5'd0} | {4'd0, n[3:0]};          // head*32 + i
  assign rb_idx  = ra_idx + 8'd16;
  assign rom_addr = {pos, n[3:0]};
  assign busy = run || p_v;

  logic p_v; logic [7:0] p_ia; logic signed [15:0] p_a, p_b;
  logic signed [63:0] lo, hi;
  always @* begin
    lo = $signed(p_a) * $signed(cs[15:0]) - $signed(p_b) * $signed(cs[31:16]);
    hi = $signed(p_b) * $signed(cs[15:0]) + $signed(p_a) * $signed(cs[31:16]);
  end
  always_ff @(posedge clk) begin
    done <= 1'b0;
    p_v  <= 1'b0;
    w_valid <= p_v;
    wa_idx <= p_ia; wb_idx <= p_ia + 8'd16;
    wa_val <= sat16(rsr64(lo, 7'd14));
    wb_val <= sat16(rsr64(hi, 7'd14));
    if (p_v && !run) done <= 1'b1;
    if (rst) begin
      run <= 1'b0; w_valid <= 1'b0; done <= 1'b0;
    end else if (start && !busy) begin
      run <= 1'b1; n <= '0;
    end else if (run) begin
      p_v <= 1'b1; p_ia <= ra_idx; p_a <= ra_val; p_b <= rb_val;
      n <= n + 1'b1;
      if (n == 95) run <= 1'b0;
    end
  end
endmodule
