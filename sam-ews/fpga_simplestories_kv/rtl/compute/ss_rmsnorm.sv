// ss_rmsnorm: y[i] = sat16(rsr(x[i] * L * g[i], 15 + q + F_GAMMA - f_out))
//
//   ms   = (sum_i x[i]^2 >> 7) + EPS_INT          (x in Q.F_RES, 128 elements)
//   p    = msb(ms), q = p >> 1, u = (ms << 9) >> 2q  in [512, 2048)
//   L    = RSQRT_LUT[u - 512] = round(2^15 / sqrt((u + 0.5) / 512))
// so 1/sqrt(mean(x^2)+eps) = 2^F_RES * L * 2^-(15+q) and the F_RES terms cancel.
//
// Element-serial: 128 cycles sum-of-squares, 4 cycles rsqrt, 128+2 cycles output.
// x is read combinationally through x_idx/x_val; gamma via a latency-1 memory.
module ss_rmsnorm #(
  parameter RSQRT_INIT = "rsqrt_lut.hex"
) (
  input  logic               clk,
  input  logic               rst,
  input  logic               start,
  input  logic [10:0]        g_base,     // gamma memory base address
  input  logic [4:0]         f_out,      // output fraction bits
  output logic               busy,
  output logic               done,
  output logic [6:0]         x_idx,
  input  logic signed [15:0] x_val,
  output logic               g_re,
  output logic [10:0]        g_addr,
  input  logic signed [15:0] g_data,
  output logic               y_valid,
  output logic [6:0]         y_idx,
  output logic signed [15:0] y_val
);
`include "ss_params.svh"
`include "ss_func.svh"

  localparam logic [2:0] S_IDLE = 0, S_SUM = 1, S_MS = 2, S_LUT = 3, S_LUTW = 4, S_LD = 5, S_OUT = 6, S_DRAIN = 7;
  logic [2:0]  st;
  logic [7:0]  i;
  logic [38:0] sumsq;
  logic [31:0] ms;
  logic [4:0]  q;
  logic [10:0] lut_addr;
  logic [15:0] lut_val;
  logic [15:0] L;
  logic [1:0]  drain;

  ss_ram #(.W(16), .DEPTH(1536), .INIT(RSQRT_INIT)) u_lut (
    .clk(clk), .we(1'b0), .waddr('0), .wdata('0), .re(1'b1), .raddr(lut_addr), .rdata(lut_val));

  // msb position of ms (ms >= 1 because EPS_INT >= 1)
  logic [4:0] p;
  always @* begin
    p = '0;
    for (int b = 0; b < 32; b++) if (ms[b]) p = b[4:0];
  end
  logic [40:0] ush;
  always @* ush = ({9'd0, ms} << 9) >> {p[4:1], 1'b0};

  assign x_idx  = i[6:0];
  assign g_re   = (st == S_OUT);
  assign g_addr = g_base + {4'd0, i[6:0]};
  assign busy   = (st != S_IDLE);

  // output pipeline: issue (x read + gamma address) at cycle n, multiply at n+1
  logic               o_v;
  logic [6:0]         o_idx;
  logic signed [15:0] o_x;
  logic signed [63:0] prod;
  logic [6:0]         sh;
  always @* begin
    prod = $signed(o_x) * $signed({1'b0, L}) * $signed(g_data);
    sh   = 7'd15 + {2'd0, q} + F_GAMMA[6:0] - {2'd0, f_out};
  end

  always_ff @(posedge clk) begin
    done    <= 1'b0;
    o_v     <= 1'b0;
    y_valid <= o_v;
    y_idx   <= o_idx;
    y_val   <= sat16(rsr64(prod, sh));
    if (rst) begin
      st <= S_IDLE; y_valid <= 1'b0;
    end else begin
      case (st)
        S_IDLE: if (start) begin st <= S_SUM; i <= '0; sumsq <= '0; end
        S_SUM: begin
          sumsq <= sumsq + 39'($unsigned(32'($signed(x_val) * $signed(x_val))));
          i <= i + 1'b1;
          if (i == 127) st <= S_MS;
        end
        S_MS:   begin ms <= {7'd0, sumsq[31+7:7]} + EPS_INT; st <= S_LUT; end
        S_LUT:  begin q <= {1'b0, p[4:1]}; lut_addr <= ush[10:0] - 11'd512; st <= S_LUTW; end
        S_LUTW: st <= S_LD;                       // LUT read in flight
        S_LD:   begin L <= lut_val; i <= '0; st <= S_OUT; end
        S_OUT: begin
          o_v <= 1'b1; o_idx <= i[6:0]; o_x <= x_val;
          i <= i + 1'b1;
          if (i == 127) begin st <= S_DRAIN; drain <= 2'd2; end
        end
        S_DRAIN: begin
          drain <= drain - 1'b1;
          if (drain == 1) begin st <= S_IDLE; done <= 1'b1; end
        end
        default: st <= S_IDLE;
      endcase
    end
  end
endmodule
