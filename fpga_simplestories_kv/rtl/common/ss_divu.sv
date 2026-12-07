// Sequential restoring unsigned divider: q = floor(n / d), one quotient bit per cycle.
// Latency NW+1 cycles from start to done. d == 0 returns all ones.
module ss_divu #(
  parameter int NW = 41,   // dividend width
  parameter int DW = 26    // divisor width
) (
  input  logic          clk,
  input  logic          rst,
  input  logic          start,
  input  logic [NW-1:0] n,
  input  logic [DW-1:0] d,
  output logic          busy,
  output logic          done,     // 1-cycle pulse, q valid from then until next start
  output logic [NW-1:0] q
);
  logic [NW-1:0] nr;
  logic [DW:0]   rem;
  logic [DW-1:0] dr;
  logic [$clog2(NW+1)-1:0] cnt;
  logic [DW:0] trial;
  assign trial = {rem[DW-1:0], nr[NW-1]};
  always_ff @(posedge clk) begin
    done <= 1'b0;
    if (rst) begin
      busy <= 1'b0;
    end else if (start) begin
      busy <= 1'b1; nr <= n; dr <= d; rem <= '0; q <= '0; cnt <= NW[$clog2(NW+1)-1:0];
    end else if (busy) begin
      if (trial >= {1'b0, dr}) begin
        rem <= trial - {1'b0, dr}; q <= {q[NW-2:0], 1'b1};
      end else begin
        rem <= trial;              q <= {q[NW-2:0], 1'b0};
      end
      nr  <= {nr[NW-2:0], 1'b0};
      cnt <= cnt - 1'b1;
      if (cnt == 1) begin busy <= 1'b0; done <= 1'b1; end
    end
  end
endmodule
