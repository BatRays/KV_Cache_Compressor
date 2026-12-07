// KV-cache codecs. Bit-exact with python/kv_quantization.py; spec in docs/kv_compression.md.
//
// codec: 0 INT16 | 1 INT8 (per-vector) | 2 INT4 (per-vector) | 3 GINT4 (4 groups of 8)
//        4 P2INT4 (power-of-two scale)
// Vector: 32 x int16, element j at bits [16j +: 16].
// Data words: up to 4 x 128 bits, word w at bits [128w +: 128], byte b of the packed
// vector at bits [8b +: 8]. Metadata: up to 8 bytes, byte b at meta[8b +: 8].

`ifndef SS_KV_CODEC_FUNCS
`define SS_KV_CODEC_FUNCS
`endif

// Maximum-absolute-value reduction over n contiguous int16 elements (combinational).
module ss_kv_maxabs #(parameter int N = 8) (
  input  logic [N*16-1:0] x,
  output logic [15:0]     m          // 0..32768
);
  always @* begin
    m = '0;
    for (int j = 0; j < N; j++) begin
      logic signed [16:0] v; logic [16:0] a;
      v = $signed(x[j*16 +: 16]);
      a = v[16] ? 17'(-v) : 17'(v);
      if (a[15:0] > m) m = a[15:0];
    end
  end
endmodule

// --------------------------------------------------------------------------
// Compressor: start -> done after 2 cycles (INT16, P2INT4) or 41 cycles (INT8/INT4/GINT4).
// --------------------------------------------------------------------------
module ss_kv_compress (
  input  logic           clk,
  input  logic           rst,
  input  logic           start,
  input  logic [2:0]     codec,
  input  logic [511:0]   vec,
  output logic           busy,
  output logic           done,          // 1-cycle pulse; outputs hold until next start
  output logic [511:0]   data,          // packed data words
  output logic [63:0]    meta           // metadata bytes
);
  localparam logic [2:0] S_IDLE = 0, S_MAX = 1, S_DIV = 2, S_QUANT = 3;
  logic [2:0]   st;
  logic [2:0]   c;
  logic [511:0] x;

  // max-abs per group and over the whole vector
  logic [15:0] mg [0:3];
  logic [15:0] mall;
  genvar g;
  generate for (g = 0; g < 4; g++) begin : G_MAX
    ss_kv_maxabs #(.N(8)) u_mg (.x(x[g*128 +: 128]), .m(mg[g]));
  end endgenerate
  always @* begin
    mall = mg[0];
    for (int k = 1; k < 4; k++) if (mg[k] > mall) mall = mg[k];
  end

  // registered scales
  logic [15:0] m_r [0:3];         // per group m (all four equal to mall for per-vector codecs)
  logic [3:0]  e_r;

  // four reciprocal dividers: R = floor(Q * 2^31 / m)
  logic        div_start;
  logic [3:0]  div_done;
  logic [37:0] R [0:3];
  logic [37:0] dividend;
  assign dividend = (c == 3'd1) ? (38'd127 << 31) : (38'd7 << 31);
  generate for (g = 0; g < 4; g++) begin : G_DIV
    logic dbusy;
    ss_divu #(.NW(38), .DW(16)) u_div (.clk(clk), .rst(rst), .start(div_start), .n(dividend),
      .d(m_r[g]), .busy(dbusy), .done(div_done[g]), .q(R[g]));
  end endgenerate

  // power-of-two exponent: smallest e with m <= 7 * 2^e
  function automatic logic [3:0] p2exp(input logic [15:0] m);
    p2exp = 4'd15;
    for (int e = 15; e >= 0; e--) if ({4'd0, m} <= (20'd7 << e)) p2exp = e[3:0];
  endfunction

  // quantise all 32 elements (combinational from registered scales)
  logic signed [7:0] qv [0:31];
  always @* begin
    for (int j = 0; j < 32; j++) begin
      logic signed [16:0] v; logic [16:0] a; logic [55:0] prod; logic [24:0] mag; logic [7:0] Q;
      logic [3:0] gi; logic [16:0] rnd;
      gi = j[4:0] >> 3;
      v  = $signed(x[j*16 +: 16]);
      a  = v[16] ? 17'(-v) : 17'(v);
      Q  = (c == 3'd1) ? 8'd127 : 8'd7;
      if (c == 3'd4) begin
        rnd = (e_r == 0) ? 17'd0 : (17'd1 << (e_r - 1));
        mag = 25'((a + rnd) >> e_r);
      end else begin
        prod = 56'(a) * 56'(R[(c == 3'd3) ? gi[1:0] : 2'd0]) + (56'd1 << 30);
        mag  = (m_r[(c == 3'd3) ? gi[1:0] : 2'd0] == 0) ? 25'd0 : 25'(prod >> 31);
      end
      if (mag > Q) mag = {17'd0, Q};
      qv[j] = v[16] ? -$signed({1'b0, mag[7:0]}) : $signed({1'b0, mag[7:0]});
    end
  end

  assign busy = (st != S_IDLE);

  always_ff @(posedge clk) begin
    done <= 1'b0;
    div_start <= 1'b0;
    if (rst) begin
      st <= S_IDLE;
    end else begin
      case (st)
        S_IDLE: if (start) begin x <= vec; c <= codec; st <= S_MAX; end
        S_MAX: begin
          for (int k = 0; k < 4; k++) m_r[k] <= (c == 3'd3) ? mg[k] : mall;
          e_r <= p2exp(mall);
          if (c == 3'd0) begin
            data <= x; meta <= '0; done <= 1'b1; st <= S_IDLE;
          end else if (c == 3'd4) st <= S_QUANT;
          else begin div_start <= 1'b1; st <= S_DIV; end
        end
        S_DIV: if (div_done[0]) st <= S_QUANT;
        S_QUANT: begin
          data <= '0; meta <= '0;
          if (c == 3'd1) begin
            for (int j = 0; j < 32; j++) data[j*8 +: 8] <= qv[j];
            meta[15:0] <= m_r[0];
          end else begin
            for (int j = 0; j < 16; j++) data[j*8 +: 8] <= {qv[2*j+1][3:0], qv[2*j][3:0]};
            if (c == 3'd2) meta[15:0] <= m_r[0];
            else if (c == 3'd3) meta <= {m_r[3], m_r[2], m_r[1], m_r[0]};
            else meta[7:0] <= {4'd0, e_r};
          end
          done <= 1'b1; st <= S_IDLE;
        end
        default: st <= S_IDLE;
      endcase
    end
  end
endmodule

// --------------------------------------------------------------------------
// Decompressor: combinational reconstruction + 1 output register (latency 1,
// throughput one vector per cycle).
//   codecs 1-3: x = sat16(sign(q) * ((|q| * m * DQ + 2^23) >> 24)), DQ = round(2^24/Q)
//   codec 4:    x = sat16(q << e);  codec 0: x = data
// --------------------------------------------------------------------------
module ss_kv_decompress (
  input  logic           clk,
  input  logic           en,           // load the output register
  input  logic [2:0]     codec,
  input  logic [511:0]   data,
  input  logic [63:0]    meta,
  output logic [511:0]   vec
);
`include "ss_func.svh"
  localparam logic [21:0] DQ127 = 22'd132104, DQ7 = 22'd2396745;
  logic [511:0] r;
  always @* begin
    r = '0;
    for (int j = 0; j < 32; j++) begin
      logic signed [7:0] q; logic [7:0] aq; logic [15:0] m; logic [37:0] mdq;
      logic [46:0] t; logic signed [63:0] xv; logic [3:0] gi;
      gi = j[4:0] >> 3;
      if (codec == 3'd1) q = $signed(data[j*8 +: 8]);
      else begin
        logic [3:0] nib; nib = data[(j >> 1)*8 + (j[0] ? 4 : 0) +: 4];
        q = {{4{nib[3]}}, nib};
      end
      aq = q[7] ? 8'(-q) : 8'(q);
      m  = (codec == 3'd3) ? meta[gi[1:0]*16 +: 16] : meta[15:0];
      mdq = 38'(m) * 38'((codec == 3'd1) ? DQ127 : DQ7);
      t  = (47'(aq) * 47'(mdq) + (47'd1 << 23)) >> 24;
      if (codec == 3'd4) xv = 64'($signed(q)) <<< meta[3:0];
      else               xv = q[7] ? -$signed({17'd0, t}) : $signed({17'd0, t});
      r[j*16 +: 16] = (codec == 3'd0) ? data[j*16 +: 16] : sat16(xv);
    end
  end
  always_ff @(posedge clk) if (en) vec <= r;
endmodule
