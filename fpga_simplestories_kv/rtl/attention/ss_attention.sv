// ss_attention: causal grouped-query attention for ONE key/value head and the
// G = 2 query heads that share it (Llama GQA: q head h uses kv head h / 2).
//
// Pass 1 (keys):   for t < n_ctx:  z_h[t]  = q_h . k[t]                    Q.(F_Q+F_K)
//                                  z2_h[t] = rsr(z_h[t] * SCORE_MS, SCORE_SS)  log2 domain Q.F_Z
//                  (1/sqrt(head_dim) and log2(e) folded into SCORE_MS), running max.
// Pass 2 (values): p_h[t] = 2^-(max_h - z2_h[t])  via EXP2 LUT + shift     UQ1.15
//                  P_h += p_h[t];  acc_h[d] += p_h[t] * v[t][d]
// Output:          inv_h = floor(2^40 / P_h)  (sequential divider)
//                  o_h[d] = sat16(rsr(acc_h[d] * inv_h, 40))                Q.F_V
//
// The causal mask is implicit: only positions 0..n_ctx-1 (<= current) exist in the
// cache stream. K and V vectors arrive from the KV-cache reader/decompressor as a
// valid/ready stream of 32 x int16; one vector per cycle is accepted.
module ss_attention #(
  parameter int CTX      = 512,           // maximum context (score RAM depth)
  parameter     EXP_INIT = "exp2_lut.hex"
) (
  input  logic                   clk,
  input  logic                   rst,
  input  logic                   start,
  input  logic [$clog2(CTX):0]   n_ctx,
  input  logic [32*16-1:0]       q0,          // query head 2g   (post-RoPE)
  input  logic [32*16-1:0]       q1,          // query head 2g+1 (post-RoPE)
  output logic                   busy,
  output logic                   done,
  // cache stream request (to the KV-cache controller)
  output logic                   kv_req,      // 1-cycle pulse
  output logic                   kv_kind,     // 0 = keys, 1 = values
  input  logic                   kv_valid,
  output logic                   kv_ready,
  input  logic [32*16-1:0]       kv_vec,
  // result stream: idx = h*32 + d
  output logic                   o_valid,
  output logic [5:0]             o_idx,
  output logic signed [15:0]     o_val,
  // profiling
  output logic [31:0]            cnt_kpass,
  output logic [31:0]            cnt_vpass
);
`include "ss_params.svh"
`include "ss_func.svh"
  localparam int TW  = $clog2(CTX) + 1;
  localparam logic [2:0] S_IDLE = 0, S_K = 1, S_KDRAIN = 2, S_V = 3, S_DIV = 4, S_OUT = 5;
  logic [2:0] st;

  // score RAM: {z2_1, z2_0}
  logic                  s_we;
  logic [TW-2:0]         s_waddr, s_raddr;
  logic [63:0]           s_wdata, s_rdata;
  ss_ram #(.W(64), .DEPTH(CTX)) u_scores (
    .clk(clk), .we(s_we), .waddr(s_waddr), .wdata(s_wdata), .re(1'b1), .raddr(s_raddr), .rdata(s_rdata));

  logic [TW-1:0] t_in;                          // vectors accepted in the current pass
  logic signed [31:0] zmax0, zmax1;

  // ------------------------------------------------------------- pass 1 --
  // U55C: both query heads accept the same key on the same clock. Share
  // the valid/index result from head 0, including bubbles from the KV reader.
  wire accept_key = (st == S_K) && kv_valid && kv_ready;
  logic k1_v; logic [TW-1:0] k1_t; logic signed [47:0] k1_z0, k1_z1;
  ss_dot32_pipe #(.AW(16), .BW(16), .OW(48), .TAG_W(TW)) u_dot0 (
    .clk, .rst, .in_valid(accept_key), .in_tag(t_in), .a(q0), .b(kv_vec),
    .out_valid(k1_v), .out_tag(k1_t), .y(k1_z0));
  ss_dot32_pipe #(.AW(16), .BW(16), .OW(48)) u_dot1 (
    .clk, .rst, .in_valid(accept_key), .in_tag(1'b0), .a(q1), .b(kv_vec),
    .out_valid(), .out_tag(), .y(k1_z1));
  logic signed [63:0] zs0, zs1;
  logic signed [31:0] z20, z21;
  always @* begin
    zs0 = $signed(k1_z0) * $signed(SCORE_MS);
    zs1 = $signed(k1_z1) * $signed(SCORE_MS);
    z20 = 32'(rsr64(zs0, 7'(SCORE_SS)));
    z21 = 32'(rsr64(zs1, 7'(SCORE_SS)));
  end
  assign s_we    = k1_v;
  assign s_waddr = k1_t[TW-2:0];
  assign s_wdata = {z21, z20};

  // ------------------------------------------------------------- pass 2 --
  // p generator: reads scores sequentially, pushes {p1, p0} into a 4-deep FIFO
  logic [TW-1:0] g_t;           // next score address to issue
  logic          g_inflight;    // read issued last cycle
  logic [1:0]    f_wp, f_rp;
  logic [2:0]    f_cnt;
  logic g_issue;
  assign g_issue = (st == S_V) && (g_t < n_ctx) && ({1'b0, f_cnt} + {3'd0, g_inflight} < 4'd3);
  assign s_raddr = g_t[TW-2:0];

  // consumer
  assign kv_ready = (st == S_K) || (st == S_V && f_cnt != 0);
  logic v_fire;
  assign v_fire = (st == S_V) && kv_valid && (f_cnt != 0);
  // U55C v4 candidate. Compute both outputs with identical local logic.
  // Only the cache handshake, FIFO pointers and read index are shared.
  // Select between registered results, after multiplication and rounding.
  wire begin_values = (st == S_KDRAIN) && k1_v && (k1_t == n_ctx - 1);
  logic div_start, div_done0, div_done1;
  logic [5:0] oi;
  wire signed [15:0] result0, result1;

  ss_attention_value #(.TW(TW), .EXP_INIT(EXP_INIT)) u_value0 (
    .clk, .rst, .clear(begin_values), .push(g_inflight && st == S_V),
    .wp(f_wp), .rp(f_rp), .zmax(zmax0), .score(s_rdata[31:0]),
    .take(v_fire), .values(kv_vec), .div_start, .div_done(div_done0),
    .emit(st == S_OUT), .lane(oi[4:0]), .result(result0));
  ss_attention_value #(.TW(TW), .EXP_INIT(EXP_INIT)) u_value1 (
    .clk, .rst, .clear(begin_values), .push(g_inflight && st == S_V),
    .wp(f_wp), .rp(f_rp), .zmax(zmax1), .score(s_rdata[63:32]),
    .take(v_fire), .values(kv_vec), .div_start, .div_done(div_done1),
    .emit(st == S_OUT), .lane(oi[4:0]), .result(result1));

  assign o_val = o_idx[5] ? result1 : result0;

  assign busy = (st != S_IDLE);

  always_ff @(posedge clk) begin
    done    <= 1'b0;
    kv_req  <= 1'b0;
    o_valid <= 1'b0;
    div_start <= 1'b0;
    if (rst) begin
      st <= S_IDLE; cnt_kpass <= '0; cnt_vpass <= '0;
    end else begin
      case (st)
        S_IDLE: if (start) begin
          st <= S_K; kv_req <= 1'b1; kv_kind <= 1'b0; t_in <= '0;
        end
        // ---- pass 1: keys ----
        S_K: begin
          cnt_kpass <= cnt_kpass + 1'b1;
          if (accept_key) begin
            t_in <= t_in + 1'b1;
            if (t_in == n_ctx - 1) st <= S_KDRAIN;
          end
        end
        S_KDRAIN: begin
          cnt_kpass <= cnt_kpass + 1'b1;
          // Wait for the final *output* tag. This is also the clock edge
          // that commits the last score and updates the running maximum.
          if (begin_values) begin
            st <= S_V; kv_req <= 1'b1; kv_kind <= 1'b1; t_in <= '0;
            g_t <= '0; g_inflight <= 1'b0; f_wp <= '0; f_rp <= '0; f_cnt <= '0;
          end
        end
        // ---- pass 2: values ----
        S_V: begin
          cnt_vpass <= cnt_vpass + 1'b1;
          // generator
          g_inflight <= g_issue;
          if (g_issue) g_t <= g_t + 1'b1;
          if (g_inflight) f_wp <= f_wp + 1'b1;
          // consumer
          if (v_fire) begin
            f_rp <= f_rp + 1'b1;
            t_in <= t_in + 1'b1;
            if (t_in == n_ctx - 1) begin st <= S_DIV; div_start <= 1'b1; end
          end
          f_cnt <= f_cnt + {2'd0, g_inflight} - {2'd0, v_fire};
        end
        S_DIV: if (div_done0 && div_done1) begin st <= S_OUT; oi <= '0; end
        S_OUT: begin
          o_valid <= 1'b1; o_idx <= oi[5:0];
          oi <= oi + 1'b1;
          if (oi == 63) begin st <= S_IDLE; done <= 1'b1; end
        end
        default: st <= S_IDLE;
      endcase
      // Update the maximum only for completed scores.
      if (k1_v) begin
        if (k1_t == 0) begin zmax0 <= z20; zmax1 <= z21; end
        else begin
          if (z20 > zmax0) zmax0 <= z20;
          if (z21 > zmax1) zmax1 <= z21;
        end
      end
    end
  end
endmodule

// One member of a query pair. Both use a fixed-latency divider started
// on the same edge. Accumulators are cleared once per new value stream.
(* keep_hierarchy = "yes" *)
module ss_attention_value #(
  parameter int TW = 10,
  parameter EXP_INIT = "exp2_lut.hex"
) (
  input  logic clk, rst, clear, push, take, div_start, emit,
  input  logic [1:0] wp, rp,
  input  logic signed [31:0] zmax, score,
  input  logic [511:0] values,
  input  logic [4:0] lane,
  output logic div_done,
  output logic signed [15:0] result
);
`include "ss_params.svh"
`include "ss_func.svh"
  localparam int PW = 16 + TW;
  localparam int AW = 32 + TW;
  logic [15:0] exp_lut [0:255];
  initial $readmemh(EXP_INIT, exp_lut);
  function automatic logic [16:0] exp2neg(input logic signed [31:0] zmax, input logic signed [31:0] z);
    logic [31:0] dd; logic [23:0] ip; logic [7:0] f; logic [16:0] l;
    begin
      dd = zmax - z; ip = dd[31:8]; f = dd[7:0]; l = {1'b0, exp_lut[f]};
      if (ip >= 16)      exp2neg = '0;
      else if (ip == 0)  exp2neg = l;
      else               exp2neg = (l + (17'd1 << (ip[3:0] - 1))) >> ip[3:0];
    end
  endfunction

  logic [16:0] fifo [0:3];
  wire [16:0] probability = fifo[rp];
  logic [PW-1:0] denom;
  logic signed [AW-1:0] accum [0:31];
  wire [40:0] inverse;
  ss_divu #(.NW(41), .DW(PW)) u_inverse (
    .clk, .rst, .start(div_start), .n(41'h100_0000_0000), .d(denom),
    .busy(), .done(div_done), .q(inverse));

  wire signed [63:0] product = $signed(accum[lane]) * $signed({1'b0, inverse[26:0]});
  always_ff @(posedge clk) begin
    if (push) fifo[wp] <= exp2neg(zmax, score);
    if (clear) begin
      denom <= '0;
      for (int d = 0; d < 32; d++) accum[d] <= '0;
    end else if (take) begin
      denom <= denom + PW'(probability);
      for (int d = 0; d < 32; d++)
        accum[d] <= accum[d] + $signed({1'b0,probability}) * $signed(values[d*16 +: 16]);
    end
    if (emit) result <= sat16(rsr64(product, 7'(INV_SHIFT)));
  end
endmodule
