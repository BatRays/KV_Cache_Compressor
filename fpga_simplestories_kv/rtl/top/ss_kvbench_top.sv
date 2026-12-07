// ss_kvbench_top: SYNTHETIC KV-cache / attention memory benchmark (Section 12).
//
// Reuses exactly the model's ss_kv_cache (codecs, layout, burst reader, decompressor) and
// ss_attention (scores, exp2 softmax, value accumulation) for ONE key/value head with its two
// query heads, at context lengths far beyond the model's 512 positions. K/V/q data are
// synthetic (xorshift32), NOT model activations: results from this block measure memory
// traffic and codec overhead only, never model token-generation performance.
//
// Sequence after `start`:
//   fill: for t < n_ctx: K_t = gen(); append(stream 0, t); V_t = gen(); append(stream 1, t)
//   q0 = gen(); q1 = gen()
//   attention over n_ctx cached vectors (the per-head work of one decode step)
// Data generator: state s (xorshift32: s ^= s<<13; s ^= s>>17; s ^= s<<5), element value
//   = sat16(signed(s[15:0]) >>> amp); one 32-element vector per call (32 successive states).
// The KV word-memory port is exposed: connect ss_kv_mem_bram (on-chip) or ss_kv_mem_axi (HBM).
module ss_kvbench_top #(
  parameter int CTX  = 16384,
  parameter int AW   = 20,
  parameter int FD   = 128,
  parameter int MAXB = 16,
  parameter     EXP_INIT = "exp2_lut.hex"
) (
  input  logic          clk,
  input  logic          rst,
  input  logic          start,
  input  logic [2:0]    mode,
  input  logic [$clog2(CTX):0] n_ctx,
  input  logic [31:0]   seed,
  input  logic [3:0]    amp_k, amp_v, amp_q,
  output logic          busy,
  output logic          done,
  // result readout: o[idx], idx = head*32 + d
  input  logic [5:0]    o_idx,
  output logic [15:0]   o_val,
  // timing
  output logic [63:0]   c_fill, c_attn, c_kpass, c_vpass,
  // KV counters
  output logic [63:0]   kv_words_rd, kv_rd_bursts, kv_words_wr, kv_bytes_wr, kv_logical_wr, kv_logical_rd,
                        kv_rd_stall, kv_comp_cycles, kv_append_cycles,
  output logic [AW+5:0] kv_phys_bytes,
  // word memory port
  output logic          mrq_valid,
  input  logic          mrq_ready,
  output logic [AW-1:0] mrq_addr,
  output logic [7:0]    mrq_len,
  input  logic          mrs_valid,
  input  logic [127:0]  mrs_data,
  output logic          mw_valid,
  input  logic          mw_ready,
  output logic [AW-1:0] mw_addr,
  output logic [127:0]  mw_data,
  output logic [15:0]   mw_strb
);
`include "ss_func.svh"
  // ---------------- generator ----------------
  logic [31:0] s;
  logic [3:0]  amp_sel;
  logic [511:0] gvec;
  logic [31:0]  s_next;
  always @* begin
    logic [31:0] x;
    x = s;
    for (int j = 0; j < 32; j++) begin
      x = x ^ (x << 13); x = x ^ (x >> 17); x = x ^ (x << 5);
      gvec[j*16 +: 16] = sat16(64'($signed(x[15:0]) >>> amp_sel));
    end
    s_next = x;
  end

  // ---------------- cache + attention ----------------
  logic ap_start, ap_busy, ap_done, rd_start, rd_valid, rd_ready, rd_active, att_req, att_kind;
  logic [511:0] ap_vec, rd_vec, q0, q1;
  logic att_start, att_busy, att_done, o_valid; logic [5:0] oi; logic signed [15:0] oval;
  logic [31:0] ck, cv;
  logic [$clog2(CTX)-1:0] ap_pos;
  logic ap_kind;
  logic [63:0] c_dec_vectors, c_rd_cycles, c_words_rd_i;
  ss_kv_cache #(.CTX(CTX), .N_STREAMS(2), .AW(AW), .FD(FD), .MAXB(MAXB)) u_kv (
    .clk(clk), .rst(rst), .mode(mode),
    .ap_start(ap_start), .ap_stream(ap_kind), .ap_pos(ap_pos), .ap_vec(ap_vec), .ap_busy(ap_busy), .ap_done(ap_done),
    .rd_start(att_req), .rd_stream(att_kind), .rd_count(n_ctx), .rd_valid(rd_valid), .rd_ready(rd_ready),
    .rd_vec(rd_vec), .rd_active(rd_active),
    .mrq_valid(mrq_valid), .mrq_ready(mrq_ready), .mrq_addr(mrq_addr), .mrq_len(mrq_len),
    .mrs_valid(mrs_valid), .mrs_data(mrs_data),
    .mw_valid(mw_valid), .mw_ready(mw_ready), .mw_addr(mw_addr), .mw_data(mw_data), .mw_strb(mw_strb),
    .c_words_rd(kv_words_rd), .c_rd_bursts(kv_rd_bursts), .c_words_wr(kv_words_wr), .c_bytes_wr(kv_bytes_wr),
    .c_logical_wr(kv_logical_wr), .c_logical_rd(kv_logical_rd), .c_rd_stall(kv_rd_stall),
    .c_comp_cycles(kv_comp_cycles), .c_append_cycles(kv_append_cycles), .c_dec_vectors(c_dec_vectors),
    .c_rd_cycles(c_rd_cycles), .phys_bytes(kv_phys_bytes));
  ss_attention #(.CTX(CTX), .EXP_INIT(EXP_INIT)) u_att (
    .clk(clk), .rst(rst), .start(att_start), .n_ctx(n_ctx), .q0(q0), .q1(q1), .busy(att_busy), .done(att_done),
    .kv_req(att_req), .kv_kind(att_kind), .kv_valid(rd_valid), .kv_ready(rd_ready), .kv_vec(rd_vec),
    .o_valid(o_valid), .o_idx(oi), .o_val(oval), .cnt_kpass(ck), .cnt_vpass(cv));
  logic [15:0] o_mem [0:63];
  always_ff @(posedge clk) if (o_valid) o_mem[oi] <= oval;
  assign o_val = o_mem[o_idx];

  // ---------------- sequencer ----------------
  localparam logic [2:0] S_IDLE = 0, S_APP = 1, S_WAIT = 2, S_Q = 3, S_ATT = 4, S_DONE = 5;
  logic [2:0] st;
  logic [$clog2(CTX):0] t;
  logic qsel;
  assign busy = (st != S_IDLE);
  assign amp_sel = (st == S_Q) ? amp_q : (ap_kind ? amp_v : amp_k);
  always_ff @(posedge clk) begin
    ap_start <= 1'b0; att_start <= 1'b0; done <= 1'b0;
    if (rst) begin
      st <= S_IDLE; c_fill <= '0; c_attn <= '0;
    end else begin
      if (st == S_APP || st == S_WAIT) c_fill <= c_fill + 1;
      if (st == S_ATT) c_attn <= c_attn + 1;
      case (st)
        S_IDLE: if (start) begin
          s <= seed; t <= '0; ap_kind <= 1'b0; c_fill <= '0; c_attn <= '0;
          st <= (n_ctx == 0) ? S_DONE : S_APP;
        end
        S_APP: begin                                  // generate + append one vector
          ap_vec <= gvec; s <= s_next; ap_pos <= t[$clog2(CTX)-1:0]; ap_start <= 1'b1; st <= S_WAIT;
        end
        S_WAIT: if (ap_done) begin
          if (ap_kind) begin
            ap_kind <= 1'b0; t <= t + 1'b1;
            if (t + 1 == n_ctx) begin st <= S_Q; qsel <= 1'b0; end
            else st <= S_APP;
          end else begin ap_kind <= 1'b1; st <= S_APP; end
        end
        S_Q: begin
          if (!qsel) begin q0 <= gvec; s <= s_next; qsel <= 1'b1; end
          else begin q1 <= gvec; s <= s_next; att_start <= 1'b1; st <= S_ATT; end
        end
        S_ATT: if (att_done) st <= S_DONE;
        S_DONE: begin done <= 1'b1; st <= S_IDLE; end
        default: st <= S_IDLE;
      endcase
    end
  end
  assign c_kpass = 64'(ck);
  assign c_vpass = 64'(cv);
endmodule
