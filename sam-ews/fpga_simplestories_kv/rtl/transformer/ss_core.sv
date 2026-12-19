// ss_core: SimpleStories-V2-1.25M inference sequencer.
//
// Owns the activation buffers and sequences the shared compute units:
//   X   [128]  residual stream                 Q1.14
//   H   [128]  RMSNorm output                  Q4.11 (Q5.10 for the final norm)
//   QKV [256]  q (4 heads) | k (2 heads) | v (2 heads)
//   ATT [128]  attention head outputs          Q2.13
//   GU  [682]  gate | up                       Q3.12
//   A   [352]  SwiGLU output (341..351 = 0)    Q3.12
//
// Per token at position p (sequential prefill, then on-chip greedy decode):
//   X = embed(tok)
//   for l in 0..3:
//     H = rmsnorm(X, g1_l); QKV = Wqkv_l H; rope(q, k, p)
//     cache.append(K_h, V_h at p) for h = 0, 1          (compression happens here)
//     ATT[g] = attention(q_{2g}, q_{2g+1}, K/V_g[0..p]) for g = 0, 1
//     X += Wo_l ATT; H = rmsnorm(X, g2_l); GU = Wgu_l H; A = swiglu(GU); X += Wd_l A
//   if logits needed: H = rmsnorm(X, g_final); tok = argmax(E H)
// Logits are skipped for all prompt tokens except the last.
module ss_core #(
  parameter int CTX = 512,
  parameter     LUT_DIR = ""
) (
  input  logic               clk,
  input  logic               rst,
  // control
  input  logic               start,
  input  logic [2:0]         mode,
  input  logic [9:0]         n_prompt,     // 1..CTX
  input  logic [9:0]         n_gen,        // 1..
  input  logic               stop_eos,
  output logic               busy,
  output logic               done,
  output logic [2:0]         status,       // 0 ok, 1 context overflow, 2 bad args
  // prompt tokens (latency-1 memory)
  output logic [9:0]         pr_addr,
  input  logic [15:0]        pr_data,
  // generated tokens
  output logic               out_we,
  output logic [9:0]         out_addr,
  output logic [15:0]        out_tok,
  output logic [31:0]        out_cyc,      // cycle stamp at emission
  // weight memory (256-bit, latency 1)
  output logic               w_re,
  output logic [15:0]        w_addr,
  input  logic [255:0]       w_data,
  // rowscale memory
  output logic               rs_re,
  output logic [13:0]        rs_addr,
  input  logic [31:0]        rs_data,
  // gamma memory
  output logic               g_re,
  output logic [10:0]        g_addr,
  input  logic [15:0]        g_data,
  // KV cache controller
  output logic               ap_start,
  output logic [3:0]         ap_stream,
  output logic [$clog2(CTX)-1:0] ap_pos,
  output logic [511:0]       ap_vec,
  input  logic               ap_done,
  output logic               rd_start,
  output logic [3:0]         rd_stream,
  output logic [$clog2(CTX):0] rd_count,
  input  logic               rd_valid,
  output logic               rd_ready,
  input  logic [511:0]       rd_vec,
  // performance counters
  output logic [31:0]        c_total, c_prefill, c_decode,
  output logic [31:0]        c_mvu, c_logits, c_norm, c_rope, c_append, c_attn, c_swiglu, c_emb,
  output logic [9:0]         n_out,
  // debug/trace (simulation)
  output logic               dbg_evt,
  output logic [7:0]         dbg_code,
  output logic [9:0]         dbg_pos
);
`include "ss_params.svh"
`include "ss_func.svh"

  // ------------------------------------------------------------ buffers --
  // Buffers read by the MVU (and the attention / cache ports) are organised as 512-bit
  // chunks of 32 elements (one chunk = one MVU input word = one attention head).
  logic signed [15:0] X [0:127];        // element-addressed
  logic [511:0]       Hc [0:3];
  wire  [511:0]       QKVc [0:7];       // chunks 0-3 q heads, 4-5 k heads, 6-7 v heads
  logic [511:0]       ATTc [0:3];
  logic signed [15:0] GU [0:681];       // element-addressed
  logic [511:0]       Ac [0:10];

  // ------------------------------------------------------------ states --
  localparam logic [4:0]
    S_IDLE = 0, S_TOK = 1, S_TOKW = 2, S_EMB = 3, S_EMBW = 4, S_N1 = 5, S_QKV = 6, S_ROPE = 7,
    S_APP = 8, S_ATT = 9, S_O = 10, S_N2 = 11, S_GU = 12, S_SWI = 13, S_D = 14, S_NF = 15,
    S_LOG = 16, S_EMIT = 17, S_DONE = 18, S_EMB_DRAIN = 19;
  logic [4:0] st;
  logic       go;            // 1-cycle start pulse for the unit owned by the current state
  logic [1:0] layer;
  logic [1:0] sub;           // append index / attention group
  logic [9:0] pos;           // current token position
  logic [9:0] gcount;        // tokens generated
  logic [15:0] tok;
  logic        need_logits;
  logic [2:0]  mode_r;

  // ------------------------------------------------------------ MVU --
  localparam logic [1:0] SRC_H = 0, SRC_ATT = 1, SRC_A = 2;
  localparam logic [1:0] DST_QKV = 0, DST_XADD = 1, DST_GU = 2, DST_ARGMAX = 3;
  logic        mvu_start, mvu_busy, mvu_done;
  logic [15:0] mvu_wbase;
  logic [13:0] mvu_rsbase;
  logic [12:0] mvu_rows;
  logic [3:0]  mvu_chunks;
  logic [1:0]  src_sel, dst_sel;
  logic [1:0]  dst_r, src_r;
  logic [3:0]  xci;
  logic [511:0] xchunk;
  logic        mvu_wre, mvu_rsre;
  logic [15:0] mvu_waddr;
  logic [13:0] mvu_rsaddr;
  logic        y_valid;
  logic [12:0] y_row;
  logic signed [31:0] y32;
  logic signed [15:0] y16;

  always @* begin
    case (src_sel)
      SRC_H:   xchunk = Hc[xci[1:0]];
      SRC_ATT: xchunk = ATTc[xci[1:0]];
      default: xchunk = Ac[xci];
    endcase
  end

  ss_mvu u_mvu (.clk(clk), .rst(rst), .start(mvu_start), .w_base(mvu_wbase), .rs_base(mvu_rsbase),
    .n_rows(mvu_rows), .n_chunks(mvu_chunks), .busy(mvu_busy), .done(mvu_done),
    .x_chunk_idx(xci), .x_chunk(xchunk), .w_re(mvu_wre), .w_addr(mvu_waddr), .w_data(w_data),
    .rs_re(mvu_rsre), .rs_addr(mvu_rsaddr), .rs_data(rs_data),
    .y_valid(y_valid), .y_row(y_row), .y_val32(y32), .y_val16(y16));

  // ------------------------------------------------------------ RMSNorm --
  logic       nrm_start, nrm_busy, nrm_done, nrm_yv;
  logic [10:0] nrm_gbase;
  logic [4:0]  nrm_fout;
  logic [6:0]  nrm_xi, nrm_yi;
  logic signed [15:0] nrm_y;
  ss_rmsnorm #(.RSQRT_INIT({LUT_DIR, "rsqrt_lut.hex"})) u_norm (
    .clk(clk), .rst(rst), .start(nrm_start), .g_base(nrm_gbase), .f_out(nrm_fout),
    .busy(nrm_busy), .done(nrm_done), .x_idx(nrm_xi), .x_val(X[nrm_xi]),
    .g_re(g_re), .g_addr(g_addr), .g_data(g_data), .y_valid(nrm_yv), .y_idx(nrm_yi), .y_val(nrm_y));

  // ------------------------------------------------------------ RoPE --
  logic rope_start, rope_busy, rope_done, rope_wv;
  logic [7:0] rope_ra, rope_rb, rope_wa, rope_wb;
  logic signed [15:0] rope_va, rope_vb;
  // U55C: decode each write by head and 16-bit lane. Local enables
  // replace three variable part-select writes to 512-bit words.
  // RoPE always pairs lane i with i+16 and never touches the V heads.
  // The MVU finishes before RoPE starts. The two data buses are shared,
  // but each bank has a local write enable. Keep QKVc as a read-only view
  // for the existing wide attention/cache ports and simulation traces.
  wire mvu_qkv = y_valid && (dst_r == DST_QKV);
  wire [15:0] qk_low_data  = rope_wv ? rope_va : y16;
  wire [15:0] qk_high_data = rope_wv ? rope_vb : y16;
  wire signed [15:0] rope_low [0:7], rope_high [0:7];
  for (genvar h = 0; h < 8; h++) begin : g_qkv_head
    logic [15:0] low_bank [0:15], high_bank [0:15];
    wire mvu_head = mvu_qkv && (y_row[7:5] == h);
    wire rope_head = (h < 6) && rope_wv && (rope_wa[7:5] == h);
    for (genvar i = 0; i < 16; i++) begin : g_pair
      wire mvu_lane = mvu_head && (y_row[3:0] == i);
      wire write_low  = (mvu_lane && !y_row[4]) || (rope_head && rope_wa[3:0] == i);
      wire write_high = (mvu_lane &&  y_row[4]) || (rope_head && rope_wb[3:0] == i);
      always_ff @(posedge clk) begin
        if (!rst && write_low)  low_bank[i]  <= (h < 6) ? qk_low_data  : y16;
        if (!rst && write_high) high_bank[i] <= (h < 6) ? qk_high_data : y16;
      end
      assign QKVc[h][i*16 +: 16]       = low_bank[i];
      assign QKVc[h][(16+i)*16 +: 16]  = high_bank[i];
    end
    assign rope_low[h]  = (h < 6) ? low_bank[rope_ra[3:0]]  : 16'b0;
    assign rope_high[h] = (h < 6) ? high_bank[rope_rb[3:0]] : 16'b0;
  end

  ss_rope #(.ROPE_INIT({LUT_DIR, "rope_lut.hex"}), .MAXPOS(512)) u_rope (
    .clk(clk), .rst(rst), .start(rope_start), .pos(pos[8:0]), .busy(rope_busy), .done(rope_done),
    .ra_idx(rope_ra), .ra_val(rope_low[rope_ra[7:5]]),
    .rb_idx(rope_rb), .rb_val(rope_high[rope_rb[7:5]]),
    .w_valid(rope_wv), .wa_idx(rope_wa), .wa_val(rope_va), .wb_idx(rope_wb), .wb_val(rope_vb));

  // ------------------------------------------------------------ SwiGLU --
  logic swi_start, swi_busy, swi_done, swi_wv;
  logic [9:0] swi_rg, swi_ru;
  logic [8:0] swi_wi;
  logic signed [15:0] swi_wval;
  ss_swiglu #(.SIG_INIT({LUT_DIR, "sigmoid_lut.hex"})) u_swi (
    .clk(clk), .rst(rst), .start(swi_start), .busy(swi_busy), .done(swi_done),
    .rg_idx(swi_rg), .rg_val(GU[swi_rg]), .ru_idx(swi_ru), .ru_val(GU[swi_ru]),
    .w_valid(swi_wv), .w_idx(swi_wi), .w_val(swi_wval));

  // ------------------------------------------------------------ attention --
  logic att_start, att_busy, att_done, att_req, att_kind, att_ov;
  logic [5:0] att_oi;
  logic signed [15:0] att_oval;
  logic [511:0] q0bus, q1bus;
  logic [31:0] att_ck, att_cv;
  assign q0bus = QKVc[{1'b0, sub[0], 1'b0}];     // q head 2g
  assign q1bus = QKVc[{1'b0, sub[0], 1'b1}];     // q head 2g+1
  ss_attention #(.CTX(CTX), .EXP_INIT({LUT_DIR, "exp2_lut.hex"})) u_att (
    .clk(clk), .rst(rst), .start(att_start), .n_ctx(($clog2(CTX)+1)'(pos + 1'b1)), .q0(q0bus), .q1(q1bus),
    .busy(att_busy), .done(att_done), .kv_req(att_req), .kv_kind(att_kind),
    .kv_valid(rd_valid), .kv_ready(rd_ready), .kv_vec(rd_vec),
    .o_valid(att_ov), .o_idx(att_oi), .o_val(att_oval), .cnt_kpass(att_ck), .cnt_vpass(att_cv));
  assign rd_start  = att_req;
  assign rd_stream = {layer, sub[0], att_kind};
  assign rd_count  = ($clog2(CTX)+1)'(pos + 1'b1);

  // U55C v4 candidate. Each full head arrives in lane order 0..31.
  // Use four fixed destinations. After 32 writes the first sample is
  // in bits 15:0. The output projection starts only after both pairs.
  // BEGIN attention banks
  for (genvar h = 0; h < 4; h++) begin : g_attention_bank
    always_ff @(posedge clk) begin
      if (!rst && att_ov && {sub[0], att_oi[5]} == h[1:0])
        ATTc[h] <= {att_oval, ATTc[h][511:16]};
    end
  end
  // END attention banks

  // ------------------------------------------------------------ KV append --
  // sub: 0 = K head 0, 1 = K head 1, 2 = V head 0, 3 = V head 1
  assign ap_vec = QKVc[{1'b1, sub[1], sub[0]}];  // 4 + h (K) or 6 + h (V)
  assign ap_stream = {layer, sub[0], sub[1]};
  assign ap_pos    = pos[$clog2(CTX)-1:0];

  // ------------------------------------------------------------ embedding --
  // e[k] = sat16(rsr(Wemb_q[tok][k] * M[tok], S[tok])), serial over k with 1-cycle memory latency
  logic [7:0] ek;              // element counter (issue side)
  logic       e_v; logic [6:0] e_k;
  logic [31:0] e_rs;
  // U55C v3: separate the BRAM output, byte selection, signed multiply,
  // rounding, shift and saturation. The row scale stays fixed until the
  // pipeline is empty. Tags keep the X address aligned with each result.
  logic [5:0] emb_valid;
  logic [6:0] emb_tag [0:5];
  logic [255:0] emb_word;
  logic signed [7:0] emb_byte;
  logic signed [32:0] emb_product;
  logic signed [63:0] emb_bias, emb_biased, emb_scaled;
  logic signed [15:0] emb_value;
  always_ff @(posedge clk) begin
    emb_valid <= rst ? '0 : {emb_valid[4:0], e_v};
    emb_tag[0] <= e_k;
    for (int j=1; j<6; j++) emb_tag[j] <= emb_tag[j-1];
    if (e_v) emb_word <= w_data;
    emb_byte <= $signed(emb_word[{emb_tag[0][4:0],3'd0} +: 8]);
    emb_product <= emb_byte * $signed({1'b0,e_rs[23:0]});
    // Same signed rsr64 rule, including its zero-shift case.
    emb_bias <= e_rs[30:24] == 0 ? 64'sd0 : 64'sd1 <<< (e_rs[30:24] - 7'd1);
    emb_biased <= 64'(emb_product) + emb_bias;
    emb_scaled <= emb_biased >>> e_rs[30:24];
    emb_value <= sat16(emb_scaled);
  end
  logic        emb_wre;
  logic [15:0] emb_waddr;
  assign emb_wre   = (st == S_EMB);
  assign emb_waddr = EMB_WORD_BASE[15:0] + {tok[13:0], 2'b00} + {14'd0, ek[6:5]};

  // ------------------------------------------------------------ memory muxes --
  assign w_re    = (st == S_EMB) ? emb_wre : mvu_wre;
  assign w_addr  = (st == S_EMB) ? emb_waddr : mvu_waddr;
  assign rs_re   = (st == S_EMBW || st == S_EMB) ? 1'b1 : mvu_rsre;
  assign rs_addr = (st == S_EMBW || st == S_EMB) ? EMB_ROW_BASE[13:0] + tok[13:0] : mvu_rsaddr;
  assign pr_addr = pos;

  // ------------------------------------------------------------ argmax --
  logic signed [31:0] best_val;
  logic [12:0]        best_idx;

  assign busy = (st != S_IDLE);

  // ------------------------------------------------------------ sequencer --
  always @* begin
    mvu_start = 1'b0; nrm_start = 1'b0; rope_start = 1'b0; swi_start = 1'b0; att_start = 1'b0; ap_start = 1'b0;
    mvu_wbase = '0; mvu_rsbase = '0; mvu_rows = '0; mvu_chunks = 4'd4; src_sel = SRC_H; dst_sel = DST_QKV;
    nrm_gbase = '0; nrm_fout = F_H[4:0];
    case (st)
      S_N1:  begin nrm_start = go; nrm_gbase = {layer, 8'd0}; end
      S_N2:  begin nrm_start = go; nrm_gbase = {layer, 8'd0} + 11'd128; end
      S_NF:  begin nrm_start = go; nrm_gbase = GAMMA_FINAL[10:0]; nrm_fout = F_HF[4:0]; end
      S_QKV: begin mvu_start = go; mvu_wbase = layer * LAYER_WORDS + OFF_QKV; mvu_rsbase = layer * LAYER_ROWS + ROFF_QKV;
                   mvu_rows = 13'd256; src_sel = SRC_H; dst_sel = DST_QKV; end
      S_O:   begin mvu_start = go; mvu_wbase = layer * LAYER_WORDS + OFF_O; mvu_rsbase = layer * LAYER_ROWS + ROFF_O;
                   mvu_rows = 13'd128; src_sel = SRC_ATT; dst_sel = DST_XADD; end
      S_GU:  begin mvu_start = go; mvu_wbase = layer * LAYER_WORDS + OFF_GU; mvu_rsbase = layer * LAYER_ROWS + ROFF_GU;
                   mvu_rows = 13'(2 * D_FF); src_sel = SRC_H; dst_sel = DST_GU; end
      S_D:   begin mvu_start = go; mvu_wbase = layer * LAYER_WORDS + OFF_D; mvu_rsbase = layer * LAYER_ROWS + ROFF_D;
                   mvu_rows = 13'd128; mvu_chunks = 4'(D_FF_PAD / 32); src_sel = SRC_A; dst_sel = DST_XADD; end
      S_LOG: begin mvu_start = go; mvu_wbase = EMB_WORD_BASE[15:0]; mvu_rsbase = EMB_ROW_BASE[13:0];
                   mvu_rows = 13'(VOCAB); src_sel = SRC_H; dst_sel = DST_ARGMAX; end
      S_ROPE: rope_start = go;
      S_SWI:  swi_start = go;
      S_ATT:  att_start = go;
      S_APP:  ap_start = go;
      default: ;
    endcase
  end

  // keep MVU source/destination selection stable while it streams (outputs lag the command)
  always_ff @(posedge clk) if (mvu_start) begin dst_r <= dst_sel; src_r <= src_sel; end

  always_ff @(posedge clk) begin
    go      <= 1'b0;
    done    <= 1'b0;
    out_we  <= 1'b0;
    dbg_evt <= 1'b0;
    e_v     <= 1'b0;
    if (rst) begin
      st <= S_IDLE; status <= '0;
      c_total <= '0; c_prefill <= '0; c_decode <= '0; c_mvu <= '0; c_logits <= '0; c_norm <= '0;
      c_rope <= '0; c_append <= '0; c_attn <= '0; c_swiglu <= '0; c_emb <= '0; n_out <= '0;
      for (int i = 0; i < 11; i++) Ac[i] <= '0;
    end else begin
      // ---------------- buffer write ports (independent of state) ----------------
      if (nrm_yv) Hc[nrm_yi[6:5]][{nrm_yi[4:0], 4'd0} +: 16] <= nrm_y;
      if (swi_wv) Ac[swi_wi[8:5]][{swi_wi[4:0], 4'd0} +: 16] <= swi_wval;
      if (y_valid) begin
        case (dst_r)
          DST_QKV:  ;  // g_qkv_head owns the banked writes above
          DST_GU:   GU[y_row[9:0]] <= y16;
          DST_XADD: X[y_row[6:0]] <= sat16(64'($signed(X[y_row[6:0]])) + 64'(y16));
          DST_ARGMAX: if (y_row == 0 || y32 > best_val) begin best_val <= y32; best_idx <= y_row; end
        endcase
      end
      if (emb_valid[5]) X[emb_tag[5]] <= emb_value;

      // ---------------- performance counters ----------------
      if (st != S_IDLE) begin
        c_total <= c_total + 1;
        if (gcount == 0) c_prefill <= c_prefill + 1; else c_decode <= c_decode + 1;
      end
      if (mvu_busy) begin if (dst_r == DST_ARGMAX) c_logits <= c_logits + 1; else c_mvu <= c_mvu + 1; end
      if (st == S_N1 || st == S_N2 || st == S_NF) c_norm <= c_norm + 1;
      if (st == S_ROPE) c_rope <= c_rope + 1;
      if (st == S_APP)  c_append <= c_append + 1;
      if (st == S_ATT)  c_attn <= c_attn + 1;
      if (st == S_SWI)  c_swiglu <= c_swiglu + 1;
      if (st == S_EMB || st == S_EMBW || st == S_EMB_DRAIN || st == S_TOK || st == S_TOKW) c_emb <= c_emb + 1;

      // ---------------- sequencer ----------------
      case (st)
        S_IDLE: if (start) begin
          mode_r <= mode; pos <= '0; gcount <= '0; n_out <= '0; status <= '0;
          c_total <= '0; c_prefill <= '0; c_decode <= '0; c_mvu <= '0; c_logits <= '0; c_norm <= '0;
          c_rope <= '0; c_append <= '0; c_attn <= '0; c_swiglu <= '0; c_emb <= '0;
          if (n_prompt == 0 || n_gen == 0 || n_prompt > CTX) begin status <= 3'd2; st <= S_DONE; end
          else st <= S_TOK;
        end
        S_TOK: begin                               // prompt read issued (pr_addr = pos)
          if (pos >= CTX) begin status <= 3'd1; st <= S_DONE; end
          else st <= S_TOKW;
        end
        S_TOKW: begin
          if (pos < n_prompt) tok <= pr_data;
          need_logits <= (pos >= n_prompt - 1);
          ek <= '0; st <= S_EMBW;
        end
        S_EMBW: st <= S_EMB;                       // rowscale read in flight
        S_EMB: begin
          if (ek == 0) e_rs <= rs_data;
          e_v <= 1'b1; e_k <= ek[6:0];
          ek <= ek + 1'b1;
          if (ek == 127) st <= S_EMB_DRAIN;
        end
        // Start RMSNorm only once the last embedding value reaches X.
        S_EMB_DRAIN: if (emb_valid[5] && emb_tag[5] == 127) begin
          st <= S_N1; go <= 1'b1; layer <= '0; dbg_evt <= 1'b1; dbg_code <= 8'h01;
        end
        S_N1:   if (nrm_done) begin st <= S_QKV; go <= 1'b1; dbg_evt <= 1'b1; dbg_code <= {layer, 6'h02}; end
        S_QKV:  if (mvu_done) begin st <= S_ROPE; go <= 1'b1; dbg_evt <= 1'b1; dbg_code <= {layer, 6'h03}; end
        S_ROPE: if (rope_done) begin st <= S_APP; go <= 1'b1; sub <= '0; dbg_evt <= 1'b1; dbg_code <= {layer, 6'h04}; end
        S_APP:  if (ap_done) begin
          go <= 1'b1;
          if (sub == 3) begin st <= S_ATT; sub <= '0; end
          else sub <= sub + 1'b1;
        end
        S_ATT:  if (att_done) begin
          go <= 1'b1;
          if (sub[0]) begin st <= S_O; dbg_evt <= 1'b1; dbg_code <= {layer, 6'h05}; end
          sub <= sub + 1'b1;
        end
        S_O:    if (mvu_done) begin st <= S_N2;  go <= 1'b1; dbg_evt <= 1'b1; dbg_code <= {layer, 6'h06}; end
        S_N2:   if (nrm_done) begin st <= S_GU;  go <= 1'b1; dbg_evt <= 1'b1; dbg_code <= {layer, 6'h07}; end
        S_GU:   if (mvu_done) begin st <= S_SWI; go <= 1'b1; dbg_evt <= 1'b1; dbg_code <= {layer, 6'h08}; end
        S_SWI:  if (swi_done) begin st <= S_D;   go <= 1'b1; dbg_evt <= 1'b1; dbg_code <= {layer, 6'h09}; end
        S_D:    if (mvu_done) begin
          go <= 1'b1; dbg_evt <= 1'b1; dbg_code <= {layer, 6'h0a};
          if (layer != 3) begin layer <= layer + 1'b1; st <= S_N1; end
          else if (need_logits) st <= S_NF;
          else begin pos <= pos + 1'b1; st <= S_TOK; end
        end
        S_NF:   if (nrm_done) begin st <= S_LOG; go <= 1'b1; dbg_evt <= 1'b1; dbg_code <= 8'h0b; end
        S_LOG:  if (mvu_done) st <= S_EMIT;
        S_EMIT: begin                              // best_* final (last row written with done)
          out_we <= 1'b1; out_addr <= gcount; out_tok <= {3'd0, best_idx}; out_cyc <= c_total;
          gcount <= gcount + 1'b1; n_out <= n_out + 1'b1;
          tok <= {3'd0, best_idx};
          dbg_evt <= 1'b1; dbg_code <= 8'h0c;
          if (gcount + 1 == n_gen || (stop_eos && best_idx == 13'd1)) st <= S_DONE;
          else begin pos <= pos + 1'b1; st <= S_TOK; end
        end
        S_DONE: begin done <= 1'b1; st <= S_IDLE; end
        default: st <= S_IDLE;
      endcase
    end
  end
  assign dbg_pos = pos;
endmodule
