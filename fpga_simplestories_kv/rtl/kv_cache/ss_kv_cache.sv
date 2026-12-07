// ss_kv_cache: mode-independent KV-cache controller.
//
// * N_STREAMS streams, s = (layer * N_KV + kv_head) * 2 + kind (kind 0 = K, 1 = V).
//   Even streams use the key codec, odd streams the value codec of `mode`.
// * Dense packed layout in 16-byte words (identical to kv_quantization.CacheLayout):
//     data plane : base_d(s) = sum_{s'<s} CTX * DW(codec s')   [words]
//                  vector t  -> words base_d(s) + t*DW .. + DW-1
//     meta plane : base_m(s) = 16*total_data_words + sum_{s'<s} CTX * MB(codec s')   [bytes]
//                  vector t  -> bytes base_m(s) + t*MB .. + MB-1 (never crosses a word)
// * Append: compress (ss_kv_compress) then write DW full words + one byte-strobed meta word.
// * Read stream: streams vectors 0..count-1 of one stream through the decompressor;
//   memory requests are bursts of contiguous words (credit-limited by the response FIFO),
//   so data words are fetched back to back and one metadata word every 16/MB vectors.
// * Generic word-memory port (request/response, in-order). ss_kv_mem_bram adapts it to
//   on-chip BRAM/URAM; the U55C kernel can adapt it to an HBM AXI master.
module ss_kv_cache #(
  parameter int CTX       = 512,
  parameter int N_STREAMS = 16,
  parameter int AW        = 16,         // word address width
  parameter int FD        = 8,          // response FIFO depth (words); >= memory latency for full rate
  parameter int MAXB      = 16          // maximum read burst length (words)
) (
  input  logic               clk,
  input  logic               rst,
  input  logic [2:0]         mode,
  // append
  input  logic               ap_start,
  input  logic [$clog2(N_STREAMS)-1:0] ap_stream,
  input  logic [$clog2(CTX)-1:0]       ap_pos,
  input  logic [511:0]       ap_vec,
  output logic               ap_busy,
  output logic               ap_done,
  // read stream
  input  logic               rd_start,
  input  logic [$clog2(N_STREAMS)-1:0] rd_stream,
  input  logic [$clog2(CTX):0]         rd_count,
  output logic               rd_valid,
  input  logic               rd_ready,
  output logic [511:0]       rd_vec,
  output logic               rd_active,
  // word memory: read request / in-order response
  output logic               mrq_valid,
  input  logic               mrq_ready,
  output logic [AW-1:0]      mrq_addr,
  output logic [7:0]         mrq_len,          // burst length in words (1..MAXB)
  input  logic               mrs_valid,
  input  logic [127:0]       mrs_data,
  // word memory: write
  output logic               mw_valid,
  input  logic               mw_ready,
  output logic [AW-1:0]      mw_addr,
  output logic [127:0]       mw_data,
  output logic [15:0]        mw_strb,
  // profiling counters (cleared by rst)
  output logic [63:0]        c_words_rd,       // physical 16-byte words read
  output logic [63:0]        c_rd_bursts,      // read transactions (bursts) issued
  output logic [63:0]        c_words_wr,       // physical word write transactions
  output logic [63:0]        c_bytes_wr,       // bytes actually written (strobe count)
  output logic [63:0]        c_logical_wr,     // logical (packed) bytes appended
  output logic [63:0]        c_logical_rd,     // logical bytes delivered to attention
  output logic [63:0]        c_rd_stall,       // cycles attention was ready but no vector valid
  output logic [63:0]        c_comp_cycles,    // compressor busy cycles
  output logic [63:0]        c_append_cycles,  // total append latency (compress + write)
  output logic [63:0]        c_dec_vectors,    // vectors decompressed
  output logic [63:0]        c_rd_cycles,      // cycles with a read stream active
  output logic [AW+5:0]      phys_bytes        // physically allocated bytes for this mode
);
  // ------------------------------------------------------------ layout --
  function automatic logic [2:0] kcodec(input logic [2:0] md);
    case (md) 3'd5: kcodec = 3'd1; 3'd6: kcodec = 3'd2; default: kcodec = (md > 3'd6) ? 3'd0 : md; endcase
  endfunction
  function automatic logic [2:0] vcodec(input logic [2:0] md);
    case (md) 3'd5: vcodec = 3'd2; 3'd6: vcodec = 3'd1; default: vcodec = (md > 3'd6) ? 3'd0 : md; endcase
  endfunction
  function automatic logic [2:0] dw_of(input logic [2:0] c);
    case (c) 3'd0: dw_of = 3'd4; 3'd1: dw_of = 3'd2; default: dw_of = 3'd1; endcase
  endfunction
  function automatic logic [1:0] dwsh_of(input logic [2:0] c);
    case (c) 3'd0: dwsh_of = 2'd2; 3'd1: dwsh_of = 2'd1; default: dwsh_of = 2'd0; endcase
  endfunction
  function automatic logic [2:0] persh_of(input logic [2:0] c);     // log2(16 / MB)
    case (c) 3'd1, 3'd2: persh_of = 3'd3; 3'd3: persh_of = 3'd1; default: persh_of = 3'd4; endcase
  endfunction
  function automatic logic [3:0] mb_of(input logic [2:0] c);
    case (c) 3'd0: mb_of = 4'd0; 3'd1, 3'd2: mb_of = 4'd2; 3'd3: mb_of = 4'd8; default: mb_of = 4'd1; endcase
  endfunction

  logic [2:0] ck, cv;
  logic [2:0] dwk, dwv;
  logic [3:0] mbk, mbv;
  always @* begin
    ck = kcodec(mode); cv = vcodec(mode);
    dwk = dw_of(ck); dwv = dw_of(cv); mbk = mb_of(ck); mbv = mb_of(cv);
  end
  logic [AW+5:0] data_words_total, meta_bytes_total;
  assign data_words_total = (N_STREAMS / 2) * CTX * ({1'b0, dwk} + {1'b0, dwv});
  assign meta_bytes_total = (N_STREAMS / 2) * CTX * ({1'b0, mbk} + {1'b0, mbv});
  assign phys_bytes = (data_words_total << 4) + meta_bytes_total;

  function automatic logic [AW+5:0] base_d(input logic [$clog2(N_STREAMS)-1:0] s,
                                           input logic [2:0] dk, input logic [2:0] dv);
    base_d = (s >> 1) * CTX * ({1'b0, dk} + {1'b0, dv}) + (s[0] ? CTX * dk : 0);
  endfunction
  function automatic logic [AW+7:0] base_m(input logic [$clog2(N_STREAMS)-1:0] s,
                                           input logic [3:0] mk, input logic [3:0] mv,
                                           input logic [AW+5:0] dtot);
    base_m = {dtot, 4'd0} + (s >> 1) * CTX * ({1'b0, mk} + {1'b0, mv}) + (s[0] ? CTX * mk : 0);
  endfunction

  // ------------------------------------------------------------ append --
  logic comp_start, comp_busy, comp_done;
  logic [511:0] comp_data; logic [63:0] comp_meta;
  logic [2:0] a_codec, a_codec_hold;
  logic [511:0] a_vec;
  ss_kv_compress u_comp (.clk(clk), .rst(rst), .start(comp_start), .codec(a_codec_hold), .vec(a_vec),
                         .busy(comp_busy), .done(comp_done), .data(comp_data), .meta(comp_meta));

  localparam logic [1:0] A_IDLE = 0, A_COMP = 1, A_WDATA = 2, A_WMETA = 3;
  logic [1:0]  ast;
  logic [$clog2(N_STREAMS)-1:0] a_s;
  logic [$clog2(CTX)-1:0] a_pos;
  logic [2:0]  a_w, a_dw;
  logic [3:0]  a_mb;
  logic [AW-1:0] a_daddr;
  logic [AW+7:0] a_mbyte;
  assign ap_busy = (ast != A_IDLE);
  assign a_codec = ap_stream[0] ? cv : ck;

  always @* begin
    mw_valid = 1'b0; mw_addr = '0; mw_data = '0; mw_strb = '0;
    if (ast == A_WDATA) begin
      mw_valid = 1'b1; mw_addr = a_daddr + a_w; mw_data = comp_data[a_w*128 +: 128]; mw_strb = 16'hffff;
    end else if (ast == A_WMETA) begin
      mw_valid = 1'b1; mw_addr = a_mbyte[AW+3:4];
      mw_data  = {64'd0, comp_meta} << {a_mbyte[3:0], 3'd0};
      mw_strb  = 16'((17'd1 << a_mb) - 1) << a_mbyte[3:0];
    end
  end

  always_ff @(posedge clk) begin
    comp_start <= 1'b0;
    ap_done    <= 1'b0;
    if (rst) begin
      ast <= A_IDLE;
    end else begin
      case (ast)
        A_IDLE: if (ap_start) begin
          a_s <= ap_stream; a_pos <= ap_pos; a_vec <= ap_vec; a_codec_hold <= a_codec;
          comp_start <= 1'b1; ast <= A_COMP;
          a_dw <= dw_of(a_codec); a_mb <= mb_of(a_codec);
        end
        A_COMP: if (comp_done) begin
          a_w <= '0;
          a_daddr <= AW'(base_d(a_s, dwk, dwv) + a_pos * a_dw);
          a_mbyte <= base_m(a_s, mbk, mbv, data_words_total) + a_pos * a_mb;
          ast <= A_WDATA;
        end
        A_WDATA: if (mw_ready) begin
          a_w <= a_w + 1'b1;
          if (a_w == a_dw - 1) begin
            if (a_mb == 0) begin ast <= A_IDLE; ap_done <= 1'b1; end
            else ast <= A_WMETA;
          end
        end
        A_WMETA: if (mw_ready) begin ast <= A_IDLE; ap_done <= 1'b1; end
      endcase
    end
  end

  // ------------------------------------------------------------ read --
  // Burst request generator. Each request is (mrq_addr, mrq_len) contiguous 16-byte words:
  //  * one metadata word (len 1) whenever vector q_t starts a new metadata word, else
  //  * one data burst for vectors q_t .. q_t+k-1, with k limited by the remaining count,
  //    the next metadata boundary, MAXB words, the 4 KB AXI boundary (256 words) and the
  //    free response-FIFO credit (FD words). Responses return in order, so the parser below
  //    consumes exactly the same word sequence as with single-word requests.
  localparam int CW = $clog2(FD + 1);
  localparam int TW = $clog2(CTX) + 1;
  logic        r_act;                          // stream in progress (until last vector delivered)
  logic [2:0]  r_codec, r_dw;
  logic [1:0]  r_dwsh;                         // log2(DW)
  logic [3:0]  r_mb;
  logic [2:0]  r_persh;                        // log2(vectors per metadata word)
  logic [AW-1:0] r_dbase;
  logic [AW+7:0] r_mbase;
  logic [TW-1:0] r_count;
  logic [TW-1:0] q_t;                          // next vector to request
  logic        q_meta_done;
  logic        q_need_meta;
  logic [CW-1:0] outstanding, f_cnt, credit;
  logic [AW+7:0] q_mbyte;
  logic [AW-1:0] q_daddr;
  assign q_mbyte = r_mbase + q_t * r_mb;
  assign q_daddr = r_dbase + (AW'(q_t) << r_dwsh);
  assign q_need_meta = (r_mb != 0) && (q_mbyte[3:0] == 0) && !q_meta_done;
  assign credit = CW'(FD) - outstanding - f_cnt;
  // all limits evaluated at 16 bits (the 4 KB limit alone can be 256), result <= k_cnt fits TW
  function automatic logic [15:0] min2(input logic [15:0] a, input logic [15:0] b);
    min2 = (a < b) ? a : b;
  endfunction
  logic [TW-1:0] k;
  always @* begin
    logic [15:0] k_cnt, k_meta, k_b, k_4k, k_cr;
    k_cnt  = 16'(r_count - q_t);
    k_meta = (r_mb == 0) ? 16'hffff : 16'((16'd1 << r_persh) - (16'(q_t) & ((16'd1 << r_persh) - 16'd1)));
    k_b    = 16'(MAXB) >> r_dwsh;
    k_4k   = (16'd256 - {8'd0, q_daddr[7:0]}) >> r_dwsh;
    k_cr   = 16'(credit) >> r_dwsh;
    k = TW'(min2(min2(k_cnt, k_meta), min2(min2(k_b, k_4k), k_cr)));
  end
  logic q_go;
  assign q_go = r_act && (q_t < r_count) && (q_need_meta ? (credit != 0) : (k != 0));
  assign mrq_valid = q_go;
  assign mrq_addr  = q_need_meta ? q_mbyte[AW+3:4] : q_daddr;
  assign mrq_len   = q_need_meta ? 8'd1 : 8'(k << r_dwsh);

  // response FIFO (FD deep)
  logic [127:0] fifo [0:FD-1];
  logic [$clog2(FD)-1:0] f_wp, f_rp;
  logic         f_pop;
  logic [127:0] f_head;
  assign f_head = fifo[f_rp];

  // assembly (response parser mirrors the request sequence)
  logic [TW-1:0] p_t;
  logic [2:0]  p_w;
  logic        p_meta_done;
  logic [127:0] p_metaw;
  logic [511:0] p_words;
  logic [AW+7:0] p_mbyte;
  logic         p_is_meta;
  assign p_mbyte   = r_mbase + p_t * r_mb;
  assign p_is_meta = (r_mb != 0) && (p_mbyte[3:0] == 0 || p_t == 0) && !p_meta_done;

  // completed vector waiting for the decoder
  logic         rv_full;
  logic [511:0] rv_words;
  logic [63:0]  rv_meta;
  // decoder output
  logic         dec_take;
  logic [TW-1:0] o_t;                   // vectors delivered
  assign dec_take = rv_full && (!rd_valid || rd_ready);
  assign f_pop    = (f_cnt != 0) && (!rv_full || dec_take);

  ss_kv_decompress u_dec (.clk(clk), .en(dec_take), .codec(r_codec), .data(rv_words), .meta(rv_meta), .vec(rd_vec));

  assign rd_active = r_act;

  always_ff @(posedge clk) begin
    if (rst) begin
      r_act <= 1'b0; rd_valid <= 1'b0; f_cnt <= '0; f_wp <= '0; f_rp <= '0; outstanding <= '0; rv_full <= 1'b0;
    end else begin
      if (rd_start && !r_act) begin
        r_act <= 1'b1;
        r_codec <= rd_stream[0] ? cv : ck;
        r_dw <= dw_of(rd_stream[0] ? cv : ck);
        r_dwsh <= dwsh_of(rd_stream[0] ? cv : ck);
        r_mb <= mb_of(rd_stream[0] ? cv : ck);
        r_persh <= persh_of(rd_stream[0] ? cv : ck);
        r_dbase <= AW'(base_d(rd_stream, dwk, dwv));
        r_mbase <= base_m(rd_stream, mbk, mbv, data_words_total);
        r_count <= rd_count;
        q_t <= '0; q_meta_done <= 1'b0;
        p_t <= '0; p_w <= '0; p_meta_done <= 1'b0;
        o_t <= '0;
      end
      // request side
      if (q_go && mrq_ready) begin
        if (q_need_meta) q_meta_done <= 1'b1;
        else begin q_t <= q_t + k; q_meta_done <= 1'b0; end
      end
      outstanding <= outstanding + ((q_go && mrq_ready) ? CW'(mrq_len) : CW'(0)) - (mrs_valid ? CW'(1) : CW'(0));
      // response FIFO
      if (mrs_valid) begin fifo[f_wp] <= mrs_data; f_wp <= f_wp + 1'b1; end
      if (f_pop) f_rp <= f_rp + 1'b1;
      f_cnt <= f_cnt + (mrs_valid ? CW'(1) : CW'(0)) - (f_pop ? CW'(1) : CW'(0));
      // decoder output register
      if (dec_take) begin rd_valid <= 1'b1; end
      else if (rd_valid && rd_ready) rd_valid <= 1'b0;
      if (dec_take) rv_full <= 1'b0;
      // parser
      if (f_pop) begin
        if (p_is_meta) begin
          p_metaw <= f_head; p_meta_done <= 1'b1;
        end else begin
          p_words[p_w*128 +: 128] <= f_head;
          if (p_w == r_dw - 1) begin
            rv_full  <= 1'b1;
            rv_words <= p_words;
            rv_words[p_w*128 +: 128] <= f_head;
            // metadata bytes of this vector (offset p_mbyte[3:0] inside the meta word)
            rv_meta  <= 64'(p_metaw >> {p_mbyte[3:0], 3'd0});
            p_w <= '0; p_t <= p_t + 1'b1; p_meta_done <= 1'b0;
          end else p_w <= p_w + 1'b1;
        end
      end
      // stream completion
      if (rd_valid && rd_ready) begin
        o_t <= o_t + 1'b1;
        if (o_t == r_count - 1) r_act <= 1'b0;
      end
    end
  end

  // ------------------------------------------------------------ counters --
  logic [4:0] strb_pop;
  always @* begin
    strb_pop = '0;
    for (int b = 0; b < 16; b++) strb_pop = strb_pop + mw_strb[b];
  end
  function automatic logic [6:0] vbytes(input logic [2:0] c);
    vbytes = {dw_of(c), 4'd0} + mb_of(c);
  endfunction
  always_ff @(posedge clk) begin
    if (rst) begin
      c_words_rd <= '0; c_rd_bursts <= '0; c_words_wr <= '0; c_bytes_wr <= '0; c_logical_wr <= '0; c_logical_rd <= '0;
      c_rd_stall <= '0; c_comp_cycles <= '0; c_append_cycles <= '0; c_dec_vectors <= '0; c_rd_cycles <= '0;
    end else begin
      if (mrs_valid) c_words_rd <= c_words_rd + 1;
      if (mrq_valid && mrq_ready) c_rd_bursts <= c_rd_bursts + 1;
      if (mw_valid && mw_ready) begin c_words_wr <= c_words_wr + 1; c_bytes_wr <= c_bytes_wr + strb_pop; end
      if (ap_done) c_logical_wr <= c_logical_wr + vbytes(a_codec_hold);
      if (rd_valid && rd_ready) c_logical_rd <= c_logical_rd + vbytes(r_codec);
      if (r_act && rd_ready && !rd_valid) c_rd_stall <= c_rd_stall + 1;
      if (comp_busy) c_comp_cycles <= c_comp_cycles + 1;
      if (ast != A_IDLE) c_append_cycles <= c_append_cycles + 1;
      if (dec_take) c_dec_vectors <= c_dec_vectors + 1;
      if (r_act) c_rd_cycles <= c_rd_cycles + 1;
    end
  end
endmodule

// On-chip BRAM/URAM backing store for ss_kv_cache: expands (addr, len) read bursts into
// one latency-1 read per cycle; back-to-back bursts stream without bubbles.
module ss_kv_mem_bram #(
  parameter int DEPTH = 32768,
  parameter int AW    = 16
) (
  input  logic          clk,
  input  logic          rst,
  input  logic          mrq_valid,
  output logic          mrq_ready,
  input  logic [AW-1:0] mrq_addr,
  input  logic [7:0]    mrq_len,
  output logic          mrs_valid,
  output logic [127:0]  mrs_data,
  input  logic          mw_valid,
  output logic          mw_ready,
  input  logic [AW-1:0] mw_addr,
  input  logic [127:0]  mw_data,
  input  logic [15:0]   mw_strb
);
  logic [AW-1:0] cur;
  logic [7:0]    rem;
  logic          re;
  logic [AW-1:0] raddr;
  assign mrq_ready = (rem <= 8'd1);
  assign mw_ready  = 1'b1;
  // issue: continue the current burst, or start the accepted one immediately when idle
  always @* begin
    if (rem != 0)       begin re = 1'b1; raddr = cur; end
    else if (mrq_valid) begin re = 1'b1; raddr = mrq_addr; end
    else                begin re = 1'b0; raddr = mrq_addr; end
  end
  always_ff @(posedge clk) begin
    if (rst) rem <= '0;
    else if (rem == 0) begin
      if (mrq_valid) begin cur <= mrq_addr + 1'b1; rem <= mrq_len - 1'b1; end
    end else if (rem == 1 && mrq_valid) begin
      cur <= mrq_addr; rem <= mrq_len;          // last word of this burst now, next burst follows
    end else begin
      cur <= cur + 1'b1; rem <= rem - 1'b1;
    end
    mrs_valid <= re && !rst;
  end
  ss_ram_be #(.NB(16), .DEPTH(DEPTH)) u_ram (
    .clk(clk), .we(mw_valid), .wstrb(mw_strb), .waddr(mw_addr[$clog2(DEPTH)-1:0]), .wdata(mw_data),
    .re(re), .raddr(raddr[$clog2(DEPTH)-1:0]), .rdata(mrs_data));
endmodule
