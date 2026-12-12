// ss_accel_top: complete on-chip inference engine (platform independent).
//
//   host load port --> weight RAM (256b x TOTAL_WORDS), rowscale RAM, gamma RAM,
//                      prompt token RAM
//   ss_core        --> sequencer + compute units
//   ss_kv_cache    --> codec + addressing + traffic counters
//   ss_kv_mem_bram --> on-chip KV storage (sized for the INT16 baseline)
//   output token RAM (token + cycle stamp) readable by the host
//
// ld_sel: 0 = weights (256b), 1 = rowscale (32b), 2 = gamma (16b), 3 = prompt tokens (16b)
module ss_accel_top #(
  parameter int CTX     = 512,
  parameter int MAX_GEN = 1024,
  parameter     LUT_DIR = "",
  parameter bit KV_EXT  = 1'b0,     // 1: KV storage is external (port kvx_*), e.g. HBM via ss_kv_mem_axi
  parameter int KV_FD   = 8,        // response FIFO depth (use >= memory latency for external memory)
  parameter int KV_AWX  = 16,       // external KV word-address width
  parameter bit GROUPED_CACHE = 0
) (
  input  logic          clk,
  input  logic          rst,
  // load port
  input  logic          ld_we,
  input  logic [1:0]    ld_sel,
  input  logic [15:0]   ld_addr,
  input  logic [255:0]  ld_data,
  // control / status
  input  logic          start,
  input  logic [2:0]    mode,
  input  logic [9:0]    n_prompt,
  input  logic [9:0]    n_gen,
  input  logic          stop_eos,
  output logic          busy,
  output logic          done,
  output logic [2:0]    status,
  output logic [9:0]    n_out,
  // generated token read port (latency 1): {cycle stamp[31:0], token[15:0]}
  input  logic [9:0]    out_raddr,
  output logic [47:0]   out_rdata,
  // performance counters
  output logic [31:0]   c_total, c_prefill, c_decode, c_mvu, c_logits, c_norm, c_rope, c_append,
                        c_attn, c_swiglu, c_emb,
  output logic [63:0]   kv_words_rd, kv_rd_bursts, kv_words_wr, kv_bytes_wr, kv_logical_wr, kv_logical_rd,
                        kv_rd_stall, kv_comp_cycles, kv_append_cycles, kv_dec_vectors, kv_rd_cycles,
  output logic [31:0]   kv_phys_bytes,
  // external KV word-memory port (used when KV_EXT = 1)
  output logic          kvx_rq_valid, input logic kvx_rq_ready, output logic [KV_AWX-1:0] kvx_rq_addr,
  output logic [7:0]    kvx_rq_len,   input logic kvx_rs_valid, input logic [127:0] kvx_rs_data,
  output logic          kvx_w_valid,  input logic kvx_w_ready,  output logic [KV_AWX-1:0] kvx_w_addr,
  output logic [127:0]  kvx_w_data,   output logic [15:0] kvx_w_strb,
  // trace
  output logic          dbg_evt,
  output logic [7:0]    dbg_code,
  output logic [9:0]    dbg_pos
);
`include "ss_params.svh"
  localparam int KV_DEPTH = (N_LAYERS * N_KV * 2) * CTX * 4;     // INT16 worst case, words
  localparam int KV_AW    = $clog2(KV_DEPTH);

  // ---------------- model memories ----------------
  logic w_re; logic [15:0] w_addr; logic [255:0] w_data;
  logic rs_re; logic [13:0] rs_addr; logic [31:0] rs_data;
  logic g_re; logic [10:0] g_addr; logic [15:0] g_data;
  ss_ram #(.W(256), .DEPTH(TOTAL_WORDS)) u_wmem (.clk(clk),
    .we(ld_we && ld_sel == 2'd0), .waddr(ld_addr[$clog2(TOTAL_WORDS)-1:0]), .wdata(ld_data),
    .re(w_re), .raddr(w_addr[$clog2(TOTAL_WORDS)-1:0]), .rdata(w_data));
  ss_ram #(.W(32), .DEPTH(TOTAL_ROWS)) u_rsmem (.clk(clk),
    .we(ld_we && ld_sel == 2'd1), .waddr(ld_addr[$clog2(TOTAL_ROWS)-1:0]), .wdata(ld_data[31:0]),
    .re(rs_re), .raddr(rs_addr[$clog2(TOTAL_ROWS)-1:0]), .rdata(rs_data));
  ss_ram #(.W(16), .DEPTH(TOTAL_GAMMA)) u_gmem (.clk(clk),
    .we(ld_we && ld_sel == 2'd2), .waddr(ld_addr[$clog2(TOTAL_GAMMA)-1:0]), .wdata(ld_data[15:0]),
    .re(g_re), .raddr(g_addr[$clog2(TOTAL_GAMMA)-1:0]), .rdata(g_data));
  logic [9:0] pr_addr; logic [15:0] pr_data;
  ss_ram #(.W(16), .DEPTH(1024)) u_prompt (.clk(clk),
    .we(ld_we && ld_sel == 2'd3), .waddr(ld_addr[9:0]), .wdata(ld_data[15:0]),
    .re(1'b1), .raddr(pr_addr), .rdata(pr_data));
  logic out_we; logic [9:0] out_addr; logic [15:0] out_tok; logic [31:0] out_cyc;
  ss_ram #(.W(48), .DEPTH(MAX_GEN)) u_out (.clk(clk),
    .we(out_we), .waddr(out_addr[$clog2(MAX_GEN)-1:0]), .wdata({out_cyc, out_tok}),
    .re(1'b1), .raddr(out_raddr[$clog2(MAX_GEN)-1:0]), .rdata(out_rdata));

  // ---------------- KV cache ----------------
  logic ap_start, ap_busy, ap_done; logic [3:0] ap_stream; logic [$clog2(CTX)-1:0] ap_pos; logic [511:0] ap_vec;
  logic rd_start, rd_valid, rd_ready, rd_active; logic [3:0] rd_stream; logic [$clog2(CTX):0] rd_count;
  logic [511:0] rd_vec;
  logic mrq_valid, mrq_ready, mrs_valid, mw_valid, mw_ready;
  logic [KV_AW-1:0] mrq_addr, mw_addr; logic [7:0] mrq_len; logic [127:0] mrs_data, mw_data; logic [15:0] mw_strb;
  logic [KV_AW+5:0] phys;
  if (GROUPED_CACHE) begin : G_GROUPED
    ss_gauresh_cache #(.CTX(CTX), .BASIS({LUT_DIR,"ss_pca24.hex"})) u_cache (
      .clk, .rst, .mode, .ap_start, .ap_stream, .ap_pos, .ap_vec, .ap_busy, .ap_done,
      .rd_start, .rd_stream, .rd_count, .rd_valid, .rd_vec, .rd_ready, .rd_active,
      .phys_bytes(kv_phys_bytes), .append_cycles(kv_append_cycles), .read_cycles(kv_rd_cycles),
      .read_stalls(kv_rd_stall), .decoded_vectors(kv_dec_vectors));
    // The grouped SRAMs have dedicated scalar ports, no 128-bit KV word bus.
    assign {kv_words_rd,kv_rd_bursts,kv_words_wr,kv_bytes_wr,kv_logical_wr,kv_logical_rd,kv_comp_cycles} = '0;
    assign {mrq_valid,mrq_addr,mrq_len,mw_valid,mw_addr,mw_data,mw_strb} = '0;
  end else begin : G_ORIGINAL_CACHE
    ss_kv_cache #(.CTX(CTX), .N_STREAMS(16), .AW(KV_AW), .FD(KV_FD), .MAXB(16)) u_kv (
      .clk(clk), .rst(rst), .mode(mode),
      .ap_start(ap_start), .ap_stream(ap_stream), .ap_pos(ap_pos), .ap_vec(ap_vec), .ap_busy(ap_busy), .ap_done(ap_done),
      .rd_start(rd_start), .rd_stream(rd_stream), .rd_count(rd_count), .rd_valid(rd_valid), .rd_ready(rd_ready),
      .rd_vec(rd_vec), .rd_active(rd_active),
      .mrq_valid(mrq_valid), .mrq_ready(mrq_ready), .mrq_addr(mrq_addr), .mrq_len(mrq_len), .mrs_valid(mrs_valid), .mrs_data(mrs_data),
      .mw_valid(mw_valid), .mw_ready(mw_ready), .mw_addr(mw_addr), .mw_data(mw_data), .mw_strb(mw_strb),
      .c_words_rd(kv_words_rd), .c_rd_bursts(kv_rd_bursts), .c_words_wr(kv_words_wr), .c_bytes_wr(kv_bytes_wr), .c_logical_wr(kv_logical_wr),
      .c_logical_rd(kv_logical_rd), .c_rd_stall(kv_rd_stall), .c_comp_cycles(kv_comp_cycles),
      .c_append_cycles(kv_append_cycles), .c_dec_vectors(kv_dec_vectors), .c_rd_cycles(kv_rd_cycles),
      .phys_bytes(phys));
    assign kv_phys_bytes = 32'(phys);
  end
  generate if (KV_EXT) begin : G_KVX
    assign kvx_rq_valid = mrq_valid; assign mrq_ready = kvx_rq_ready; assign kvx_rq_addr = KV_AWX'(mrq_addr);
    assign kvx_rq_len = mrq_len; assign mrs_valid = kvx_rs_valid; assign mrs_data = kvx_rs_data;
    assign kvx_w_valid = mw_valid; assign mw_ready = kvx_w_ready; assign kvx_w_addr = KV_AWX'(mw_addr);
    assign kvx_w_data = mw_data; assign kvx_w_strb = mw_strb;
  end else if (!GROUPED_CACHE) begin : G_KVBRAM
    ss_kv_mem_bram #(.DEPTH(KV_DEPTH), .AW(KV_AW)) u_kvmem (
      .clk(clk), .rst(rst), .mrq_valid(mrq_valid), .mrq_ready(mrq_ready), .mrq_addr(mrq_addr), .mrq_len(mrq_len),
      .mrs_valid(mrs_valid), .mrs_data(mrs_data), .mw_valid(mw_valid), .mw_ready(mw_ready), .mw_addr(mw_addr),
      .mw_data(mw_data), .mw_strb(mw_strb));
    assign kvx_rq_valid = 1'b0; assign kvx_rq_addr = '0; assign kvx_rq_len = '0;
    assign kvx_w_valid = 1'b0; assign kvx_w_addr = '0; assign kvx_w_data = '0; assign kvx_w_strb = '0;
  end else begin : G_GROUPED_PORTS
    assign {kvx_rq_valid,kvx_rq_addr,kvx_rq_len,kvx_w_valid,kvx_w_addr,kvx_w_data,kvx_w_strb} = '0;
  end endgenerate

  // ---------------- core ----------------
  ss_core #(.CTX(CTX), .LUT_DIR(LUT_DIR)) u_core (
    .clk(clk), .rst(rst), .start(start), .mode(mode), .n_prompt(n_prompt), .n_gen(n_gen), .stop_eos(stop_eos),
    .busy(busy), .done(done), .status(status),
    .pr_addr(pr_addr), .pr_data(pr_data),
    .out_we(out_we), .out_addr(out_addr), .out_tok(out_tok), .out_cyc(out_cyc),
    .w_re(w_re), .w_addr(w_addr), .w_data(w_data), .rs_re(rs_re), .rs_addr(rs_addr), .rs_data(rs_data),
    .g_re(g_re), .g_addr(g_addr), .g_data(g_data),
    .ap_start(ap_start), .ap_stream(ap_stream), .ap_pos(ap_pos), .ap_vec(ap_vec), .ap_done(ap_done),
    .rd_start(rd_start), .rd_stream(rd_stream), .rd_count(rd_count), .rd_valid(rd_valid), .rd_ready(rd_ready),
    .rd_vec(rd_vec),
    .c_total(c_total), .c_prefill(c_prefill), .c_decode(c_decode), .c_mvu(c_mvu), .c_logits(c_logits),
    .c_norm(c_norm), .c_rope(c_rope), .c_append(c_append), .c_attn(c_attn), .c_swiglu(c_swiglu), .c_emb(c_emb),
    .n_out(n_out), .dbg_evt(dbg_evt), .dbg_code(dbg_code), .dbg_pos(dbg_pos));
endmodule
