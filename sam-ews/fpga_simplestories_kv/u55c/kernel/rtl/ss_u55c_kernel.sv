// ss_u55c_kernel: Vitis RTL kernel wrapping ss_accel_top (SimpleStories-V2-1.25M inference).
//
// Interfaces
//   s_axi_control : AXI4-Lite, ap_ctrl_hs (see ss_axil_ctrl)
//   m_axi_gmem    : AXI4 master, 256-bit: model image, prompt, results
//   m_axi_kv      : AXI4 master, 128-bit: KV cache in HBM (used when KV_HBM = 1; idle otherwise)
//
// Register map (byte offsets in s_axi_control)
//   0x10/0x14 model_ptr  (64b)  model_image.bin (weights | rowscale | gamma, see image_layout.json)
//   0x18/0x1C prompt_ptr (64b)  uint16 token ids, little-endian, n_prompt entries
//   0x20/0x24 out_ptr    (64b)  results (layout below), >= 32*(5 + ceil(n_gen/4)) bytes
//   0x28/0x2C kv_ptr     (64b)  KV cache buffer (>= 512 KiB) for KV_HBM = 1; any valid buffer otherwise
//   0x30      n_prompt   (1..512)
//   0x34      n_gen      (n_prompt + n_gen <= 512 + 1 is enforced by the core's status)
//   0x38      mode       KV mode 0..6 (kv_quantization.MODES)
//   0x3C      flags      bit0 load model image into on-chip RAM (required on the first call;
//                        the image stays resident across calls) bit1 stop at [EOS]
//
// Result buffer (32-bit little-endian words; beats are 32 bytes)
//   beat 0: magic 0x53534B56, status, n_out, mode, n_prompt, c_total, c_prefill, c_decode
//   beat 1: c_mvu, c_logits, c_norm, c_rope, c_append, c_attn, c_swiglu, c_emb
//   beat 2: kv_words_rd, kv_rd_bursts, kv_words_wr, kv_bytes_wr                  (64-bit each)
//   beat 3: kv_logical_wr, kv_logical_rd, kv_rd_stall, kv_comp_cycles            (64-bit each)
//   beat 4: words [0..1] kv_append_cycles, [2..3] kv_dec_vectors, [4] kv_rd_cycles (low 32 bits),
//           [5] kv_phys_bytes, [6] c_load (image/prompt load cycles), [7] c_kernel (start..done cycles)
//   beat 5+: generated tokens, 4 per beat, 64 bits each: {cycle stamp[31:0], 16'b0, token[15:0]}
// All counters are clock cycles of ap_clk counted by the hardware.
module ss_u55c_kernel #(
  parameter bit KV_HBM  = 1'b0,
  parameter     LUT_DIR = "",
  parameter bit GROUPED_CACHE = 0
) (
`include "ss_kernel_ports.svh"
);
`include "ss_params.svh"
  logic rst;
  always_ff @(posedge ap_clk) rst <= !ap_rst_n;

  // ---------------- control ----------------
  logic ap_start, ap_ready, ap_done, ap_idle;
  logic [12*32-1:0] args;
  ss_axil_ctrl #(.NARGS(12)) u_ctrl (
    .clk(ap_clk), .rst(rst),
    .awvalid(s_axi_control_awvalid), .awready(s_axi_control_awready), .awaddr(s_axi_control_awaddr),
    .wvalid(s_axi_control_wvalid), .wready(s_axi_control_wready), .wdata(s_axi_control_wdata), .wstrb(s_axi_control_wstrb),
    .bvalid(s_axi_control_bvalid), .bready(s_axi_control_bready), .bresp(s_axi_control_bresp),
    .arvalid(s_axi_control_arvalid), .arready(s_axi_control_arready), .araddr(s_axi_control_araddr),
    .rvalid(s_axi_control_rvalid), .rready(s_axi_control_rready), .rdata(s_axi_control_rdata), .rresp(s_axi_control_rresp),
    .ap_start(ap_start), .ap_ready(ap_ready), .ap_done(ap_done), .ap_idle(ap_idle), .args(args), .interrupt(interrupt));

  logic [63:0] a_model, a_prompt, a_out, a_kv; logic [31:0] a_np, a_ng, a_mode, a_flags;

  // ---------------- gmem engines ----------------
  logic rd_go, rd_busy, rb_valid, rb_ready; logic [63:0] rd_addr; logic [31:0] rd_n; logic [255:0] rb_data;
  ss_axi_rd_engine u_rd (.clk(ap_clk), .rst(rst), .start(rd_go), .addr(rd_addr), .nbeats(rd_n), .busy(rd_busy),
    .o_valid(rb_valid), .o_ready(rb_ready), .o_data(rb_data),
    .arvalid(m_axi_gmem_arvalid), .arready(m_axi_gmem_arready), .araddr(m_axi_gmem_araddr), .arlen(m_axi_gmem_arlen),
    .arsize(m_axi_gmem_arsize), .arburst(m_axi_gmem_arburst), .rvalid(m_axi_gmem_rvalid), .rready(m_axi_gmem_rready),
    .rdata(m_axi_gmem_rdata), .rlast(m_axi_gmem_rlast));
  logic wr_valid, wr_ready, wr_idle; logic [63:0] wr_addr; logic [255:0] wr_data;
  ss_axi_wr_engine u_wr (.clk(ap_clk), .rst(rst), .i_valid(wr_valid), .i_ready(wr_ready), .i_addr(wr_addr), .i_data(wr_data),
    .idle(wr_idle), .awvalid(m_axi_gmem_awvalid), .awready(m_axi_gmem_awready), .awaddr(m_axi_gmem_awaddr),
    .awlen(m_axi_gmem_awlen), .awsize(m_axi_gmem_awsize), .awburst(m_axi_gmem_awburst), .wvalid(m_axi_gmem_wvalid),
    .wready(m_axi_gmem_wready), .wdata(m_axi_gmem_wdata), .wstrb(m_axi_gmem_wstrb), .wlast(m_axi_gmem_wlast),
    .bvalid(m_axi_gmem_bvalid), .bready(m_axi_gmem_bready));

  // ---------------- accelerator ----------------
  logic acc_rst, ld_we; logic [1:0] ld_sel; logic [15:0] ld_addr; logic [255:0] ld_data;
  logic acc_start, acc_busy, acc_done; logic [2:0] acc_status; logic [9:0] n_out, out_raddr; logic [47:0] out_rdata;
  logic [31:0] c_total, c_prefill, c_decode, c_mvu, c_logits, c_norm, c_rope, c_append, c_attn, c_swiglu, c_emb;
  logic [63:0] kv_words_rd, kv_rd_bursts, kv_words_wr, kv_bytes_wr, kv_logical_wr, kv_logical_rd, kv_rd_stall,
               kv_comp_cycles, kv_append_cycles, kv_dec_vectors, kv_rd_cycles;
  logic [31:0] kv_phys_bytes;
  logic kvx_rq_valid, kvx_rq_ready, kvx_rs_valid, kvx_w_valid, kvx_w_ready;
  logic [15:0] kvx_rq_addr, kvx_w_addr; logic [7:0] kvx_rq_len; logic [127:0] kvx_rs_data, kvx_w_data; logic [15:0] kvx_w_strb;
  logic dbg_evt; logic [7:0] dbg_code; logic [9:0] dbg_pos;
  ss_accel_top #(.CTX(512), .MAX_GEN(1024), .LUT_DIR(LUT_DIR), .KV_EXT(KV_HBM), .GROUPED_CACHE(GROUPED_CACHE), .KV_FD(KV_HBM ? 128 : 8), .KV_AWX(16)) u_acc (
    .clk(ap_clk), .rst(acc_rst), .ld_we(ld_we), .ld_sel(ld_sel), .ld_addr(ld_addr), .ld_data(ld_data),
    .start(acc_start), .mode(a_mode[2:0]), .n_prompt(a_np[9:0]), .n_gen(a_ng[9:0]), .stop_eos(a_flags[1]),
    .busy(acc_busy), .done(acc_done), .status(acc_status), .n_out(n_out), .out_raddr(out_raddr), .out_rdata(out_rdata),
    .c_total(c_total), .c_prefill(c_prefill), .c_decode(c_decode), .c_mvu(c_mvu), .c_logits(c_logits), .c_norm(c_norm),
    .c_rope(c_rope), .c_append(c_append), .c_attn(c_attn), .c_swiglu(c_swiglu), .c_emb(c_emb),
    .kv_words_rd(kv_words_rd), .kv_rd_bursts(kv_rd_bursts), .kv_words_wr(kv_words_wr), .kv_bytes_wr(kv_bytes_wr),
    .kv_logical_wr(kv_logical_wr), .kv_logical_rd(kv_logical_rd), .kv_rd_stall(kv_rd_stall), .kv_comp_cycles(kv_comp_cycles),
    .kv_append_cycles(kv_append_cycles), .kv_dec_vectors(kv_dec_vectors), .kv_rd_cycles(kv_rd_cycles),
    .kv_phys_bytes(kv_phys_bytes),
    .kvx_rq_valid(kvx_rq_valid), .kvx_rq_ready(kvx_rq_ready), .kvx_rq_addr(kvx_rq_addr), .kvx_rq_len(kvx_rq_len),
    .kvx_rs_valid(kvx_rs_valid), .kvx_rs_data(kvx_rs_data), .kvx_w_valid(kvx_w_valid), .kvx_w_ready(kvx_w_ready),
    .kvx_w_addr(kvx_w_addr), .kvx_w_data(kvx_w_data), .kvx_w_strb(kvx_w_strb),
    .dbg_evt(dbg_evt), .dbg_code(dbg_code), .dbg_pos(dbg_pos));

  generate if (KV_HBM) begin : G_HBM
    ss_kv_mem_axi #(.AW(16), .AXI_AW(64)) u_kvaxi (
      .clk(ap_clk), .rst(acc_rst), .base(a_kv),
      .mrq_valid(kvx_rq_valid), .mrq_ready(kvx_rq_ready), .mrq_addr(kvx_rq_addr), .mrq_len(kvx_rq_len),
      .mrs_valid(kvx_rs_valid), .mrs_data(kvx_rs_data),
      .mw_valid(kvx_w_valid), .mw_ready(kvx_w_ready), .mw_addr(kvx_w_addr), .mw_data(kvx_w_data), .mw_strb(kvx_w_strb),
      .m_axi_arvalid(m_axi_kv_arvalid), .m_axi_arready(m_axi_kv_arready), .m_axi_araddr(m_axi_kv_araddr),
      .m_axi_arlen(m_axi_kv_arlen), .m_axi_arsize(m_axi_kv_arsize), .m_axi_arburst(m_axi_kv_arburst),
      .m_axi_rvalid(m_axi_kv_rvalid), .m_axi_rready(m_axi_kv_rready), .m_axi_rdata(m_axi_kv_rdata),
      .m_axi_rlast(m_axi_kv_rlast), .m_axi_rresp(m_axi_kv_rresp),
      .m_axi_awvalid(m_axi_kv_awvalid), .m_axi_awready(m_axi_kv_awready), .m_axi_awaddr(m_axi_kv_awaddr),
      .m_axi_awlen(m_axi_kv_awlen), .m_axi_awsize(m_axi_kv_awsize), .m_axi_awburst(m_axi_kv_awburst),
      .m_axi_wvalid(m_axi_kv_wvalid), .m_axi_wready(m_axi_kv_wready), .m_axi_wdata(m_axi_kv_wdata),
      .m_axi_wstrb(m_axi_kv_wstrb), .m_axi_wlast(m_axi_kv_wlast),
      .m_axi_bvalid(m_axi_kv_bvalid), .m_axi_bready(m_axi_kv_bready), .m_axi_bresp(m_axi_kv_bresp));
  end else begin : G_NOHBM
    assign kvx_rq_ready = 1'b0; assign kvx_rs_valid = 1'b0; assign kvx_rs_data = '0; assign kvx_w_ready = 1'b0;
    assign m_axi_kv_arvalid = 1'b0; assign m_axi_kv_araddr = '0; assign m_axi_kv_arlen = '0; assign m_axi_kv_arsize = 3'd4;
    assign m_axi_kv_arburst = 2'b01; assign m_axi_kv_rready = 1'b1;
    assign m_axi_kv_awvalid = 1'b0; assign m_axi_kv_awaddr = '0; assign m_axi_kv_awlen = '0; assign m_axi_kv_awsize = 3'd4;
    assign m_axi_kv_awburst = 2'b01; assign m_axi_kv_wvalid = 1'b0; assign m_axi_kv_wdata = '0; assign m_axi_kv_wstrb = '0;
    assign m_axi_kv_wlast = 1'b1; assign m_axi_kv_bready = 1'b1;
  end endgenerate

  // ---------------- sequencer ----------------
  localparam logic [3:0] K_IDLE = 0, K_RST = 1, K_LDSTART = 2, K_LD = 3, K_LDWAIT = 4, K_RUN = 5, K_RUNWAIT = 6,
                         K_HDR = 7, K_TOKRD = 8, K_TOKWR = 9, K_FLUSH = 10, K_DONE = 11;
  logic [3:0] ks;
  logic [1:0] sec;                     // load section: 0 weights, 1 rowscale, 2 gamma, 3 prompt
  logic [15:0] ent, n_ent;             // entry index within section, entries in section
  logic [4:0] k, per_beat_m1;          // entry within beat
  logic [2:0] rst_cnt, hb;             // reset counter, header beat
  logic [9:0] tb, ntb;                 // token beat index, token beats
  logic [2:0] tj;                      // token within beat (0..4, 4 = last capture done)
  logic tpend, tph;
  logic [255:0] obuf;
  logic [31:0] c_load, c_kernel;
  logic loading;

  assign ap_idle = (ks == K_IDLE);
  assign ap_ready = (ks == K_IDLE) && ap_start;
  assign acc_rst = rst || (ks == K_RST);
  assign rb_ready = (ks == K_LD) && (k == per_beat_m1 || ent + 1'b1 == n_ent);

  always @* begin
    case (sec)
      2'd0: ld_data = rb_data;
      2'd1: ld_data = {224'd0, rb_data[k * 32 +: 32]};
      default: ld_data = {240'd0, rb_data[k * 16 +: 16]};
    endcase
  end
  assign ld_we   = (ks == K_LD) && rb_valid;
  assign ld_sel  = sec;
  assign ld_addr = ent;

  wire invalid_format = GROUPED_CACHE && a_mode > 7;
  wire [2:0] result_status = invalid_format ? 3'd2 : acc_status;

  // header beats
  always @* begin
    case (hb)
      3'd0: obuf = {c_decode, c_prefill, c_total, a_np, a_mode, 22'd0, n_out, 29'd0, result_status, 32'h53534B56};
      3'd1: obuf = {c_emb, c_swiglu, c_attn, c_append, c_rope, c_norm, c_logits, c_mvu};
      3'd2: obuf = {kv_bytes_wr, kv_words_wr, kv_rd_bursts, kv_words_rd};
      3'd3: obuf = {kv_comp_cycles, kv_rd_stall, kv_logical_rd, kv_logical_wr};
      default: obuf = {c_kernel, c_load, kv_phys_bytes, kv_rd_cycles[31:0], kv_dec_vectors, kv_append_cycles};
    endcase
  end
  logic [255:0] tbuf;

  always_ff @(posedge ap_clk) begin
    acc_start <= 1'b0; ap_done <= 1'b0; rd_go <= 1'b0;
    if (rst) begin
      ks <= K_IDLE; wr_valid <= 1'b0; loading <= 1'b0; c_load <= '0; c_kernel <= '0;
    end else begin
      if (ks != K_IDLE && ks != K_DONE) c_kernel <= c_kernel + 1;
      if (loading) c_load <= c_load + 1;
      case (ks)
        K_IDLE: if (ap_start) begin
          a_model <= args[0 +: 64]; a_prompt <= args[64 +: 64]; a_out <= args[128 +: 64]; a_kv <= args[192 +: 64];
          a_np <= args[256 +: 32]; a_ng <= args[288 +: 32]; a_mode <= args[320 +: 32]; a_flags <= args[352 +: 32];
          c_kernel <= '0; c_load <= '0; rst_cnt <= '0; ks <= K_RST;
        end
        K_RST: begin                                       // reset the core and KV cache (RAM contents kept)
          rst_cnt <= rst_cnt + 1'b1;
          if (rst_cnt == 3'd3) begin
            if (invalid_format) begin hb <= 0; ntb <= 0; ks <= K_HDR; end
            else begin sec <= a_flags[0] ? 2'd0 : 2'd3; loading <= 1'b1; ks <= K_LDSTART; end
          end
        end
        K_LDSTART: begin
          ent <= '0; k <= '0; rd_go <= 1'b1; ks <= K_LD;
          case (sec)
            2'd0: begin rd_addr <= a_model; rd_n <= TOTAL_WORDS; n_ent <= TOTAL_WORDS; per_beat_m1 <= 5'd0; end
            2'd1: begin rd_addr <= a_model + IMG_OFF_RS; rd_n <= (TOTAL_ROWS + 7) / 8; n_ent <= TOTAL_ROWS; per_beat_m1 <= 5'd7; end
            2'd2: begin rd_addr <= a_model + IMG_OFF_GAMMA; rd_n <= (TOTAL_GAMMA + 15) / 16; n_ent <= TOTAL_GAMMA; per_beat_m1 <= 5'd15; end
            default: begin rd_addr <= a_prompt; rd_n <= (a_np + 15) >> 4; n_ent <= a_np[15:0]; per_beat_m1 <= 5'd15; end
          endcase
        end
        K_LD: if (rb_valid) begin
          ent <= ent + 1'b1;
          k <= (rb_ready) ? 5'd0 : k + 1'b1;
          if (ent + 1'b1 == n_ent) ks <= K_LDWAIT;
        end
        K_LDWAIT: if (!rd_busy && !rd_go) begin
          if (sec == 2'd3) begin loading <= 1'b0; ks <= K_RUN; end
          else begin sec <= sec + 1'b1; ks <= K_LDSTART; end
        end
        K_RUN: begin acc_start <= 1'b1; ks <= K_RUNWAIT; end
        K_RUNWAIT: if (acc_done) begin hb <= '0; ntb <= (n_out + 10'd3) >> 2; ks <= K_HDR; end
        K_HDR: begin                                       // write 5 header beats
          if (!wr_valid) begin wr_valid <= 1'b1; wr_addr <= a_out + {hb, 5'd0}; wr_data <= obuf; end
          else if (wr_ready) begin
            wr_valid <= 1'b0;
            if (hb == 3'd4) begin tb <= '0; tj <= '0; tpend <= 1'b0; tbuf <= '0; ks <= (ntb == 0) ? K_FLUSH : K_TOKRD; end
            else hb <= hb + 1'b1;
          end
        end
        K_TOKRD: begin                                     // read 4 entries into tbuf
          // per entry: phase 0 drive out_raddr (register), phase 1 RAM samples it (latency 1),
          // phase 2 out_rdata is valid -> capture
          if (!tpend) begin out_raddr <= tb * 4 + tj; tpend <= 1'b1; tph <= 1'b0; end
          else if (!tph) tph <= 1'b1;
          else begin
            tbuf[tj * 64 +: 64] <= (32'(tb) * 4 + 32'(tj) < 32'(n_out)) ? {out_rdata[47:16], 16'd0, out_rdata[15:0]} : 64'd0;
            tpend <= 1'b0;
            if (tj == 3'd3) ks <= K_TOKWR; else tj <= tj + 1'b1;
          end
        end
        K_TOKWR: begin
          if (!wr_valid) begin wr_valid <= 1'b1; wr_addr <= a_out + 64'((5 + tb) * 32); wr_data <= tbuf; end
          else if (wr_ready) begin
            wr_valid <= 1'b0; tj <= '0; tbuf <= '0;
            if (tb + 1'b1 == ntb) ks <= K_FLUSH; else begin tb <= tb + 1'b1; ks <= K_TOKRD; end
          end
        end
        K_FLUSH: if (wr_idle && !wr_valid) ks <= K_DONE;    // last B response received
        K_DONE: begin ap_done <= 1'b1; ks <= K_IDLE; end
        default: ks <= K_IDLE;
      endcase
    end
  end
endmodule
