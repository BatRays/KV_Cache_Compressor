// End-to-end testbench: full SimpleStories model on ss_accel_top.
//
// Plusargs:
//   +prompt=<hex file of token ids>  +n_prompt=N  +n_gen=G  +mode=M  [+stop_eos]
//   +out=<results file>  [+trace=<trace file>]  [+kvdump=<cache memory dump file>]
//   [+prompt2=<file> +n_prompt2=N2 +out2=<file>]  second sequence after a reset (weights kept)
// Weight/LUT images are read from `SS_QDIR (default weights/quant/).
`timescale 1ns/1ps
`ifndef SS_QDIR
`define SS_QDIR "weights/quant/"
`endif
module tb_model;
`include "ss_params.svh"
  localparam int CTX = 512;
  logic clk = 0, rst = 1;
  always #1.667 clk = ~clk;     // nominal 300 MHz (simulation time only)

  logic ld_we; logic [1:0] ld_sel; logic [15:0] ld_addr; logic [255:0] ld_data;
  logic start; logic [2:0] mode; logic [9:0] n_prompt, n_gen; logic stop_eos;
  logic busy, done; logic [2:0] status; logic [9:0] n_out;
  logic [9:0] out_raddr; logic [47:0] out_rdata;
  logic [31:0] c_total, c_prefill, c_decode, c_mvu, c_logits, c_norm, c_rope, c_append, c_attn, c_swiglu, c_emb;
  logic [63:0] kv_words_rd, kv_rd_bursts, kv_words_wr, kv_bytes_wr, kv_logical_wr, kv_logical_rd, kv_rd_stall, kv_comp_cycles,
               kv_append_cycles, kv_dec_vectors, kv_rd_cycles;
  logic [31:0] kv_phys_bytes;
  logic dbg_evt; logic [7:0] dbg_code; logic [9:0] dbg_pos;

  logic kvx_rq_valid, kvx_w_valid; logic [15:0] kvx_rq_addr, kvx_w_addr; logic [7:0] kvx_rq_len;
  logic [127:0] kvx_w_data; logic [15:0] kvx_w_strb;
  ss_accel_top #(.CTX(CTX), .LUT_DIR(`SS_QDIR)) dut (.*, .kvx_rq_ready(1'b0), .kvx_rs_valid(1'b0), .kvx_rs_data('0),
    .kvx_w_ready(1'b0));

  // images
  logic [255:0] wimg [0:TOTAL_WORDS-1];
  logic [31:0]  rsimg [0:TOTAL_ROWS-1];
  logic [15:0]  gimg [0:TOTAL_GAMMA-1];
  logic [15:0]  pimg [0:1023];

  string prompt_f, out_f, trace_f, kvdump_f, prompt2_f, out2_f;
  int np, ng, md, fo, ft, fk, np2;
  bit do_trace, do_kvdump;

  task automatic load(input int sel, input int n);
    for (int i = 0; i < n; i++) begin
      @(negedge clk);
      ld_we = 1; ld_sel = sel[1:0]; ld_addr = i[15:0];
      case (sel)
        0: ld_data = wimg[i];
        1: ld_data = {224'd0, rsimg[i]};
        2: ld_data = {240'd0, gimg[i]};
        default: ld_data = {240'd0, pimg[i]};
      endcase
    end
    @(negedge clk); ld_we = 0;
  endtask

  task automatic kv(input string k, input logic [63:0] v);
    $fwrite(fo, "%s %0d\n", k, v);
  endtask

  task automatic run_and_report(input string fname, input int npr);
    @(negedge clk); start = 1; @(negedge clk); start = 0;
    while (!done) @(posedge clk);
    @(negedge clk);
    fo = $fopen(fname, "w");
    kv("status", status); kv("mode", md); kv("n_prompt", npr); kv("n_out", n_out);
    $fwrite(fo, "tokens");
    for (int i = 0; i < n_out; i++) begin
      out_raddr = i[9:0]; @(posedge clk); #0.1; $fwrite(fo, " %0d", out_rdata[15:0]);
    end
    $fwrite(fo, "\ntoken_cycles");
    for (int i = 0; i < n_out; i++) begin
      out_raddr = i[9:0]; @(posedge clk); #0.1; $fwrite(fo, " %0d", out_rdata[47:16]);
    end
    $fwrite(fo, "\n");
    kv("c_total", c_total); kv("c_prefill", c_prefill); kv("c_decode", c_decode); kv("c_mvu", c_mvu);
    kv("c_logits", c_logits); kv("c_norm", c_norm); kv("c_rope", c_rope); kv("c_append", c_append);
    kv("c_attn", c_attn); kv("c_swiglu", c_swiglu); kv("c_emb", c_emb);
    kv("kv_words_rd", kv_words_rd); kv("kv_rd_bursts", kv_rd_bursts); kv("kv_words_wr", kv_words_wr); kv("kv_bytes_wr", kv_bytes_wr);
    kv("kv_logical_wr", kv_logical_wr); kv("kv_logical_rd", kv_logical_rd); kv("kv_rd_stall", kv_rd_stall);
    kv("kv_comp_cycles", kv_comp_cycles); kv("kv_append_cycles", kv_append_cycles);
    kv("kv_dec_vectors", kv_dec_vectors); kv("kv_rd_cycles", kv_rd_cycles); kv("kv_phys_bytes", kv_phys_bytes);
    kv("att_kpass", dut.u_core.att_ck); kv("att_vpass", dut.u_core.att_cv);
    $fclose(fo);
    $display("TB_MODEL RUN status=%0d n_out=%0d cycles=%0d -> %s", status, n_out, c_total, fname);
  endtask

  // ---------------- trace: sample buffers one cycle after each event ----------------
  task automatic dump_arr16(input string tag, input int n, input int which);
    $fwrite(ft, "%0d %s", dbg_pos, tag);
    for (int i = 0; i < n; i++) begin
      logic signed [15:0] v;
      case (which)
        0: v = dut.u_core.X[i];
        1: v = dut.u_core.Hc[i / 32][(i % 32) * 16 +: 16];
        2: v = dut.u_core.QKVc[i / 32][(i % 32) * 16 +: 16];
        3: v = dut.u_core.ATTc[i / 32][(i % 32) * 16 +: 16];
        4: v = dut.u_core.GU[i];
        default: v = dut.u_core.Ac[i / 32][(i % 32) * 16 +: 16];
      endcase
      $fwrite(ft, " %0d", v);
    end
    $fwrite(ft, "\n");
  endtask
  always @(posedge clk) if (do_trace && dbg_evt) begin
    logic [7:0] code;
    code = dbg_code;
    @(posedge clk); #0.1;
    case (code[5:0])
      6'h01: dump_arr16("embed", 128, 0);
      6'h02: dump_arr16($sformatf("L%0d.norm1", code[7:6]), 128, 1);
      6'h03: dump_arr16($sformatf("L%0d.qkv", code[7:6]), 256, 2);
      6'h04: dump_arr16($sformatf("L%0d.qk_rope", code[7:6]), 192, 2);
      6'h05: dump_arr16($sformatf("L%0d.attn_heads", code[7:6]), 128, 3);
      6'h06: dump_arr16($sformatf("L%0d.resid1", code[7:6]), 128, 0);
      6'h07: dump_arr16($sformatf("L%0d.norm2", code[7:6]), 128, 1);
      6'h08: dump_arr16($sformatf("L%0d.gu", code[7:6]), 682, 4);
      6'h09: dump_arr16($sformatf("L%0d.swiglu", code[7:6]), 341, 5);
      6'h0a: dump_arr16($sformatf("L%0d.resid2", code[7:6]), 128, 0);
      6'h0b: dump_arr16("final_norm", 128, 1);
      6'h0c: $fwrite(ft, "%0d argmax %0d %0d\n", dbg_pos, dut.u_core.best_idx, dut.u_core.best_val);
      default: ;
    endcase
  end

  initial begin
    if (!$value$plusargs("prompt=%s", prompt_f)) $fatal(1, "+prompt required");
    if (!$value$plusargs("n_prompt=%d", np)) $fatal(1, "+n_prompt required");
    if (!$value$plusargs("n_gen=%d", ng)) ng = 8;
    if (!$value$plusargs("mode=%d", md)) md = 0;
    if (!$value$plusargs("out=%s", out_f)) out_f = "logs/tb_model_out.txt";
    do_trace = $value$plusargs("trace=%s", trace_f);
    do_kvdump = $value$plusargs("kvdump=%s", kvdump_f);
    if (do_trace) ft = $fopen(trace_f, "w");
    $readmemh({`SS_QDIR, "weights.hex"}, wimg);
    $readmemh({`SS_QDIR, "rowscale.hex"}, rsimg);
    $readmemh({`SS_QDIR, "gamma.hex"}, gimg);
    $readmemh(prompt_f, pimg, 0, np - 1);
    ld_we = 0; start = 0; mode = md[2:0]; n_prompt = np[9:0]; n_gen = ng[9:0];
    stop_eos = $test$plusargs("stop_eos"); out_raddr = 0;
    repeat (5) @(posedge clk);
    rst = 0;
    load(0, TOTAL_WORDS); load(1, TOTAL_ROWS); load(2, TOTAL_GAMMA); load(3, np);
    run_and_report(out_f, np);
    // optional second sequence in the same simulation (reset between sequences, weights kept)
    if ($value$plusargs("prompt2=%s", prompt2_f)) begin
      if (!$value$plusargs("n_prompt2=%d", np2)) $fatal(1, "+n_prompt2 required");
      if (!$value$plusargs("out2=%s", out2_f)) out2_f = "logs/tb_model_out2.txt";
      if (do_trace) begin $fclose(ft); do_trace = 0; end
      $readmemh(prompt2_f, pimg, 0, np2 - 1);
      @(negedge clk); rst = 1; repeat (3) @(negedge clk); rst = 0;
      n_prompt = np2[9:0];
      load(3, np2);
      run_and_report(out2_f, np2);
    end
    if (do_kvdump) begin
      fk = $fopen(kvdump_f, "w");
      for (int i = 0; i < (kv_phys_bytes + 15) / 16; i++) $fwrite(fk, "%032h\n", dut.G_KVBRAM.u_kvmem.u_ram.mem[i]);
      $fclose(fk);
    end
    if (do_trace) $fclose(ft);
    $display("TB_MODEL DONE");
    $finish;
  end
endmodule
