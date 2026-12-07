// Unit test: ss_kv_cache controller for one mode (+mode=M), CTX = 64.
//  * appends T vectors to each of the 16 streams (position-major, like the core)
//  * memory model with random request backpressure and random (in-order) read latency
//  * reads every stream back with random rd_ready backpressure; compares with python recon
//  * compares the whole memory image byte-for-byte with kv_quantization.CacheImage
//  * checks write/read traffic counters against the layout arithmetic
//  * reset between sequences: after rst, re-append position 0 only and read back count 1
`timescale 1ns/1ps
module tb_kv_cache;
`include "tb_common.svh"
  localparam int CTX = 64, DEPTH = 16 * CTX * 4, AW = $clog2(DEPTH);
  logic clk = 0, rst = 1; always #1 clk = ~clk;
  logic [2:0] mode;
  logic ap_start, ap_busy, ap_done, rd_start, rd_valid, rd_ready, rd_active;
  logic [3:0] ap_stream, rd_stream; logic [5:0] ap_pos; logic [6:0] rd_count; logic [511:0] ap_vec, rd_vec;
  logic mrq_valid, mrq_ready, mrs_valid, mw_valid, mw_ready; logic [AW-1:0] mrq_addr, mw_addr; logic [7:0] mrq_len;
  logic [127:0] mrs_data, mw_data; logic [15:0] mw_strb;
  logic [63:0] c_words_rd, c_rd_bursts, c_words_wr, c_bytes_wr, c_logical_wr, c_logical_rd, c_rd_stall, c_comp_cycles,
               c_append_cycles, c_dec_vectors, c_rd_cycles;
  logic [AW+5:0] phys_bytes;
  ss_kv_cache #(.CTX(CTX), .N_STREAMS(16), .AW(AW), .FD(16), .MAXB(8)) dut (.*);

  // ---- memory model: random accept of (addr, len) bursts; in-order responses, first beat
  //      1..4 cycles after acceptance, then one beat per cycle; never crosses 4 KB ----
  logic [127:0] mem [0:DEPTH-1];
  logic [127:0] rq_data [$]; int rq_due [$]; int cyc = 0;
  always_ff @(posedge clk) begin
    cyc <= cyc + 1;
    mrq_ready <= ($urandom % 3 != 0);
    mw_ready  <= ($urandom % 4 != 0);
    if (mw_valid && mw_ready) for (int b = 0; b < 16; b++) if (mw_strb[b]) mem[mw_addr][b*8 +: 8] <= mw_data[b*8 +: 8];
    if (mrq_valid && mrq_ready) begin
      int due;
      due = cyc + 1 + ($urandom % 4);
      if (rq_due.size() > 0 && due <= rq_due[$]) due = rq_due[$] + 1;  // responses stay in order
      if (mrq_len == 0 || mrq_len > 8) begin n_errors++; $display("ERROR: illegal burst length %0d", mrq_len); end
      if ((mrq_addr % 256) + mrq_len > 256) begin n_errors++; $display("ERROR: burst crosses 4KB boundary"); end
      for (int k = 0; k < mrq_len; k++) begin rq_data.push_back(mem[mrq_addr + k]); rq_due.push_back(due + k); end
    end
    mrs_valid <= 0;
    if (rq_due.size() > 0 && rq_due[0] <= cyc) begin mrs_valid <= 1; mrs_data <= rq_data.pop_front(); rq_due.delete(0); end
  end

  logic [15:0] xs [0:65535], rec [0:65535]; logic [127:0] img [0:DEPTH-1];
  int T, words, md, fd; string dir;
  function automatic int vbytes(input int c); return (c == 0) ? 64 : (c == 1) ? 34 : (c == 3) ? 24 : (c == 4) ? 17 : 18; endfunction
  function automatic int vwords(input int c); return (c == 0) ? 4 : (c == 1) ? 2 : 1; endfunction
  function automatic int kc(input int m); return (m == 5) ? 1 : (m == 6) ? 2 : m; endfunction
  function automatic int vc(input int m); return (m == 5) ? 2 : (m == 6) ? 1 : m; endfunction

  task automatic append(input int s, input int t, input int idx);
    @(negedge clk);
    ap_stream = s[3:0]; ap_pos = t[5:0];
    for (int d = 0; d < 32; d++) ap_vec[d*16 +: 16] = xs[idx*32 + d];
    ap_start = 1; @(negedge clk); ap_start = 0;
    while (!ap_done) @(negedge clk);
  endtask
  task automatic read_check(input int s, input int n, input int recbase);
    int got; got = 0;
    @(negedge clk); rd_stream = s[3:0]; rd_count = n[6:0]; rd_start = 1; @(negedge clk); rd_start = 0;
    // drive rd_ready at the negedge and sample the handshake mid-cycle (it completes at the next posedge)
    while (got < n) begin
      rd_ready = ($urandom % 3 != 0);
      #0.1;
      if (rd_valid && rd_ready) begin
        for (int d = 0; d < 32; d++)
          `CHECK(rd_vec[d*16 +: 16] == rec[recbase + got*32 + d], $sformatf("mode %0d stream %0d t %0d d %0d got %0d exp %0d",
                 md, s, got, d, $signed(rd_vec[d*16 +: 16]), $signed(rec[recbase + got*32 + d])))
        got++;
      end
      @(negedge clk);
    end
    rd_ready = 0;
    while (rd_active) @(negedge clk);
  endtask

  initial begin
    if (!$value$plusargs("mode=%d", md)) md = 0;
    mode = md[2:0]; dir = $sformatf("%scache_m%0d/", `TV, md);
    fd = $fopen({dir, "params.txt"}, "r"); rc_ = $fscanf(fd, "%d", T); rc_ = $fscanf(fd, "%d", words); $fclose(fd);
    $readmemh({dir, "x.hex"}, xs); $readmemh({dir, "rec.hex"}, rec); $readmemh({dir, "image.hex"}, img);
    for (int i = 0; i < DEPTH; i++) mem[i] = '0;
    ap_start = 0; rd_start = 0; rd_ready = 0;
    repeat (3) @(negedge clk); rst = 0;
    // ---- append all ----
    for (int t = 0; t < T; t++) for (int s = 0; s < 16; s++) append(s, t, t * 16 + s);
    repeat (2) @(negedge clk);           // counters update on the edge after ap_done
    // ---- image check ----
    for (int w = 0; w < words; w++) `CHECK(mem[w] == img[w], $sformatf("mode %0d image word %0d\n rtl %h\n ref %h", md, w, mem[w], img[w]))
    `CHECK(phys_bytes == 8 * CTX * (vbytes(kc(md)) + vbytes(vc(md))), "physical bytes")
    `CHECK(c_logical_wr == 8 * T * (vbytes(kc(md)) + vbytes(vc(md))), $sformatf("logical bytes written %0d", c_logical_wr))
    `CHECK(c_bytes_wr == c_logical_wr, "bytes written == logical bytes (dense packing, strobed metadata)")
    `CHECK(c_words_wr == 8 * T * (vwords(kc(md)) + vwords(vc(md)) + (kc(md) != 0) + (vc(md) != 0)), "write transactions")
    // ---- read back every stream (full length and a prefix) ----
    for (int s = 0; s < 16; s++) read_check(s, T, s * T * 32);
    read_check(5, 9, 5 * T * 32);
    // ---- reset between sequences ----
    @(negedge clk); rst = 1; repeat (2) @(negedge clk); rst = 0;
    `CHECK(c_words_rd == 0 && c_words_wr == 0, "counters cleared by reset")
    append(3, 0, 5);      // new sequence: stream 3, position 0 gets vector #5
    begin
      int got; got = 0;
      @(negedge clk); rd_stream = 4'd3; rd_count = 7'd1; rd_start = 1; @(negedge clk); rd_start = 0; rd_ready = 1;
      while (!(rd_valid)) @(negedge clk);
      // vector #5 is (t=0, s=5) in the generator ordering -> recon at stream 5, t 0
      for (int d = 0; d < 32; d++)
        `CHECK(rd_vec[d*16 +: 16] == rec[5 * T * 32 + d], "post-reset read returns the new sequence's vector")
      @(negedge clk); rd_ready = 0;
    end
    `CHECK(c_words_rd == vwords((3 % 2) ? vc(md) : kc(md)) + ((((3 % 2) ? vc(md) : kc(md)) != 0) ? 1 : 0), "post-reset read traffic")
    `FINISH($sformatf("kv_cache_mode%0d", md))
  end
endmodule
