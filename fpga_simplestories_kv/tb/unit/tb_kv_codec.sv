// Unit test: ss_kv_compress / ss_kv_decompress, all 5 codecs, against kv_quantization.py.
// Checks packed data + metadata bit-for-bit (compressor), and reconstruction from the
// python-packed bytes (decompressor). Includes zero vectors, -32768, rounding ties, etc.
`timescale 1ns/1ps
module tb_kv_codec;
`include "tb_common.svh"
  logic clk = 0, rst = 1; always #1 clk = ~clk;
  logic [15:0] xs [0:65535], rec [0:65535]; logic [3:0] cod [0:4095]; logic [511:0] de [0:4095]; logic [63:0] me [0:4095];
  logic start, busy, done; logic [2:0] codec; logic [511:0] vec, data, ddata, dvec; logic [63:0] meta, dmeta;
  ss_kv_compress u_c (.clk, .rst, .start, .codec, .vec, .busy, .done, .data, .meta);
  ss_kv_decompress u_d (.clk, .en(1'b1), .codec, .data(ddata), .meta(dmeta), .vec(dvec));
  int nc, fd, lat, maxlat [0:7];
  initial begin
    fd = $fopen({`TV, "codec/params.txt"}, "r"); rc_ = $fscanf(fd, "%d", nc); $fclose(fd);
    $readmemh({`TV, "codec/x.hex"}, xs); $readmemh({`TV, "codec/rec.hex"}, rec); $readmemh({`TV, "codec/codec.hex"}, cod);
    $readmemh({`TV, "codec/data.hex"}, de); $readmemh({`TV, "codec/meta.hex"}, me);
    start = 0; for (int i = 0; i < 8; i++) maxlat[i] = 0;
    repeat (3) @(negedge clk); rst = 0;
    for (int c = 0; c < nc; c++) begin
      codec = cod[c][2:0];
      for (int j = 0; j < 32; j++) vec[j*16 +: 16] = xs[c*32 + j];
      @(negedge clk); start = 1; @(negedge clk); start = 0; lat = 1;
      while (!done) begin @(negedge clk); lat++; end
      if (lat > maxlat[codec]) maxlat[codec] = lat;
      `CHECK(data == de[c], $sformatf("case %0d codec %0d packed data mismatch\n  rtl %h\n  ref %h", c, codec, data, de[c]))
      `CHECK(meta == me[c], $sformatf("case %0d codec %0d meta %h exp %h", c, codec, meta, me[c]))
      // decompress python-packed bytes
      ddata = de[c]; dmeta = me[c]; @(negedge clk);
      for (int j = 0; j < 32; j++)
        `CHECK(dvec[j*16 +: 16] == rec[c*32 + j], $sformatf("case %0d codec %0d elem %0d rec %0d exp %0d", c, codec, j,
               $signed(dvec[j*16 +: 16]), $signed(rec[c*32+j])))
    end
    for (int i = 0; i < 5; i++) $display("codec %0d compress latency %0d cycles", i, maxlat[i]);
    `FINISH("kv_codec")
  end
endmodule
