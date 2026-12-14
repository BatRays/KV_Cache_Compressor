// Unit test: ss_mvu against python numerics.linear_fx (random, extreme and saturating cases).
`timescale 1ns/1ps
module tb_mvu;
`include "tb_common.svh"
  logic clk = 0, rst = 1; always #1 clk = ~clk;
  logic [255:0] wmem [0:4095]; logic [31:0] rsmem [0:255]; logic [15:0] xs [0:4095];
  logic [31:0] y32e [0:1023]; logic [15:0] y16e [0:1023]; logic [15:0] hdr [0:15];
  logic start, busy, done, w_re, rs_re, y_valid; logic [15:0] w_base, w_addr; logic [13:0] rs_base, rs_addr;
  logic [12:0] n_rows, y_row; logic [3:0] n_chunks, xci; logic [511:0] x_chunk; logic [255:0] w_data;
  logic [31:0] rs_data; logic signed [31:0] y_val32; logic signed [15:0] y_val16;
  int xbase;
  ss_mvu dut (.clk, .rst, .start, .w_base, .rs_base, .n_rows, .n_chunks, .busy, .done, .x_chunk_idx(xci),
    .x_chunk, .w_re, .w_addr, .w_data, .rs_re, .rs_addr, .rs_data, .y_valid, .y_row, .y_val32, .y_val16);
  always_ff @(posedge clk) begin if (w_re) w_data <= wmem[w_addr]; if (rs_re) rs_data <= rsmem[rs_addr]; end
  always @* begin for (int j = 0; j < 32; j++) x_chunk[j*16 +: 16] = xs[xbase + xci * 32 + j]; end
  int nc, fd, ybase, got;
  initial begin
    fd = $fopen({`TV, "mvu/params.txt"}, "r"); rc_ = $fscanf(fd, "%d", nc); $fclose(fd);
    $readmemh({`TV, "mvu/w.hex"}, wmem); $readmemh({`TV, "mvu/rs.hex"}, rsmem); $readmemh({`TV, "mvu/x.hex"}, xs);
    $readmemh({`TV, "mvu/y32.hex"}, y32e); $readmemh({`TV, "mvu/y16.hex"}, y16e); $readmemh({`TV, "mvu/hdr.hex"}, hdr);
    start = 0; w_base = 0; rs_base = 0; xbase = 0; ybase = 0;
    repeat (3) @(negedge clk); rst = 0;
    for (int c = 0; c < nc; c++) begin
      n_rows = hdr[2*c]; n_chunks = hdr[2*c+1];
      @(negedge clk); start = 1; @(negedge clk); start = 0;
      got = 0;
      while (!done) begin
        @(posedge clk); #0.1;
        if (y_valid) begin
          `CHECK(y_row == got, "row order")
          `CHECK(y_val32 == $signed(y32e[ybase + got]), $sformatf("case %0d row %0d y32 %0d exp %0d", c, got, y_val32, $signed(y32e[ybase+got])))
          `CHECK(y_val16 == $signed(y16e[ybase + got]), $sformatf("case %0d row %0d y16", c, got))
          got++;
        end
      end
      `CHECK(got == n_rows, "row count")
      w_base += n_rows * n_chunks; rs_base += n_rows; xbase += 352; ybase += n_rows;
      @(negedge clk);
    end
    `FINISH("mvu")
  end
endmodule
