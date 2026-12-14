// One text command per append/read. Read vectors follow their request in the file.
`timescale 1ns/1ps
module tb_grouped_cache;
  logic [2:0] mode;
  int selected;
  localparam int CTX=512;
  logic clk=0, rst=0, ap_start=0, ap_done, ap_busy, rd_start=0, rd_ready=0;
  logic [3:0] ap_stream, rd_stream;
  logic [8:0] ap_pos;
  logic [9:0] rd_count;
  logic [511:0] ap_vec, rd_vec, want;
  logic rd_valid, rd_active;
  logic [31:0] phys_bytes;
  logic [63:0] append_cycles, read_cycles, read_stalls, decoded_vectors;
  ss_gauresh_cache #(.CTX(CTX), .BASIS("weights/quant/ss_pca24.hex")) dut (.*);
  always #1 clk=~clk;
  initial begin #20000000; $fatal(1,"timeout"); end
  string path;
  int file_id, op, stream, num, checked_rows=0;
  initial begin
    if (!$value$plusargs("mode=%d", selected)) $fatal;
    mode=selected[2:0];
    if (!$value$plusargs("vectors=%s",path)) $fatal;
    file_id=$fopen(path,"r");
    if (!file_id) $fatal;
    @(negedge clk); rst=1; @(negedge clk); rst=0;
    while ($fscanf(file_id,"%d %d %d",op,stream,num) == 3) begin
      if (op == 0) begin
        if ($fscanf(file_id,"%h",ap_vec) != 1) $fatal;
        ap_stream=stream; ap_pos=num; ap_start=1;
        @(negedge clk); ap_start=0;
        while (!ap_done) @(negedge clk);
      end else begin
        rd_stream=stream; rd_count=num; rd_start=1;
        @(negedge clk); rd_start=0;
        for (int pos=0;pos<num;pos++) begin
          if ($fscanf(file_id,"%h",want) != 1) $fatal;
          while (!rd_valid) @(negedge clk);
          repeat (2) begin
            if (rd_vec !== want || !rd_valid)
              $fatal(1,"format=%0d stream=%0d count=%0d row=%0d got=%h want=%h", selected,stream,num,pos,rd_vec,want);
            @(negedge clk);
          end
          checked_rows++; rd_ready=1; @(negedge clk); rd_ready=0;
        end
      end
    end
    if (checked_rows==0 || decoded_vectors!=checked_rows || read_stalls<2*checked_rows) $fatal;
    $display("Format %0d: %0d RTL cache vectors matched, capacity %0d bytes",selected,checked_rows,phys_bytes);
    $finish;
  end
endmodule
