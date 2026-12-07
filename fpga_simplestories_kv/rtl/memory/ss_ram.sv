// Simple dual-port RAM: one write port, one registered read port (latency 1).
// Optional $readmemh initialisation (synthesizable ROM/RAM init in Vivado).
// Maps to BRAM/URAM (Vivado infers from the registered read).
module ss_ram #(
  parameter int W     = 16,
  parameter int DEPTH = 1024,
  parameter     INIT  = ""
) (
  input  logic                     clk,
  input  logic                     we,
  input  logic [$clog2(DEPTH)-1:0] waddr,
  input  logic [W-1:0]             wdata,
  input  logic                     re,
  input  logic [$clog2(DEPTH)-1:0] raddr,
  output logic [W-1:0]             rdata
);
  logic [W-1:0] mem [0:DEPTH-1];
  initial if (INIT != "") $readmemh(INIT, mem);
  always_ff @(posedge clk) begin
    if (we) mem[waddr] <= wdata;
    if (re) rdata <= mem[raddr];
  end
endmodule

// Byte-enable simple dual-port RAM (KV cache storage). Latency-1 read.
module ss_ram_be #(
  parameter int NB    = 16,      // bytes per word
  parameter int DEPTH = 1024
) (
  input  logic                     clk,
  input  logic                     we,
  input  logic [NB-1:0]            wstrb,
  input  logic [$clog2(DEPTH)-1:0] waddr,
  input  logic [NB*8-1:0]          wdata,
  input  logic                     re,
  input  logic [$clog2(DEPTH)-1:0] raddr,
  output logic [NB*8-1:0]          rdata
);
  logic [NB*8-1:0] mem [0:DEPTH-1];
  initial for (int i = 0; i < DEPTH; i++) mem[i] = '0;
  always_ff @(posedge clk) begin
    if (we) for (int b = 0; b < NB; b++) if (wstrb[b]) mem[waddr][b*8 +: 8] <= wdata[b*8 +: 8];
    if (re) rdata <= mem[raddr];
  end
endmodule
