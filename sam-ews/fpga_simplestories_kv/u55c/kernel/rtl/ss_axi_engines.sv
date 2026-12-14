// AXI4 helper engines for the U55C RTL kernels (256-bit data, 64-bit addresses).

// ss_axi_rd_engine: read `nbeats` consecutive 32-byte beats starting at `addr` (32-byte
// aligned) and deliver them as a valid/ready stream. INCR bursts of up to 64 beats (2 KB),
// split so that no burst crosses a 4 KB boundary; one burst outstanding at a time.
module ss_axi_rd_engine (
  input  logic          clk,
  input  logic          rst,
  input  logic          start,
  input  logic [63:0]   addr,
  input  logic [31:0]   nbeats,
  output logic          busy,
  // beat stream
  output logic          o_valid,
  input  logic          o_ready,
  output logic [255:0]  o_data,
  // AXI read channels
  output logic          arvalid,
  input  logic          arready,
  output logic [63:0]   araddr,
  output logic [7:0]    arlen,
  output logic [2:0]    arsize,
  output logic [1:0]    arburst,
  input  logic          rvalid,
  output logic          rready,
  input  logic [255:0]  rdata,
  input  logic          rlast
);
  logic [63:0] a;
  logic [31:0] remain;
  logic        inflight;
  logic [7:0]  blen;
  always @* begin
    logic [31:0] to4k;
    to4k = (32'd4096 - {20'd0, a[11:0]}) >> 5;
    blen = 8'(((remain < 64) ? remain : 32'd64) < to4k ? ((remain < 64) ? remain : 32'd64) : to4k);
  end
  assign arsize = 3'd5; assign arburst = 2'b01;
  assign arvalid = busy && !inflight && (remain != 0);
  assign araddr = a; assign arlen = blen - 8'd1;
  assign o_valid = rvalid; assign o_data = rdata; assign rready = o_ready;
  always_ff @(posedge clk) begin
    if (rst) begin busy <= 1'b0; inflight <= 1'b0; end
    else if (start && !busy) begin busy <= 1'b1; a <= addr; remain <= nbeats; inflight <= 1'b0; end
    else if (busy) begin
      if (arvalid && arready) begin inflight <= 1'b1; a <= a + {blen, 5'd0}; remain <= remain - blen; end
      if (rvalid && rready && rlast) begin
        inflight <= 1'b0;
        if (remain == 0 && !(arvalid && arready)) busy <= 1'b0;
      end
    end
  end
endmodule

// ss_axi_wr_engine: single-beat 256-bit writes (addr 32-byte aligned), one at a time.
module ss_axi_wr_engine (
  input  logic          clk,
  input  logic          rst,
  input  logic          i_valid,
  output logic          i_ready,
  input  logic [63:0]   i_addr,
  input  logic [255:0]  i_data,
  output logic          idle,
  output logic          awvalid,
  input  logic          awready,
  output logic [63:0]   awaddr,
  output logic [7:0]    awlen,
  output logic [2:0]    awsize,
  output logic [1:0]    awburst,
  output logic          wvalid,
  input  logic          wready,
  output logic [255:0]  wdata,
  output logic [31:0]   wstrb,
  output logic          wlast,
  input  logic          bvalid,
  output logic          bready
);
  logic busy, aw_done, w_done;
  assign awlen = 8'd0; assign awsize = 3'd5; assign awburst = 2'b01; assign wstrb = '1; assign wlast = 1'b1;
  assign bready = 1'b1;
  assign awvalid = busy && !aw_done;
  assign wvalid  = busy && !w_done;
  assign i_ready = !busy;
  assign idle = !busy;
  always_ff @(posedge clk) begin
    if (rst) busy <= 1'b0;
    else if (!busy) begin
      if (i_valid) begin busy <= 1'b1; awaddr <= i_addr; wdata <= i_data; aw_done <= 1'b0; w_done <= 1'b0; end
    end else begin
      if (awvalid && awready) aw_done <= 1'b1;
      if (wvalid && wready) w_done <= 1'b1;
      if (bvalid) busy <= 1'b0;                 // one write outstanding: B ends the transaction
    end
  end
endmodule

// ss_axil_ctrl: AXI4-Lite slave implementing the Vitis ap_ctrl_hs register map.
//   0x00 CTRL  [0] ap_start (W1, cleared by HW when accepted) [1] ap_done (clear on read)
//              [2] ap_idle [3] ap_ready
//   0x04 GIE   0x08 IER   0x0C ISR (toggle on write)
//   0x10.. argument registers: ARG[i] at 0x10 + 4*i (32-bit each, 64-bit pointers use two)
module ss_axil_ctrl #(
  parameter int NARGS = 12
) (
  input  logic        clk,
  input  logic        rst,
  input  logic        awvalid, output logic awready, input logic [11:0] awaddr,
  input  logic        wvalid,  output logic wready,  input logic [31:0] wdata, input logic [3:0] wstrb,
  output logic        bvalid,  input  logic bready,  output logic [1:0] bresp,
  input  logic        arvalid, output logic arready, input logic [11:0] araddr,
  output logic        rvalid,  input  logic rready,  output logic [31:0] rdata, output logic [1:0] rresp,
  output logic        ap_start,           // level until the kernel accepts (ap_ready)
  input  logic        ap_ready,           // pulse: start accepted
  input  logic        ap_done,            // pulse: kernel finished
  input  logic        ap_idle,
  output logic [NARGS*32-1:0] args,
  output logic        interrupt
);
  logic [11:0] wa; logic have_aw, have_w; logic [31:0] wd;
  logic done_r, gie, ier0, isr0;
  assign bresp = 2'b00; assign rresp = 2'b00;
  assign awready = !have_aw; assign wready = !have_w;
  assign arready = !rvalid;
  assign interrupt = gie && isr0;
  always_ff @(posedge clk) begin
    if (rst) begin
      have_aw <= 0; have_w <= 0; bvalid <= 0; rvalid <= 0; ap_start <= 0; done_r <= 0;
      gie <= 0; ier0 <= 0; isr0 <= 0; args <= '0;
    end else begin
      if (awvalid && awready) begin wa <= awaddr; have_aw <= 1; end
      if (wvalid && wready) begin wd <= wdata; have_w <= 1; end
      if (have_aw && have_w && !bvalid) begin
        have_aw <= 0; have_w <= 0; bvalid <= 1;
        case (wa)
          12'h000: if (wd[0]) ap_start <= 1'b1;
          12'h004: gie <= wd[0];
          12'h008: ier0 <= wd[0];
          12'h00c: if (wd[0]) isr0 <= isr0 ^ 1'b1;
          default: if (wa >= 12'h010 && wa < 12'h010 + 4 * NARGS) args[((wa - 12'h010) >> 2) * 32 +: 32] <= wd;
        endcase
      end
      if (bvalid && bready) bvalid <= 0;
      if (ap_ready) ap_start <= 1'b0;
      if (ap_done) begin done_r <= 1'b1; if (ier0) isr0 <= 1'b1; end
      if (arvalid && arready) begin
        rvalid <= 1;
        case (araddr)
          12'h000: begin rdata <= {28'd0, ap_ready, ap_idle, done_r, ap_start}; done_r <= 1'b0; end
          12'h004: rdata <= {31'd0, gie};
          12'h008: rdata <= {31'd0, ier0};
          12'h00c: rdata <= {31'd0, isr0};
          default: rdata <= (araddr >= 12'h010 && araddr < 12'h010 + 4 * NARGS) ? args[((araddr - 12'h010) >> 2) * 32 +: 32] : 32'd0;
        endcase
      end
      if (rvalid && rready) rvalid <= 0;
    end
  end
endmodule
