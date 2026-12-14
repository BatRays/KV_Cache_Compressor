// ss_mvu: reusable, time-multiplexed matrix-vector unit.
//
// y[r] = rsr(sum_k x[k] * W[r][k] * M[r], S[r])   for r in [0, n_rows)
//
// * 32 lanes: one 256-bit weight word (32 x int8) and one 32-element int16 input
//   chunk per cycle. Rows are stored row-major, n_chunks words per row.
// * Per-row requant entry {S[7:0], M[23:0]} from the rowscale memory.
// * Fully pipelined (1 chunk / cycle, no stalls); results stream out in row order.
//   The weight/rowscale memories are external (latency-1 synchronous reads).
// * The input vector is read through x_chunk_idx -> x_chunk (combinational,
//   provided by the core's activation buffers).
// U55C pipeline adds six dot-product stages and two requantization stages.
// Consumers use y_valid and done, including while the last row drains.
module ss_mvu #(
  parameter int WADDR_W  = 16,
  parameter int RSADDR_W = 14
) (
  input  logic                  clk,
  input  logic                  rst,
  // command
  input  logic                  start,
  input  logic [WADDR_W-1:0]    w_base,
  input  logic [RSADDR_W-1:0]   rs_base,
  input  logic [12:0]           n_rows,
  input  logic [3:0]            n_chunks,
  output logic                  busy,
  output logic                  done,        // pulse after last row output
  // input activation chunk (32 x int16), combinational from the core
  output logic [3:0]            x_chunk_idx,
  input  logic [32*16-1:0]      x_chunk,
  // weight memory (256-bit words, latency 1)
  output logic                  w_re,
  output logic [WADDR_W-1:0]    w_addr,
  input  logic [255:0]          w_data,
  // rowscale memory (latency 1)
  output logic                  rs_re,
  output logic [RSADDR_W-1:0]   rs_addr,
  input  logic [31:0]           rs_data,
  // result stream
  output logic                  y_valid,
  output logic [12:0]           y_row,
  output logic signed [31:0]    y_val32,     // saturated to 32 bits
  output logic signed [15:0]    y_val16      // saturated to 16 bits
);
`include "ss_func.svh"

  // ---------------- stage A: address generation ----------------
  logic        run;
  logic [12:0] row;
  logic [3:0]  chk;
  logic [WADDR_W-1:0] waddr_r;
  assign x_chunk_idx = chk;
  assign w_re   = run;
  assign w_addr = waddr_r;
  assign rs_re  = run;
  assign rs_addr = rs_base + row;

  // pipeline valid/control flags
  logic        a_v, a_first, a_last;  logic [12:0] a_row;
  logic [32*16-1:0] a_x;
  logic        b_v, b_first, b_last;  logic [12:0] b_row;  logic signed [39:0] b_psum; logic [31:0] b_rs;
  logic        c_v;                   logic [12:0] c_row;  logic signed [39:0] c_acc;  logic [31:0] c_rs;
  logic signed [39:0] acc;

  always_ff @(posedge clk) begin
    if (rst) begin
      run <= 1'b0; busy <= 1'b0;
    end else if (start && !busy) begin
      run <= 1'b1; busy <= 1'b1; row <= '0; chk <= '0; waddr_r <= w_base;
    end else if (run) begin
      waddr_r <= waddr_r + 1'b1;
      if (chk == n_chunks - 1) begin
        chk <= '0;
        if (row == n_rows - 1) run <= 1'b0;
        else row <= row + 1'b1;
      end else chk <= chk + 1'b1;
    end else if (busy && done) begin
      busy <= 1'b0;
    end
  end

  // register the stage-A control so it aligns with the latency-1 memory data
  always_ff @(posedge clk) begin
    a_v     <= run && !rst;
    a_first <= (chk == 0);
    a_last  <= (chk == n_chunks - 1);
    a_row   <= row;
    a_x     <= x_chunk;
  end

  // ---------------- stage B: pipelined dot product ----------------
  // U55C: keep the memory response, row number and chunk boundaries together.
  // Do not sample rs_data at the end of the pipeline (it may be a later row).
  localparam int DOT_TAG_W = 2 + 13 + 32;
  ss_dot32_pipe #(.AW(16), .BW(8), .OW(40), .TAG_W(DOT_TAG_W)) u_dot (
    .clk, .rst, .in_valid(a_v), .in_tag({a_first, a_last, a_row, rs_data}),
    .a(a_x), .b(w_data), .y(b_psum),
    .out_valid(b_v), .out_tag({b_first, b_last, b_row, b_rs}));

  // ---------------- stage C: accumulate ----------------
  always_ff @(posedge clk) begin
    c_v <= 1'b0;
    if (b_v) begin
      acc <= b_first ? b_psum : acc + b_psum;
      if (b_last) begin
        c_v <= !rst; c_row <= b_row; c_rs <= b_rs;
        c_acc <= b_first ? b_psum : acc + b_psum;
      end
    end
  end

  // ---------------- stage D: requantise ----------------
  // U55C: separate the scale multiply, rounded shift, and saturation. Keep
  // exactly the original arithmetic, including the unsigned 24-bit multiplier.
  logic signed [63:0] prod, rq;
  logic [6:0] shift;
  logic [12:0] prod_row, rq_row;
  logic prod_v, rq_v;
  always_ff @(posedge clk) begin
    prod   <= $signed(c_acc) * $signed({1'b0, c_rs[23:0]});
    shift  <= c_rs[30:24];
    prod_v <= c_v && !rst;
    prod_row <= c_row;

    rq     <= rsr64(prod, shift);
    rq_v   <= prod_v && !rst;
    rq_row <= prod_row;

    y_valid <= rq_v && !rst;
    y_row   <= rq_row;
    y_val32 <= sat32(rq);
    y_val16 <= sat16(rq);
    done    <= rq_v && !rst && (rq_row == n_rows - 1);
  end
endmodule
