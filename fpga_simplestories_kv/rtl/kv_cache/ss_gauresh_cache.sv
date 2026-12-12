// Select the cache datapath once per inference. Both allocate on-chip storage.
module ss_gauresh_cache #(parameter int CTX=512, parameter BASIS="ss_pca24.hex") (
  input logic clk, rst, ap_start,
  input logic [2:0] mode,
  input logic [3:0] ap_stream, rd_stream,
  input logic [$clog2(CTX)-1:0] ap_pos,
  input logic [511:0] ap_vec,
  output logic ap_busy, ap_done,
  input logic rd_start, rd_ready,
  input logic [$clog2(CTX):0] rd_count,
  output logic rd_valid, rd_active,
  output logic [511:0] rd_vec,
  output logic [31:0] phys_bytes,
  output logic [63:0] append_cycles, read_cycles, read_stalls, decoded_vectors
);
  wire pca = mode >= 6;
  logic [1:0] busy_bus, done_bus, valid_bus, active_bus;
  logic [511:0] data_bus[0:1];
  logic [31:0] scalar_bytes, pca_bytes;
  logic [63:0] scalar_append, scalar_read, scalar_stall, scalar_vectors;
  ss_grouped_cache #(.CTX(CTX)) scalar (
    .clk, .rst, .mode, .ap_start(ap_start && !pca), .ap_stream, .ap_pos, .ap_vec,
    .ap_busy(busy_bus[0]), .ap_done(done_bus[0]), .rd_start(rd_start && !pca),
    .rd_stream, .rd_count, .rd_ready, .rd_valid(valid_bus[0]), .rd_active(active_bus[0]), .rd_vec(data_bus[0]),
    .phys_bytes(scalar_bytes), .append_cycles(scalar_append), .read_cycles(scalar_read),
    .read_stalls(scalar_stall), .decoded_vectors(scalar_vectors));
  ss_pca_cache #(.CTX(CTX), .BASIS(BASIS)) projected (
    .clk, .rst, .mode8(mode == 7), .ap_start(ap_start && pca), .ap_stream, .ap_pos, .ap_vec,
    .ap_busy(busy_bus[1]), .ap_done(done_bus[1]), .rd_start(rd_start && pca),
    .rd_stream, .rd_count, .rd_ready, .rd_valid(valid_bus[1]), .rd_active(active_bus[1]), .rd_vec(data_bus[1]),
    .phys_bytes(pca_bytes));
  assign ap_busy = busy_bus[pca];
  assign ap_done = done_bus[pca];
  assign rd_valid = valid_bus[pca];
  assign rd_active = active_bus[pca];
  assign rd_vec = data_bus[pca];
  assign phys_bytes = scalar_bytes + pca_bytes;
  logic [63:0] pca_append, pca_read, pca_stall, pca_vectors;
  always_ff @(posedge clk) begin
    if (rst) begin pca_append<=0; pca_read<=0; pca_stall<=0; pca_vectors<=0; end
    else begin
      if (busy_bus[1]) pca_append <= pca_append+1;
      if (active_bus[1]) pca_read <= pca_read+1;
      if (valid_bus[1] && !rd_ready) pca_stall <= pca_stall+1;
      if (valid_bus[1] && rd_ready) pca_vectors <= pca_vectors+1;
    end
  end
  assign append_cycles = pca ? pca_append : scalar_append;
  assign read_cycles = pca ? pca_read : scalar_read;
  assign read_stalls = pca ? pca_stall : scalar_stall;
  assign decoded_vectors = pca ? pca_vectors : scalar_vectors;
endmodule
