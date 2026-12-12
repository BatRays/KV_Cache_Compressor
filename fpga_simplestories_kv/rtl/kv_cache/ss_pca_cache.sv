// Gauresh default PCA formats on SimpleStories. A stream is one layer/head/kind.
// One ROM-backed MAC serves forward and inverse projection. Store 24 coefficients
// per sealed vector; Ray's attention consumes reconstructed 32-channel rows.
module ss_pca_cache #(parameter int CTX=512, parameter BASIS="ss_pca24.hex") (
  input logic clk, rst, mode8, ap_start,
  input logic [3:0] ap_stream, rd_stream,
  input logic [$clog2(CTX)-1:0] ap_pos,
  input logic [511:0] ap_vec,
  output logic ap_busy, ap_done,
  input logic rd_start, rd_ready,
  input logic [$clog2(CTX):0] rd_count,
  output logic rd_valid, rd_active,
  output logic [511:0] rd_vec,
  output logic [31:0] phys_bytes
);
  localparam int R=24, W=42, GROUP=32;
  localparam int CW=$clog2(CTX);
  typedef logic signed [W-1:0] coeff_t;
  typedef struct packed {coeff_t base; logic [5:0] shift;} meta_t;
  typedef enum logic [4:0] {IDLE, RAW_FETCH, RAW_LOAD, PROJ_FETCH, PROJ_MAC,
    RANGE_FETCH, RANGE_STEP, SET_SCALE, CODE_FETCH, CODE_WRITE,
    READ_ROW, RAW_SEND, COEFF_FETCH, COEFF_LOAD, INV_FETCH, INV_MAC, SEND} state_t;
  state_t state;
  logic [3:0] stream;
  logic [CW-1:0] row;
  logic [CW:0] count, sealed[0:7];
  logic [4:0] channel, component, sample_idx;
  logic reading;
  wire value_side = stream[0];
  wire [2:0] head = stream[3:1];

  // Only metadata for sealed key groups is live. Values have one record per token.
  (* ram_style="block" *) logic [15:0] payload[0:16*CTX*R-1];
  (* ram_style="block" *) meta_t value_meta[0:8*CTX-1], key_meta[0:8*(CTX/GROUP)*R-1];
  (* ram_style="block" *) logic [511:0] raw_tail[0:8*GROUP-1];
  (* ram_style="block" *) coeff_t tile[0:GROUP*R-1];
  (* rom_style="block" *) logic signed [23:0] basis_rom[0:16*32*R-1];
  initial $readmemh(BASIS, basis_rom);
  // Cache payload, metadata, raw tail and reusable projection workspace. Basis ROM is separate.
  assign phys_bytes = (16*CTX*R*16 + (8*CTX+8*(CTX/GROUP)*R)*$bits(meta_t)
                       + 8*GROUP*512 + GROUP*R*W)/8;

  logic [511:0] input_row, raw_q;
  logic signed [23:0] basis_q;
  coeff_t scratch_q, low, high, decoded[0:R-1];
  logic signed [67:0] accumulator;
  wire inverse = state == INV_MAC;
  wire signed [15:0] input_lane = input_row[channel*16 +:16];
  wire signed [W-1:0] operand = inverse ? decoded[component] : W'(input_lane);
  wire signed [67:0] total = accumulator + operand * basis_q;

  function automatic logic [15:0] reconstruct(input logic signed [67:0] sum);
    logic signed [24:0] q;
    begin
      q = $signed(sum[67:44]);
      if (sum[43] && ((|sum[42:0]) || sum[44])) q = q + 1'b1;
      reconstruct = q < -32768 ? 16'h8000 : q > 32767 ? 16'h7fff : q[15:0];
    end
  endfunction

  function automatic coeff_t rounded(input coeff_t x, input logic [5:0] shift);
    coeff_t q, remainder, half;
    begin
      q = x >>> shift;
      remainder = x - (q <<< shift);
      half = 42'sd1 <<< (shift-1'b1);
      rounded = q + W'(remainder > half || (remainder == half && q[0]));
    end
  endfunction

  wire [W:0] extent = mode8 ? (43'(high) - 43'(low)) :
                       (-low > high ? 43'(-low) : 43'(high));
  logic [5:0] exponent;
  always_comb begin
    // Physical min step 2^-26 on the K (Q10) or V (Q13) grid, with 22 basis fraction bits.
    exponent = value_side ? 9 : 6;
    for (int i=6; i<36; i++)
      if (i >= (value_side ? 9 : 6) && extent > ((mode8 ? 64'd255 : 64'd32767) << i))
        exponent = 6'(i+1);
  end
  meta_t meta, meta_q;
  wire signed [W:0] quant_code = (W+1)'(rounded(scratch_q, meta.shift)) - (W+1)'($signed(meta.base));
  wire [15:0] clipped = mode8 ?
      (quant_code < 0 ? 0 : quant_code > 255 ? 16'd255 : quant_code[15:0]) :
      (quant_code < -32767 ? 16'h8001 : quant_code > 32767 ? 16'h7fff : quant_code[15:0]);
  // Keys are contiguous down the 32-token axis; values are contiguous across components.
  wire [CW-1:0] access_row = !reading && !value_side ? {row[CW-1:5], sample_idx} : row;
  wire [31:0] scalar_addr = stream*CTX*R + (value_side ? access_row*R + component :
      ((access_row >> 5)*R + component)*GROUP + 32'(access_row[4:0]));
  wire [31:0] word_addr = mode8 ? scalar_addr >> 1 : scalar_addr;
  wire [31:0] key_meta_addr = (head*(CTX/GROUP) + (row >> 5))*R + component;
  wire [31:0] value_meta_addr = head*CTX + row;
  wire [4:0] tile_row = value_side ? 5'd0 : sample_idx;
  wire [9:0] tile_addr = 10'(tile_row*R + component);
  wire last_in_range = value_side ? component == R-1 : sample_idx == GROUP-1;
  wire first_in_range = value_side ? component == 0 : sample_idx == 0;
  logic [7:0] first_byte;
  logic [15:0] payload_q;
  wire [7:0] byte_code = scalar_addr[0] ? payload_q[15:8] : payload_q[7:0];
  wire signed [W-1:0] recovered_code = mode8 ? $signed({1'b0,byte_code}) : $signed(payload_q);

  always_ff @(posedge clk) begin
    if (state == IDLE && ap_start && !ap_stream[0]) raw_tail[{ap_stream[3:1],ap_pos[4:0]}] <= ap_vec;
    if (state == RAW_FETCH || state == READ_ROW)
      raw_q <= raw_tail[{head,(reading ? row[4:0] : sample_idx)}];
    if (state == PROJ_FETCH || state == INV_FETCH)
      basis_q <= basis_rom[(stream*32+channel)*R + component];
    if (state == PROJ_MAC && channel == 31) tile[tile_addr] <= W'(total);
    if (state == RANGE_FETCH || state == CODE_FETCH) scratch_q <= tile[tile_addr];
    if (state == SET_SCALE) begin
      if (value_side) value_meta[value_meta_addr] <= {mode8 ? rounded(low,exponent) : 42'd0, exponent};
      else key_meta[key_meta_addr] <= {mode8 ? rounded(low,exponent) : 42'd0, exponent};
    end
    if (state == CODE_WRITE) begin
      if (!mode8) payload[word_addr] <= clipped;
      else if (scalar_addr[0]) payload[word_addr] <= {clipped[7:0],first_byte};
      else first_byte <= clipped[7:0];
    end
    if (state == COEFF_FETCH) begin
      payload_q <= payload[word_addr];
      meta_q <= value_side ? value_meta[value_meta_addr] : key_meta[key_meta_addr];
    end
  end

  assign ap_busy = state != IDLE && !reading;
  assign rd_active = state != IDLE && reading;
  assign rd_valid = state == SEND;
  always_ff @(posedge clk) begin
    ap_done <= 0;
    if (rst) begin
      state <= IDLE; reading <= 0;
      for (int h=0; h<8; h++) sealed[h] <= 0;
    end else case (state)
      IDLE: begin
        channel <= 0; component <= 0; sample_idx <= 0; accumulator <= 0;
        if (ap_start) begin
          reading <= 0; stream <= ap_stream; row <= ap_pos; input_row <= ap_vec;
          if (ap_stream[0]) state <= PROJ_FETCH;
          else begin
            if (ap_pos == 0) sealed[ap_stream[3:1]] <= 0;
            if (ap_pos[4:0] == 31) state <= RAW_FETCH;
            else ap_done <= 1;
          end
        end else if (rd_start && rd_count != 0) begin
          reading <= 1; stream <= rd_stream; row <= 0; count <= rd_count; state <= READ_ROW;
        end
      end
      RAW_FETCH: state <= RAW_LOAD;
      RAW_LOAD: begin input_row <= raw_q; state <= PROJ_FETCH; end
      PROJ_FETCH: state <= PROJ_MAC;
      PROJ_MAC: begin
        state <= PROJ_FETCH; channel <= channel+1'b1; accumulator <= total;
        if (channel == 31) begin
          accumulator <= 0; component <= component+1'b1;
          if (component == R-1) begin
            component <= 0;
            if (value_side || sample_idx == 31) begin sample_idx <= 0; state <= RANGE_FETCH; end
            else begin sample_idx <= sample_idx+1'b1; state <= RAW_FETCH; end
          end
        end
      end
      RANGE_FETCH: state <= RANGE_STEP;
      RANGE_STEP: begin
        if (first_in_range || scratch_q < low) low <= scratch_q;
        if (first_in_range || scratch_q > high) high <= scratch_q;
        if (last_in_range) begin
          if (value_side) component <= 0; else sample_idx <= 0;
          state <= SET_SCALE;
        end else begin
          if (value_side) component <= component+1'b1; else sample_idx <= sample_idx+1'b1;
          state <= RANGE_FETCH;
        end
      end
      SET_SCALE: begin
        meta.base <= mode8 ? rounded(low,exponent) : 0;
        meta.shift <= exponent; state <= CODE_FETCH;
      end
      CODE_FETCH: state <= CODE_WRITE;
      CODE_WRITE: begin
        if (!last_in_range) begin
          if (value_side) component <= component+1'b1; else sample_idx <= sample_idx+1'b1;
          state <= CODE_FETCH;
        end else if (value_side || component == R-1) begin
          if (!value_side) sealed[head] <= {1'b0,row}+1'b1;
          ap_done <= 1; state <= IDLE;
        end else begin
          sample_idx <= 0; component <= component+1'b1; state <= RANGE_FETCH;
        end
      end
      READ_ROW: begin
        component <= 0; channel <= 0; accumulator <= 0;
        state <= !value_side && row >= sealed[head] ? RAW_SEND : COEFF_FETCH;
      end
      RAW_SEND: begin rd_vec <= raw_q; state <= SEND; end
      COEFF_FETCH: state <= COEFF_LOAD;
      COEFF_LOAD: begin
        decoded[component] <= (recovered_code + $signed(meta_q.base)) <<< meta_q.shift;
        if (component == R-1) begin component <= 0; state <= INV_FETCH; end
        else begin component <= component+1'b1; state <= COEFF_FETCH; end
      end
      INV_FETCH: state <= INV_MAC;
      INV_MAC: begin
        accumulator <= total; component <= component+1'b1; state <= INV_FETCH;
        if (component == R-1) begin
          rd_vec[channel*16 +:16] <= reconstruct(total);
          component <= 0; accumulator <= 0; channel <= channel+1'b1;
          if (channel == 31) state <= SEND;
        end
      end
      SEND: if (rd_ready) begin
        row <= row+1'b1;
        state <= {1'b0,row}+1'b1 == count ? IDLE : READ_ROW;
      end
      default: state <= IDLE;
    endcase
  end
endmodule
