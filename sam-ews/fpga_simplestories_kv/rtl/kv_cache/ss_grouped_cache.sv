// On-chip Gauresh cache: mode 0 INT16, 1 symmetric K4/V4, 2 asymmetric K8/V4,
// 3 asymmetric K4/V4 (all powers of two); 4/5 symmetric/asymmetric exact K4/V4.
// Mode is fixed for one inference.
// U55C v2: issue one scalar read per clock, then drain before sending the row.
// CTX is a multiple of 32. The core appends in token order, reads from row zero,
// and serializes appends and attention reads.
module ss_grouped_cache #(parameter int CTX=512) (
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
  wire symmetric = mode < 2 || mode == 4;
  wire exact_scale = mode == 4 || mode == 5;
  wire [4:0] kbits = mode == 0 ? 16 : (mode == 2 ? 8 : 4);
  wire [4:0] vbits = mode == 0 ? 16 : 4;
  localparam int MB = 49;  // signed 20-bit base, 24-bit significand, 5-bit shift
  localparam int ROWS = 8 * CTX;
  // Fixed SRAM reservation for one runtime-selectable bitstream.
  assign phys_bytes = (ROWS * (32*32 + 2*MB) + 8*32*32*16) / 8;

  // Both callers pass signed 16-bit cache values and shifts in 0..13.
  // Round the unsigned magnitude to nearest with ties to even, then
  // restore the sign. This also handles -32768 and a zero shift.
  function automatic integer round_even(input integer x, input integer shift);
    logic [15:0] magnitude;
    logic [28:0] aligned;
    logic [15:0] rounded;
    begin
      magnitude = x[15] ? (16'd0 - x[15:0]) : x[15:0];
      aligned = {magnitude,13'd0} >> shift[3:0];
      rounded = aligned[28:13];
      if (aligned[12] && ((|aligned[11:0]) || aligned[13]))
        rounded = rounded + 16'd1;
      round_even = x[15] ? -$signed({16'd0,rounded}) : $signed({16'd0,rounded});
    end
  endfunction

  function automatic logic [MB-1:0] metadata(input integer low, high, bits, input logic sym);
    integer limit, span, exponent, base;
    begin
      limit = (1 << (sym ? bits-1 : bits))-1;
      span = sym ? ((-low > high) ? -low : high) : high-low;
      exponent = 0;
      for (int i=0; i<13; i++)
        if ((limit << i) < span) exponent = i+1;
      base = sym ? -limit : round_even(low, exponent);
      metadata = {base[19:0], 24'd0, exponent[4:0]};
    end
  endfunction

  function automatic integer group_base(input logic [MB-1:0] meta);
    group_base = int'($signed(meta[48:29]));
  endfunction

  function automatic integer encode(input integer x, bits, input logic sym, input logic [MB-1:0] meta);
    integer code, limit;
    begin
      limit = (1 << bits) - (sym ? 2 : 1);
      code = round_even(x, int'(meta[3:0])) - group_base(meta);
      encode = code < 0 ? 0 : (code > limit ? limit : code);
    end
  endfunction

  typedef enum logic [4:0] {IDLE, WRITE_TAIL, VALUE_RANGE, VALUE_META, VALUE_ENCODE,
    KEY_FETCH_RANGE, KEY_RANGE, KEY_META, KEY_FETCH_CODE, KEY_ENCODE,
    READ_FETCH, READ_DRAIN, READ_SEND} state_t;
  state_t state;
  logic [2:0] head;
  logic is_value;
  logic [$clog2(CTX)-1:0] row;
  logic [$clog2(CTX):0] count, sealed_rows[0:7];
  logic [4:0] lane, sample_idx;
  logic [511:0] input_row;
  wire signed [15:0] x = input_row[lane*16 +: 16];
  logic signed [15:0] low, high;
  logic [MB-1:0] meta;

  (* ram_style="block" *) logic signed [15:0] tail_mem[0:8*32*32-1];
  (* ram_style="block" *) logic [15:0] key_mem[0:ROWS*32-1];
  (* ram_style="block" *) logic [15:0] value_mem[0:ROWS*32-1];
  logic [MB-1:0] key_meta[0:ROWS-1], value_meta[0:ROWS-1];
  logic signed [15:0] tail_q;
  logic [15:0] key_q, value_q, packed_prefix;
  logic [MB-1:0] key_meta_q, value_meta_q;
  wire [4:0] tail_row = (state == KEY_FETCH_RANGE || state == KEY_FETCH_CODE)
                        ? sample_idx : row[4:0];
  wire [$clog2(CTX)-1:0] payload_row = state == KEY_ENCODE
                                     ? ((row >> 5) << 5) + sample_idx : row;
  wire [$clog2(ROWS)-1:0] row_addr = head * CTX + payload_row;
  wire [$clog2(ROWS*32)-1:0] data_addr = {row_addr,lane};
  wire [$clog2(ROWS)-1:0] group_lane = ((row_addr >> 5) << 5) + lane;
  wire [12:0] tail_addr = {head,tail_row,lane};
  wire reading_tail = !is_value && row >= sealed_rows[head];
  wire [MB-1:0] key_params = metadata(int'(low), int'(high), int'(kbits), symmetric);
  wire [MB-1:0] value_params = metadata(int'(low), int'(high), int'(vbits), symmetric);

  // Keys are packed down the time axis of a 32-row tile. Values are packed
  // across each token's features. Both writers emit consecutive scalar codes.
  wire value_side = state == VALUE_ENCODE || (rd_active && is_value);
  wire [4:0] bits_per_code = value_side ? vbits : kbits;
  wire [1:0] pack_shift = bits_per_code == 16 ? 0 : (bits_per_code == 8 ? 1 : 2);
  wire [1:0] last_slot = (2'd1 << pack_shift) - 1'b1;
  wire [$clog2(ROWS*32)-1:0] key_scalar = {group_lane, payload_row[4:0]};
  wire [$clog2(ROWS*32)-1:0] scalar_addr = value_side ? data_addr : key_scalar;
  wire [$clog2(ROWS*32)-1:0] word_addr = scalar_addr >> pack_shift;
  wire [1:0] slot = scalar_addr[1:0] & last_slot;
  wire [3:0] bit_offset = bits_per_code == 8 ? {slot[0],3'b0} : {slot,2'b0};
  wire [15:0] code_mask = bits_per_code == 16 ? 16'hffff :
                          (bits_per_code == 8 ? 16'hff : 16'hf);
  wire signed [15:0] sample_in = value_side ? x : tail_q;
  // U55C v2: the address advances on every issued lane, while the row,
  // stream and mode stay fixed through READ_DRAIN and READ_SEND.
  logic [3:0] offset_q, offset_d;
  logic [15:0] read_word, sample_code, raw_d, raw_q;
  logic [MB-1:0] mem_meta, sample_meta;
  logic [3:0] read_v;
  logic signed [20:0] read_code;
  logic [23:0] read_mantissa;
  logic [4:0] read_fraction;
  logic [15:0] tail_d;
  logic signed [31:0] shifted;
  logic [15:0] shifted_out, tail_out;
  logic simple_v, output_v;
  logic [4:0] received;
  wire use_exact = exact_scale && !reading_tail;
  always_ff @(posedge clk) begin
    read_v <= rst ? '0 : {read_v[2:0], state == READ_FETCH};
    offset_q <= bit_offset;
    // Give the deep memory columns an output register before unpacking.
    read_word <= is_value ? value_q : key_q;
    mem_meta <= is_value ? value_meta_q : key_meta_q;
    offset_d <= offset_q;
    raw_q <= tail_q;

    sample_code <= (read_word >> offset_d) & code_mask;
    sample_meta <= mem_meta;
    raw_d <= raw_q;
    read_code <= 21'(group_base(sample_meta)) + $signed({5'b0,sample_code});
    read_mantissa <= sample_meta[28:5];
    read_fraction <= sample_meta[4:0];
    tail_d <= raw_d;

    simple_v <= !rst && read_v[3] && !use_exact;
    shifted <= 32'(read_code) <<< read_fraction[3:0];
    tail_out <= tail_d;
    output_v <= simple_v && !rst;
    shifted_out <= reading_tail ? tail_out :
                   shifted < -32768 ? 16'h8000 : shifted > 32767 ? 16'h7fff : shifted[15:0];
  end
  wire making_meta = state == KEY_META || state == VALUE_META;
  wire encoding = state == KEY_ENCODE || state == VALUE_ENCODE;
  logic divider_pending;
  wire quant_go = exact_scale && (making_meta || encoding) && !divider_pending;
  logic quant_done;
  logic [23:0] scale_mant;
  logic [4:0] scale_frac;
  logic signed [19:0] quant_result;
  wire [19:0] exact_base = symmetric ? -20'sd7 : quant_result;
  wire [MB-1:0] computed_meta = exact_scale ? {exact_base,scale_mant,scale_frac}
                              : ((state == VALUE_META) ? value_params : key_params);
  wire [15:0] peak = (-(int'(low)) > int'(high)) ? 16'(-int'(low)) : 16'(high);
  wire [15:0] span = symmetric ? peak : 16'(int'(high) - int'(low));
  wire exact_v;
  wire [15:0] exact_reconstruction;
  ss_exact4_codec u_exact (
    .clk, .rst, .start(quant_go), .symmetric, .making_meta, .span,
    .scale_mantissa(scale_mant), .scale_fraction(scale_frac),
    .operand(making_meta ? low : sample_in),
    // U55C v3: the codec generates new metadata internally before dividing.
    .divisor_mantissa(meta[28:5]),
    .divisor_fraction(meta[4:0]),
    .done(quant_done), .rounded_quotient(quant_result),
    .read_valid(read_v[3] && use_exact), .result_valid(exact_v),
    .signed_code(read_code), .read_mantissa, .read_fraction,
    .reconstructed(exact_reconstruction));
  always_ff @(posedge clk) begin
    if (rst || quant_done) divider_pending <= 0;
    else if (quant_go) divider_pending <= 1;
  end
  wire signed [20:0] biased = 21'(quant_result) - 21'(group_base(meta));
  wire [15:0] largest_code = symmetric ? 14 : 15;
  wire [15:0] exact_code = biased < 0 ? 0 :
                           (int'(biased) > int'(largest_code) ? largest_code : biased[15:0]);
  wire [15:0] code_in = exact_scale ? exact_code :
                        16'(encode(int'(sample_in), int'(bits_per_code), symmetric, meta));
  wire [15:0] packed_word = ((slot == 0) ? 16'd0 : packed_prefix) | (code_in << bit_offset);
  wire quant_ready = !exact_scale || quant_done;

  // Separate the synchronous RAM ports from the controller reset to permit inference.
  always_ff @(posedge clk) begin
    if (state == WRITE_TAIL) tail_mem[tail_addr] <= x;
    if (state == KEY_FETCH_RANGE || state == KEY_FETCH_CODE ||
        (state == READ_FETCH && reading_tail)) tail_q <= tail_mem[tail_addr];
    if (state == KEY_META && quant_ready) key_meta[group_lane] <= computed_meta;
    if (state == VALUE_META && quant_ready) value_meta[row_addr] <= computed_meta;
    if (encoding && quant_ready) packed_prefix <= packed_word;
    if (state == KEY_ENCODE && quant_ready && slot == last_slot) key_mem[word_addr] <= packed_word;
    if (state == VALUE_ENCODE && quant_ready && slot == last_slot) value_mem[word_addr] <= packed_word;
    if (state == READ_FETCH && !reading_tail) begin
      if (is_value) begin
        value_q <= value_mem[word_addr];
        value_meta_q <= value_meta[row_addr];
      end else begin
        key_q <= key_mem[word_addr];
        key_meta_q <= key_meta[group_lane];
      end
    end
  end

  assign rd_valid = state == READ_SEND;
  assign rd_active = state == READ_FETCH || state == READ_DRAIN || rd_valid;
  assign ap_busy = state != IDLE && !rd_active;

  always_ff @(posedge clk) begin
    ap_done <= 1'b0;
    if (rst) begin
      state <= IDLE; received <= 0;
      for (int h=0; h<8; h++) sealed_rows[h] <= '0;
      append_cycles <= 0; read_cycles <= 0; read_stalls <= 0; decoded_vectors <= 0;
    end else begin
      if (ap_busy) append_cycles <= append_cycles+1;
      if (rd_active) read_cycles <= read_cycles+1;
      if (rd_valid && !rd_ready) read_stalls <= read_stalls+1;
      if (rd_valid && rd_ready) decoded_vectors <= decoded_vectors+1;
      case (state)
        IDLE: begin
          lane <= 0; sample_idx <= 0;
          if (ap_start) begin
            head <= ap_stream[3:1]; row <= ap_pos; input_row <= ap_vec;
            if (!ap_stream[0] && ap_pos == 0) sealed_rows[ap_stream[3:1]] <= 0;
            state <= ap_stream[0] ? VALUE_RANGE : WRITE_TAIL;
          end else if (rd_start && rd_count != 0) begin
            head <= rd_stream[3:1]; is_value <= rd_stream[0];
            row <= 0; count <= rd_count; state <= READ_FETCH;
          end
        end
        WRITE_TAIL: begin
          lane <= lane+1'b1;
          if (lane == 31) begin
            if (row[4:0] == 31) state <= KEY_FETCH_RANGE;
            else begin ap_done <= 1; state <= IDLE; end
          end
        end
        VALUE_RANGE: begin
          if (lane == 0 || x < low) low <= x;
          if (lane == 0 || x > high) high <= x;
          lane <= lane+1'b1;
          if (lane == 31) state <= VALUE_META;
        end
        VALUE_META: if (quant_ready) begin meta <= computed_meta; state <= VALUE_ENCODE; end
        VALUE_ENCODE: if (quant_ready) begin
          lane <= lane+1'b1;
          if (lane == 31) begin ap_done <= 1; state <= IDLE; end
        end
        KEY_FETCH_RANGE: state <= KEY_RANGE;
        KEY_RANGE: begin
          if (sample_idx == 0 || tail_q < low) low <= tail_q;
          if (sample_idx == 0 || tail_q > high) high <= tail_q;
          sample_idx <= sample_idx+1'b1;
          state <= sample_idx == 31 ? KEY_META : KEY_FETCH_RANGE;
        end
        KEY_META: if (quant_ready) begin meta <= computed_meta; state <= KEY_FETCH_CODE; end
        KEY_FETCH_CODE: state <= KEY_ENCODE;
        KEY_ENCODE: if (quant_ready) begin
          sample_idx <= sample_idx+1'b1;
          state <= KEY_FETCH_CODE;
          if (sample_idx == 31) begin
            lane <= lane+1'b1;
            state <= KEY_FETCH_RANGE;
            if (lane == 31) begin
              sealed_rows[head] <= {1'b0,row}+1'b1; ap_done <= 1; state <= IDLE;
            end
          end
        end
        READ_FETCH: begin
          lane <= lane+1'b1;
          if (lane == 31) state <= READ_DRAIN;
        end
        READ_DRAIN: ; // the output counter below retires the final lane
        READ_SEND: if (rd_ready) begin
          row <= row+1'b1;
          state <= {1'b0,row}+1'b1 == count ? IDLE : READ_FETCH;
        end
        default: state <= IDLE;
      endcase
      // After 32 ordered results the first lane is in bits [15:0]. No
      // variable write index or further shifts while the reader stalls.
      if (exact_v || output_v) begin
        rd_vec <= {(exact_v ? exact_reconstruction : shifted_out),rd_vec[511:16]};
        received <= received + 1'b1;
        if (received == 31) state <= READ_SEND;
      end
    end
  end
endmodule
