// Exact-scale INT4 uses the float32 scale, division and reconstruction roundings
// of Gauresh's qdq_last. Inputs and outputs are in Ray's signed 16-bit grid.
// A binary significand and a fractional-bit count suffice for this bounded range.
module ss_exact4_codec (
  input logic clk, rst, start, symmetric,
  input logic [15:0] span,
  output logic [23:0] scale_mantissa,
  output logic [4:0] scale_fraction,
  input logic signed [15:0] operand,
  input logic [23:0] divisor_mantissa,
  input logic [4:0] divisor_fraction,
  output logic done,
  output logic signed [19:0] rounded_quotient,
  input logic signed [20:0] signed_code,
  input logic [23:0] read_mantissa,
  input logic [4:0] read_fraction,
  output logic [15:0] reconstructed
);
  function automatic integer highest_bit(input logic [47:0] value);
    highest_bit = 0;
    for (int i=1; i<48; i++) if (value[i]) highest_bit = i;
  endfunction

  function automatic logic [47:0] round_shift(input logic [47:0] value, input integer shift);
    logic [47:0] whole, remn, half;
    begin
      if (shift <= 0) round_shift = value << (-shift);
      else begin
        whole = value >> shift;
        remn = value - (whole << shift);
        half = 48'd1 << (shift-1);
        round_shift = whole + ((remn > half) || (remn == half && whole[0]));
      end
    end
  endfunction

  // scale = float32(span / 7 or 15). Both denominators are odd, so the
  // significand cannot have an exact half-integer remainder.
  integer exponent;
  logic [31:0] limit, numerator, sig;
  always_comb begin
    limit = symmetric ? 7 : 15;
    exponent = highest_bit(48'(span)) - (symmetric ? 2 : 3);
    if (exponent >= 0) begin
      if (span < (limit << exponent)) exponent = exponent-1;
    end else if ((32'(span) << (-exponent)) < limit) exponent = exponent-1;
    scale_fraction = 5'(23-exponent);
    numerator = (32'(span) << scale_fraction) + (limit >> 1);
    sig = symmetric ? numerator / 7 : numerator / 15;
    scale_mantissa = sig[23:0];
    if (span == 0) begin
      // A constant group reconstructs the original integer exactly.
      scale_mantissa = 24'h800000; scale_fraction = 23;
    end
  end

  // Normalize the integer/mantissa quotient, get its 24 significand bits,
  // round it to binary32, then apply torch.round (ties to even).
  wire [15:0] magnitude = operand[15] ? -operand : operand;
  integer leading, ratio_exp;
  logic [47:0] dividend;
  always_comb begin
    leading = highest_bit(48'(magnitude));
    ratio_exp = leading-23;
    if ((32'(magnitude) << (23-leading)) < divisor_mantissa) ratio_exp = ratio_exp-1;
    dividend = 48'(magnitude) << (23-ratio_exp);
  end
  logic [47:0] quotient;
  logic [23:0] numerator_lo, denominator;
  logic signed [6:0] binary_exp;
  logic negative;
  ss_divu #(.NW(48), .DW(24)) u_div(
    .clk, .rst, .start, .n(dividend), .d(divisor_mantissa), .busy(), .done, .q(quotient));
  always_ff @(posedge clk) if (start) begin
    numerator_lo <= dividend[23:0]; denominator <= divisor_mantissa;
    binary_exp <= 7'(ratio_exp + int'(divisor_fraction));
    negative <= operand[15];
  end
  // Remainder is less than the 24-bit denominator, so its low 24 bits suffice.
  wire [23:0] remainder_bits = numerator_lo - quotient[23:0] * denominator;
  wire [24:0] twice_rem = {remainder_bits, 1'b0};
  wire [24:0] rounded_sig = {1'b0,quotient[23:0]}
                        + ((twice_rem > denominator) || (twice_rem == denominator && quotient[0]));
  wire [19:0] qmag = 20'(round_shift(48'(rounded_sig), 23-int'(binary_exp)));
  assign rounded_quotient = negative ? -$signed(qmag) : $signed(qmag);

  // float32(code * scale), followed by the reference's conversion to INT16.
  wire [20:0] code_mag = signed_code[20] ? -signed_code : signed_code;
  wire [47:0] product = code_mag * read_mantissa;
  integer discard;
  logic [47:0] fp_sig, out_mag;
  always_comb begin
    discard = highest_bit(product)-23;
    if (discard < 0) discard = 0;
    fp_sig = round_shift(product, discard);
    out_mag = round_shift(fp_sig, int'(read_fraction)-discard);
    if (signed_code[20]) reconstructed = out_mag >= 32768 ? 16'h8000 : -out_mag[15:0];
    else reconstructed = out_mag >= 32767 ? 16'h7fff : out_mag[15:0];
  end
endmodule
