// Exact-scale INT4 uses the float32 scale, division and reconstruction roundings
// of Gauresh's qdq_last. Inputs and outputs are in Ray's signed 16-bit grid.
// A binary significand and a fractional-bit count suffice for this bounded range.
module ss_exact4_codec (
  input logic clk, rst, start, symmetric, making_meta,
  input logic [15:0] span,
  output logic [23:0] scale_mantissa,
  output logic [4:0] scale_fraction,
  input logic signed [15:0] operand,
  input logic [23:0] divisor_mantissa,
  input logic [4:0] divisor_fraction,
  output logic done,
  output logic signed [19:0] rounded_quotient,
  input logic read_valid,
  output logic result_valid,
  input logic signed [20:0] signed_code,
  input logic [23:0] read_mantissa,
  input logic [4:0] read_fraction,
  output logic [15:0] reconstructed
);
  // U55C v3: the caller issues only one write request at a time. For a
  // group header we first compute the exact scale, then divide the minimum
  // by it. For subsequent samples the caller provides the saved scale.
  // The independent read pipeline below is unchanged.
  typedef enum logic [3:0] {Q_IDLE, Q_PREP, Q_SCALE, Q_WAIT, Q_ALIGN,
    Q_DIV, Q_FP, Q_SHIFT, Q_ROUND, Q_SIGN} quant_state_t;
  quant_state_t qstate;
  logic [15:0] span_q, magnitude;
  logic new_scale, negative;
  logic [3:0] limit;
  logic [4:0] fraction_next, norm_shift, steps;
  logic [5:0] quant_shift;
  logic [23:0] normalized, significand;
  logic [24:0] partial, sig_rounded;
  logic [49:0] quant_aligned;
  logic [19:0] integer_mag;

  // For span > 0, fraction = 23 - floor(log2(span / limit)).
  // Compare span*16 with fixed thresholds. The smallest exponent is -4
  // and the largest is 13. A constant group uses a scale of exactly 1.
  always_comb begin
    fraction_next = (span_q == 0) ? 5'd23 : 5'd27;
    for (int b=1; b<=17; b++)
      if ({1'b0, span_q, 4'b0} >= (21'(limit) << b)) fraction_next = 5'(27-b);
  end
  logic [4:0] magnitude_shift;
  always_comb begin
    magnitude_shift = 5'd23;
    for (int i=1; i<16; i++)
      if (magnitude[i]) magnitude_shift = 5'(23-i);
  end

  // The normalized numerator is below 15 * 2^24. Both scale denominators
  // are odd, so adding floor(limit/2) rounds without a half-way tie.
  wire [27:0] scale_n = (28'(span_q) << scale_fraction) + 28'(limit[3:1]);
  logic [27:0] scale_q;
  logic scale_done;
  ss_divu #(.NW(28), .DW(4)) u_scale_div (
    .clk, .rst, .start(qstate == Q_SCALE), .n(scale_n), .d(limit),
    .busy(), .done(scale_done), .q(scale_q));

  // Normalization skips the leading zero quotient bits of the old 48-bit
  // divider. Generate 24 binary32 bits and keep the remainder for rounding.
  wire adjust = normalized < scale_mantissa;
  wire [25:0] difference = {1'b0,partial} - {2'b0,scale_mantissa};
  wire [23:0] residue = difference[25] ? partial[23:0] : difference[23:0];
  wire inc_sig = (partial > {1'b0,scale_mantissa}) ||
                 (partial == {1'b0,scale_mantissa} && significand[0]);
  wire inc_mag = quant_aligned[24] && ((|quant_aligned[23:0]) || quant_aligned[25]);

  always_ff @(posedge clk) begin
    done <= 1'b0;
    if (rst) qstate <= Q_IDLE;
    else case (qstate)
      Q_IDLE: if (start) begin
        negative <= operand[15];
        magnitude <= operand[15] ? (16'd0 - $unsigned(operand)) : $unsigned(operand);
        span_q <= span;
        limit <= symmetric ? 4'd7 : 4'd15;
        new_scale <= making_meta;
        scale_mantissa <= divisor_mantissa;
        scale_fraction <= divisor_fraction;
        qstate <= Q_PREP;
      end
      Q_PREP: begin
        norm_shift <= magnitude_shift;
        normalized <= 24'(magnitude) << magnitude_shift;
        if (new_scale) begin
          scale_fraction <= fraction_next;
          qstate <= Q_SCALE;
        end else qstate <= Q_ALIGN;
      end
      Q_SCALE: qstate <= Q_WAIT;
      Q_WAIT: if (scale_done) begin
        scale_mantissa <= (span_q == 0) ? 24'h800000 : scale_q[23:0];
        qstate <= Q_ALIGN;
      end
      Q_ALIGN: begin
        // The adjusted ratio lies in [1,2) or is zero.
        partial <= adjust ? {normalized,1'b0} : {1'b0,normalized};
        quant_shift <= 6'd23 + 6'(norm_shift) + 6'(adjust) - 6'(scale_fraction);
        significand <= '0;
        steps <= 5'd24;
        qstate <= Q_DIV;
      end
      Q_DIV: begin
        partial <= {residue,1'b0};
        significand <= {significand[22:0], !difference[25]};
        steps <= steps - 1'b1;
        if (steps == 1) qstate <= Q_FP;
      end
      Q_FP: begin
        // partial now holds twice the remainder. First round to binary32.
        sig_rounded <= {1'b0,significand} + 25'(inc_sig);
        qstate <= Q_SHIFT;
      end
      Q_SHIFT: begin
        quant_aligned <= {sig_rounded,25'd0} >> quant_shift;
        qstate <= Q_ROUND;
      end
      Q_ROUND: begin
        // Second round is torch.round, also ties to even.
        integer_mag <= quant_aligned[44:25] + 20'(inc_mag);
        qstate <= Q_SIGN;
      end
      Q_SIGN: begin
        rounded_quotient <= negative ? -$signed(integer_mag) : $signed(integer_mag);
        done <= 1'b1;
        qstate <= Q_IDLE;
      end
      default: qstate <= Q_IDLE;
    endcase
  end

  // U55C v2: separate the memory read, exact multiply and both rounds.
  // One accepted INT4 code enters per clock. Only valid bits need reset.
  // The 21 x 24 unsigned product is split so each partial fits one DSP.
  logic [20:0] mag_q;
  logic [23:0] mant_q;
  logic [37:0] prod_lo;
  logic [30:0] prod_hi;
  logic [44:0] product, norm_product;
  logic [4:0] discard, frac_q[0:3];
  logic signed [6:0] shift_q, shift_d;
  logic [7:0] v, negative_q;
  logic [45:0] fp_aligned;
  logic [24:0] fp_sig;
  logic [55:0] int_aligned;
  logic [24:0] out_mag;

  // At most 21 low product bits can be discarded. Keep those bits for
  // guard/sticky rounding, avoiding a shift-back and a wide subtract.
  // The exact result may need a left shift when converting to INT16.
  logic [4:0] leading_shift;
  always_comb begin
    leading_shift = 0;
    for (int i=24; i<45; i++)
      if (product[i]) leading_shift = 5'(i-23);
  end
  wire inc_fp = fp_aligned[20] && ((|fp_aligned[19:0]) || fp_aligned[21]);
  wire inc_int = int_aligned[30] && ((|int_aligned[29:0]) || int_aligned[31]);
  always_ff @(posedge clk) begin
    v <= rst ? '0 : {v[6:0], read_valid};
    negative_q <= {negative_q[6:0], signed_code[20]};
    frac_q[0] <= read_fraction;
    for (int i=1; i<4; i++) frac_q[i] <= frac_q[i-1];

    mag_q <= signed_code[20] ? -signed_code : signed_code;
    mant_q <= read_mantissa;
    prod_lo <= mag_q[13:0] * mant_q;
    prod_hi <= mag_q[20:14] * mant_q;
    product <= {7'd0, prod_lo} + {prod_hi, 14'b0};

    discard <= leading_shift;
    norm_product <= product;
    fp_aligned <= 46'({norm_product, 21'd0} >> discard);
    shift_q <= $signed({2'b00,frac_q[3]}) - $signed({2'b00,discard});
    fp_sig <= fp_aligned[45:21] + 25'(inc_fp);
    shift_d <= shift_q;

    // For a negative shift the normalized magnitude is already >= 2^23,
    // above either saturation threshold. No left shifter is needed.
    int_aligned <= {fp_sig,31'd0} >> (shift_d[6] ? 5'd0 : shift_d[4:0]);
    out_mag <= int_aligned[55:31] + 25'(inc_int);
    result_valid <= v[7] && !rst;
    if (negative_q[7]) reconstructed <= out_mag >= 32768 ? 16'h8000 : -out_mag[15:0];
    else reconstructed <= out_mag >= 32767 ? 16'h7fff : out_mag[15:0];
  end
endmodule
