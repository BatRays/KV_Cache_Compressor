// Shared arithmetic helpers (synthesizable). Semantics match python/numerics.py:
//   rsr(v, s)  = (v + 2^(s-1)) >>> s   for s > 0 (round half toward +inf), v for s == 0
//   sat16/32   = signed saturation
function automatic logic signed [63:0] rsr64(input logic signed [63:0] v, input logic [6:0] s);
  logic signed [63:0] half;
  begin
    if (s == 7'd0) rsr64 = v;
    else begin
      half  = 64'sd1 <<< (s - 7'd1);
      rsr64 = (v + half) >>> s;
    end
  end
endfunction

function automatic logic signed [15:0] sat16(input logic signed [63:0] v);
  if (v > 64'sd32767)       sat16 = 16'sh7fff;
  else if (v < -64'sd32768) sat16 = 16'sh8000;
  else                      sat16 = v[15:0];
endfunction

function automatic logic signed [31:0] sat32(input logic signed [63:0] v);
  if (v > 64'sd2147483647)       sat32 = 32'sh7fffffff;
  else if (v < -64'sd2147483648) sat32 = 32'sh80000000;
  else                           sat32 = v[31:0];
endfunction
