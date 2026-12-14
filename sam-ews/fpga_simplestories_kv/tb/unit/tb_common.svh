// Common testbench helpers: error counting and a final RESULT line checked by the unit target in the Makefile
int n_checks = 0, n_errors = 0, rc_;
`define CHECK(cond, msg) begin n_checks++; if (!(cond)) begin n_errors++; if (n_errors <= 10) $display("ERROR: %s", msg); end end
`define FINISH(name) begin $display("RESULT %s %s %0d/%0d", (n_errors == 0 && n_checks > 0) ? "PASS" : "FAIL", name, n_checks - n_errors, n_checks); $finish; end
`define TV "test_vectors/unit/"
