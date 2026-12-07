# Out-of-context synthesis (+ optional placement/routing) of a kernel top for resource and timing
# estimates without a platform.
#   vivado -mode batch -source u55c/scripts/synth_ooc.tcl -tclargs <top> <part> [clock_MHz] [impl]
# <top>: ss_llm_bram | ss_llm_hbm | ss_kvbench_kernel. <part>: the U55C FPGA part, read by
# u55c/scripts/synth_ooc.sh from the installed platform (platforminfo), never hardcoded.
# Reports go to build/u55c/ooc_<top>/. These are tool estimates for the kernel alone (no shell);
# the post-link timing of the full xclbin is the number that counts.
if {[llength $argv] < 2} { error "usage: -tclargs <top> <part> [clock_MHz] [impl]" }
set top  [lindex $argv 0]
set part [lindex $argv 1]
set mhz  [expr {[llength $argv] > 2 ? [lindex $argv 2] : 300}]
set impl [expr {[llength $argv] > 3 ? [lindex $argv 3] : 0}]
set root [file normalize [file join [file dirname [info script]] .. ..]]
set out  [file join $root build u55c ooc_$top]
file mkdir $out
set fl [open [file join $root rtl filelist.f]]
foreach f [split [read $fl] "\n"] { if {[string trim $f] ne ""} { read_verilog -sv [file join $root [string trim $f]] } }
close $fl
read_verilog -sv [list [file join $root u55c kernel rtl ss_axi_engines.sv] [file join $root u55c kernel rtl ss_u55c_kernel.sv] \
                       [file join $root u55c kernel rtl ss_llm_kernels.sv] [file join $root u55c kernel rtl ss_kvbench_kernel.sv]]
foreach l {rsqrt_lut.hex rope_lut.hex sigmoid_lut.hex exp2_lut.hex} { file copy -force [file join $root weights quant $l] [pwd] }
synth_design -top $top -part $part -mode out_of_context -include_dirs [list [file join $root rtl common] [file join $root u55c kernel rtl]] \
  -verilog_define SYNTHESIS
create_clock -name ap_clk -period [expr {1000.0 / $mhz}] [get_ports ap_clk]
report_utilization -file [file join $out utilization_synth.rpt]
report_utilization -hierarchical -hierarchical_depth 4 -file [file join $out utilization_hier_synth.rpt]
report_timing_summary -file [file join $out timing_synth.rpt]
if {$impl} {
  opt_design; place_design; phys_opt_design; route_design
  report_utilization -file [file join $out utilization_impl.rpt]
  report_timing_summary -file [file join $out timing_impl.rpt]
  report_power -file [file join $out power_impl.rpt]
}
puts "OOC reports in $out"
