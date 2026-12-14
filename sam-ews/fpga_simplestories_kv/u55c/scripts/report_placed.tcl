# Run inside Vivado directly after placement. Save the design first so that
# the diagnostic reports can also be regenerated from this checkpoint.
set out [file normalize [file join [file dirname [info script]] .. .. build u55c placement]]
file mkdir $out
write_checkpoint -force [file join $out placed.dcp]
report_timing -max_paths 10 -file [file join $out critical_paths.rpt]
report_utilization -hierarchical -hierarchical_depth 12 -file [file join $out utilization.rpt]
report_high_fanout_nets -max_nets 30 -file [file join $out fanout.rpt]
report_design_analysis -congestion -file [file join $out congestion.rpt]
puts "Placement reports saved in $out"

# U55C v3: preserve the ten detailed paths above and collect a wider view.
# Keep the checkpoint and the original reports even if an extra report fails.
if {[catch {
  report_timing_summary -max_paths 3 -file [file join $out timing_summary.rpt]
} summary_error]} {
  puts "Supplemental timing summary unavailable. $summary_error"
}
if {[catch {
  report_timing -delay_type max -max_paths 2000 -nworst 1 -sort_by slack \
    -path_type summary -file [file join $out setup_endpoints.rpt]
} detail_error]} {
  puts "Supplemental endpoint report unavailable. $detail_error"
}
