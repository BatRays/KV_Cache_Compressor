# Package an RTL kernel (.xo) for Vitis.
#   vivado -mode batch -source u55c/kernel/package_kernel.tcl -tclargs <kernel_name> <xo_path> <part>
# kernel_name: ss_llm_bram | ss_llm_hbm. <part> is read from the platform by scripts/build_xo.sh
# (platforminfo), never hardcoded here. Run from the repository root.
if {[llength $argv] < 3} { error "usage: -tclargs <kernel_name> <xo_path> <part>" }
set kname [lindex $argv 0]
set xo    [lindex $argv 1]
set part  [lindex $argv 2]
set root  [file normalize [file join [file dirname [info script]] .. ..]]
set work  [file join $root build u55c pack_$kname]
file delete -force $work
file mkdir $work

create_project -force pack_$kname [file join $work proj] -part $part
# RTL (same files the Icarus regression uses) + kernel wrappers
set fl [open [file join $root rtl filelist.f]]
foreach f [split [read $fl] "\n"] { if {[string trim $f] ne ""} { add_files -norecurse [file join $root [string trim $f]] } }
close $fl
add_files -norecurse [list [file join $root u55c kernel rtl ss_axi_engines.sv] \
                           [file join $root u55c kernel rtl ss_u55c_kernel.sv] \
                           [file join $root u55c kernel rtl ss_llm_kernels.sv]]
# headers
foreach h [list [file join $root rtl common ss_params.svh] [file join $root rtl common ss_func.svh] \
                [file join $root u55c kernel rtl ss_kernel_ports.svh]] {
  add_files -norecurse $h
  set_property file_type {Verilog Header} [get_files $h]
}
# LUT initialisation images ($readmemh in synthesis; LUT_DIR = "" so they are found by file name)
set roms {rsqrt_lut.hex rope_lut.hex sigmoid_lut.hex exp2_lut.hex}
if {$kname eq "ss_llm_grouped"} { lappend roms ss_pca24.hex }
foreach l $roms {
  add_files -norecurse [file join $root weights quant $l]
  set_property file_type {Memory Initialization Files} [get_files [file join $root weights quant $l]]
}
set_property include_dirs [list [file join $root rtl common] [file join $root u55c kernel rtl]] [current_fileset]
set_property top $kname [current_fileset]
set_property verilog_define {SYNTHESIS} [current_fileset]
update_compile_order -fileset sources_1

ipx::package_project -root_dir [file join $work ip] -vendor ie421.local -library kernel -taxonomy /KernelIP \
  -import_files -set_current false
ipx::unload_core [file join $work ip component.xml]
ipx::edit_ip_in_project -upgrade true -name edit_$kname -directory [file join $work ip] [file join $work ip component.xml]
set core [ipx::current_core]
set_property name $kname $core
set_property version 1.0 $core
set_property core_revision 1 $core
foreach up [ipx::get_user_parameters -of_objects $core] { ipx::remove_user_parameter [get_property NAME $up] $core }
ipx::infer_bus_interfaces xilinx.com:interface:aximm_rtl:1.0 $core
foreach b {m_axi_gmem m_axi_kv s_axi_control} { ipx::associate_bus_interfaces -busif $b -clock ap_clk $core }
# address space for the control registers
set mm [ipx::add_memory_map s_axi_control $core]
set_property slave_memory_map_ref s_axi_control [ipx::get_bus_interfaces s_axi_control -of_objects $core]
set blk [ipx::add_address_block reg0 $mm]
set_property range 0x1000 $blk
set_property sdx_kernel true $core
set_property sdx_kernel_type rtl $core
set_property ipi_drc {ignore_freq_hz true} $core
set_property supported_families {} $core
set_property auto_family_support_level level_2 $core
ipx::create_xgui_files $core
ipx::update_checksums $core
ipx::check_integrity -kernel $core
ipx::save_core $core
close_project -delete
close_project -delete

package_xo -force -xo_path $xo -kernel_name $kname -ip_directory [file join $work ip] \
  -kernel_xml [file join $root u55c kernel ${kname}.xml]
puts "PACKAGED $kname -> $xo"
