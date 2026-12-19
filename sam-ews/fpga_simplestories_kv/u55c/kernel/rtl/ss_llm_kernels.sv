// Vitis kernel top modules (module name == kernel name), one per KV-storage variant.
//   ss_llm_bram : KV cache in on-chip memory (m_axi_kv present but idle)
//   ss_llm_hbm  : KV cache in HBM through m_axi_kv (ss_kv_mem_axi)
module ss_llm_bram #(parameter LUT_DIR = "") (
`include "ss_kernel_ports.svh"
);
  ss_u55c_kernel #(.KV_HBM(1'b0), .LUT_DIR(LUT_DIR)) u_kernel (.*);
endmodule

module ss_llm_hbm #(parameter LUT_DIR = "") (
`include "ss_kernel_ports.svh"
);
  ss_u55c_kernel #(.KV_HBM(1'b1), .LUT_DIR(LUT_DIR)) u_kernel (.*);
endmodule

module ss_llm_grouped #(parameter LUT_DIR = "") (
`include "ss_kernel_ports.svh"
);
  ss_u55c_kernel #(.GROUPED_CACHE(1'b1), .LUT_DIR(LUT_DIR)) u_kernel (.*);
endmodule
