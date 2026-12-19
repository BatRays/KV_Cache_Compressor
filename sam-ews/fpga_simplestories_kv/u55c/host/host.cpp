// XRT host application for the SimpleStories RTL kernels (ss_llm_bram / ss_llm_hbm).
//
//   ss_host --xclbin build/u55c/ss_llm_bram.xclbin --kernel ss_llm_bram
//           --model weights/quant/model_image.bin --prompt ids.txt
//           [--n_gen 32] [--modes 0,1,2,3,4,5,6] [--repeat 3] [--device 0] [--stop_eos] [--out results.jsonl]
//
// ids.txt: whitespace-separated token ids (python/u55c_prepare.py writes them from text).
// The model image is copied to device memory once; the first kernel call loads it into the
// kernel's on-chip RAM (flags bit0), later calls reuse it. For every (mode, repeat) the host
// records the kernel's own cycle counters (from the result buffer) and the host wall-clock time
// of the run() call. Output: one JSON object per run (JSON lines). Nothing here is simulated:
// every number printed comes from the device or from the host clock.
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct Args {
  std::string xclbin, kernel = "ss_llm_bram", model = "weights/quant/model_image.bin", prompt, out;
  unsigned device = 0, n_gen = 32, repeat = 1;
  std::vector<unsigned> modes{0};
  bool stop_eos = false;
};

[[noreturn]] void usage(const char* msg) {
  std::cerr << "error: " << msg << "\n"
            << "usage: ss_host --xclbin F --kernel ss_llm_bram|ss_llm_hbm|ss_llm_grouped --prompt ids.txt [--model F] [--n_gen N]\n"
            << "               [--modes 0,1,..] [--repeat R] [--device D] [--stop_eos] [--out results.jsonl]\n";
  std::exit(2);
}

Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    auto val = [&]() -> std::string { if (i + 1 >= argc) usage(("missing value for " + k).c_str()); return argv[++i]; };
    if (k == "--xclbin") a.xclbin = val();
    else if (k == "--kernel") a.kernel = val();
    else if (k == "--model") a.model = val();
    else if (k == "--prompt") a.prompt = val();
    else if (k == "--out") a.out = val();
    else if (k == "--device") a.device = std::stoul(val());
    else if (k == "--n_gen") a.n_gen = std::stoul(val());
    else if (k == "--repeat") a.repeat = std::stoul(val());
    else if (k == "--stop_eos") a.stop_eos = true;
    else if (k == "--modes") {
      a.modes.clear(); std::stringstream ss(val()); std::string t;
      while (std::getline(ss, t, ',')) a.modes.push_back(std::stoul(t));
    } else usage(("unknown option " + k).c_str());
  }
  if (a.xclbin.empty() || a.prompt.empty()) usage("--xclbin and --prompt are required");
  for (unsigned m : a.modes) {
    if (a.kernel == "ss_llm_grouped") {
      if (m > 7) usage("grouped cache formats are 0..7");
    } else if (m > 6) usage("modes are 0..6");
  }
  return a;
}

std::vector<char> read_file(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + p);
  return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

const char* MODE_NAMES[] = {"INT16", "INT8", "INT4", "GINT4", "P2INT4", "K8V4", "K4V8"};
const char* GROUPED_FORMATS[] = {"int16", "k4v4_sym_pow2", "k8v4_asym_pow2", "k4v4_asym_pow2",
                                "k4v4_sym_exact", "k4v4_asym_exact", "pca24_k16v16", "pca24_k8v8"};

// Data occupied by the valid context, including raw open keys and 49-bit metadata.
uint64_t grouped_live_bytes(unsigned mode, uint64_t positions) {
  if (mode == 6 || mode == 7) {
    unsigned bits = mode == 6 ? 16 : 8;
    uint64_t open = positions % 32, closed = positions - open;
    uint64_t per_head_bits = 24 * bits * (closed + positions) + open * 32 * 16
                           + 48 * (closed / 32 * 24 + positions);
    return per_head_bits;  // 8 heads / 8 bits per byte
  }
  unsigned key_bits = mode == 0 ? 16 : (mode == 2 ? 8 : 4);
  unsigned value_bits = mode == 0 ? 16 : 4;
  uint64_t open = positions % 32, sealed = positions - open;
  uint64_t per_head_bits = 32 * (sealed * key_bits + open * 16 + positions * value_bits)
                         + 49 * (sealed + positions);
  return 8 * per_head_bits / 8;  // four layers, two KV heads
}

const uint32_t MAGIC = 0x53534B56u;

}  // namespace

int main(int argc, char** argv) {
  Args a = parse(argc, argv);
  std::vector<char> model = read_file(a.model);
  std::vector<uint16_t> ids;
  {
    std::ifstream f(a.prompt);
    if (!f) throw std::runtime_error("cannot open " + a.prompt);
    unsigned v;
    while (f >> v) ids.push_back(static_cast<uint16_t>(v));
  }
  if (ids.empty() || ids.size() > 512) usage("prompt must have 1..512 tokens");
  if (ids.size() + a.n_gen > 513) usage("n_prompt + n_gen must be <= 513 (512-position context)");

  xrt::device dev(a.device);
  auto uuid = dev.load_xclbin(a.xclbin);
  xrt::kernel krn(dev, uuid, a.kernel);

  const size_t out_bytes = 32 * (5 + (a.n_gen + 3) / 4 + 1);
  const size_t prompt_bytes = ((ids.size() * 2 + 63) / 64) * 64;
  const size_t kv_bytes = 512 * 1024;                       // INT16 worst case: 16 streams x 512 x 64 B
  xrt::bo bo_model(dev, model.size(), krn.group_id(0));
  xrt::bo bo_prompt(dev, prompt_bytes, krn.group_id(1));
  xrt::bo bo_out(dev, out_bytes, krn.group_id(2));
  xrt::bo bo_kv(dev, kv_bytes, krn.group_id(3));

  bo_model.write(model.data()); bo_model.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  std::vector<uint8_t> pbuf(prompt_bytes, 0);
  std::memcpy(pbuf.data(), ids.data(), ids.size() * 2);
  bo_prompt.write(pbuf.data()); bo_prompt.sync(XCL_BO_SYNC_BO_TO_DEVICE);

  std::FILE* jf = a.out.empty() ? nullptr : std::fopen(a.out.c_str(), "a");
  bool loaded = false;
  int failures = 0;
  const bool grouped = a.kernel == "ss_llm_grouped";
  for (unsigned mode : a.modes) {
    for (unsigned r = 0; r < a.repeat; ++r) {
      uint32_t flags = (loaded ? 0u : 1u) | (a.stop_eos ? 2u : 0u);
      auto t0 = std::chrono::steady_clock::now();
      auto run = krn(bo_model, bo_prompt, bo_out, bo_kv, static_cast<uint32_t>(ids.size()), a.n_gen, mode, flags);
      run.wait();
      auto t1 = std::chrono::steady_clock::now();
      loaded = true;
      bo_out.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
      std::vector<uint32_t> w(out_bytes / 4);
      bo_out.read(w.data());
      auto u64 = [&](int i) { return static_cast<unsigned long long>(w[i]) | (static_cast<unsigned long long>(w[i + 1]) << 32); };
      double host_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      bool ok = w[0] == MAGIC && w[1] == 0 && w[3] == mode && w[4] == ids.size();
      if (!ok) ++failures;
      std::ostringstream js;
      js << "{\"source\":\"U55C hardware\",\"kernel\":\"" << a.kernel << "\",\"mode\":" << mode << ",\"mode_name\":\""
         << (grouped ? GROUPED_FORMATS[mode] : MODE_NAMES[mode]) << "\",\"repeat\":" << r << ",\"flags\":" << flags << ",\"magic_ok\":" << (w[0] == MAGIC)
         << ",\"status\":" << w[1] << ",\"n_prompt\":" << ids.size() << ",\"n_out\":" << w[2]
         << ",\"c_total\":" << w[5] << ",\"c_prefill\":" << w[6] << ",\"c_decode\":" << w[7]
         << ",\"c_mvu\":" << w[8] << ",\"c_logits\":" << w[9] << ",\"c_norm\":" << w[10] << ",\"c_rope\":" << w[11]
         << ",\"c_append\":" << w[12] << ",\"c_attn\":" << w[13] << ",\"c_swiglu\":" << w[14] << ",\"c_emb\":" << w[15];
      if (grouped && ok && w[2] > 0) {
        js << ",\"kv_live_bytes\":" << grouped_live_bytes(mode, ids.size() + w[2] - 1);
      }
      if (!grouped) {
        js << ",\"kv_words_rd\":" << u64(16) << ",\"kv_rd_bursts\":" << u64(18)
           << ",\"kv_words_wr\":" << u64(20) << ",\"kv_bytes_wr\":" << u64(22)
           << ",\"kv_logical_wr\":" << u64(24) << ",\"kv_logical_rd\":" << u64(26)
           << ",\"kv_comp_cycles\":" << u64(30);
      }
      js << ",\"kv_rd_stall\":" << u64(28) << ",\"kv_append_cycles\":" << u64(32)
         << ",\"kv_dec_vectors\":" << u64(34) << ",\"kv_phys_bytes\":" << w[37] << ",\"c_load\":" << w[38]
         << ",\"c_kernel\":" << w[39] << ",\"host_run_ms\":" << host_ms << ",\"tokens\":[";
      unsigned n_out = std::min<unsigned>(w[2], a.n_gen);
      for (unsigned i = 0; i < n_out; ++i) js << (i ? "," : "") << (w[40 + 2 * i] & 0xFFFF);
      js << "],\"token_cycles\":[";
      for (unsigned i = 0; i < n_out; ++i) js << (i ? "," : "") << w[41 + 2 * i];
      js << "],\"prompt\":[";
      for (size_t i = 0; i < ids.size(); ++i) js << (i ? "," : "") << ids[i];
      js << "]}";
      std::cout << js.str() << std::endl;
      if (jf) std::fprintf(jf, "%s\n", js.str().c_str());
    }
  }
  if (jf) std::fclose(jf);
  return failures ? 1 : 0;
}
