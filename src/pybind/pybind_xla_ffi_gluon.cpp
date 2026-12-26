// Copyright © Advanced Micro Devices, Inc. All rights reserved.
//
// MIT License
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// XLA FFI targets that launch precompiled Triton or Gluon kernels
// (python/mori/ops/_gluon_gemm/compile.py) on XLA's stream:
//   mori_gluon_call       one kernel: buffers, then i32 scalars;
//   mori_gluon_cco_call   the same after the device's CCO handles;
//   mori_gluon_cco_chain  several kernels in order, each with its own argument
//                         recipe (CCO handles, window addresses, buffers);
//   mori_fused_op         a fused operator named by its attributes (op and
//                         shape), its chain resolved by a Python callback
//                         when XLA instantiates the call, for code emitted
//                         without the kernels in hand (an XLA pass).

#include <hip/hip_runtime.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "src/pybind/mori.hpp"
#include "xla/ffi/api/c_api.h"
#include "xla/ffi/api/ffi.h"

namespace py = pybind11;
using namespace xla::ffi;

namespace {

// Switches the calling thread to `target` and restores its device on scope
// exit, so the switch does not leak into XLA's worker-thread state.
class ScopedDevice {
 public:
  explicit ScopedDevice(int target) {
    if (hipGetDevice(&saved_) != hipSuccess || saved_ == target) return;
    restore_ = hipSetDevice(target) == hipSuccess;
  }
  ~ScopedDevice() {
    if (restore_) (void)hipSetDevice(saved_);
  }
  ScopedDevice(const ScopedDevice&) = delete;
  ScopedDevice& operator=(const ScopedDevice&) = delete;

 private:
  int saved_ = -1;
  bool restore_ = false;
};

void Check(hipError_t err, const std::string& what) {
  if (err != hipSuccess) {
    throw std::runtime_error("mori_gluon_call: " + what + ": " + hipGetErrorString(err));
  }
}

// A module belongs to the device that was current when it was loaded, and XLA
// runs one executable on several devices of a process, so code objects are
// loaded once per device. Modules stay loaded for the life of the process.
hipFunction_t GetFunction(int device, const std::string& path, const std::string& symbol) {
  static std::mutex mu;
  static std::map<std::tuple<int, std::string, std::string>, hipFunction_t> functions;
  std::lock_guard<std::mutex> lock(mu);
  auto key = std::make_tuple(device, path, symbol);
  if (auto it = functions.find(key); it != functions.end()) return it->second;
  ScopedDevice guard(device);
  hipModule_t module;
  Check(hipModuleLoad(&module, path.c_str()), "cannot load " + path);
  hipFunction_t function;
  hipError_t err = hipModuleGetFunction(&function, module, symbol.c_str());
  if (err != hipSuccess) {
    (void)hipModuleUnload(module);
    Check(err, "no kernel " + symbol + " in " + path);
  }
  functions.emplace(key, function);
  return function;
}

// The CCO handles of each device this process drives, set by
// mori.jax.cco.init(): the DevComm's device copy, the workspace window and the
// window's local address.
struct CcoDevice {
  uint64_t dev_comm = 0;
  uint64_t window = 0;
  uint64_t base = 0;
};

std::mutex cco_mu;
std::map<int, CcoDevice> cco_devices;

CcoDevice GetCcoDevice(int device) {
  std::lock_guard<std::mutex> lock(cco_mu);
  auto it = cco_devices.find(device);
  if (it == cco_devices.end()) {
    throw std::runtime_error("mori_gluon_cco_call: no CCO state on device " +
                             std::to_string(device) + "; call mori.jax.cco.init(mesh) first");
  }
  return it->second;
}

void* AllocateScratch(ScratchAllocator& scratch, int64_t blocks, int64_t size, int64_t align,
                      const char* which) {
  if (size <= 0) return nullptr;
  auto ptr = scratch.Allocate(static_cast<size_t>(blocks * size), static_cast<size_t>(align));
  if (!ptr.has_value()) {
    throw std::runtime_error(std::string("mori_gluon_call: cannot allocate ") + which + " scratch");
  }
  return *ptr;
}

// The launch of one call site, built from its attributes when XLA instantiates
// the custom call. XLA instantiates once per executable, without a device, and
// may run the executable on several devices, so the kernel is resolved per
// device at its first launch there.
struct GluonCallState {
  static TypeId id;

  std::string code_object;
  std::string symbol;
  unsigned block = 0;
  unsigned shared = 0;
  std::array<unsigned, 3> grid{};
  std::vector<int32_t> scalars;
  int64_t global_scratch_size = 0;
  int64_t global_scratch_align = 1;
  int64_t profile_scratch_size = 0;
  int64_t profile_scratch_align = 1;

  hipFunction_t Function(int device) {
    std::lock_guard<std::mutex> lock(mu);
    hipFunction_t& function = functions[device];
    if (function == nullptr) function = GetFunction(device, code_object, symbol);
    return function;
  }

 private:
  std::mutex mu;
  std::map<int, hipFunction_t> functions;
};

TypeId GluonCallState::id = {};

ErrorOr<std::unique_ptr<GluonCallState>> GluonCallInstantiate(
    std::string_view code_object, std::string_view symbol, int32_t num_warps, int32_t warp_size,
    int32_t shared, Span<const int64_t> grid, Span<const int32_t> scalars,
    int64_t global_scratch_size, int64_t global_scratch_align, int64_t profile_scratch_size,
    int64_t profile_scratch_align) {
  if (grid.size() != 3) {
    return Error::InvalidArgument("mori_gluon_call: grid must have 3 dimensions");
  }
  auto state = std::make_unique<GluonCallState>();
  state->code_object = std::string(code_object);
  state->symbol = std::string(symbol);
  state->block = static_cast<unsigned>(warp_size * num_warps);
  state->shared = static_cast<unsigned>(shared);
  for (size_t i = 0; i < 3; ++i) state->grid[i] = static_cast<unsigned>(grid[i]);
  state->scalars.assign(scalars.begin(), scalars.end());
  state->global_scratch_size = global_scratch_size;
  state->global_scratch_align = global_scratch_align;
  state->profile_scratch_size = profile_scratch_size;
  state->profile_scratch_align = profile_scratch_align;
  return state;
}

XLA_FFI_DEFINE_HANDLER(GluonCallInstantiateHandler, GluonCallInstantiate,
                       Ffi::BindInstantiate()
                           .Attr<std::string_view>("code_object")
                           .Attr<std::string_view>("symbol")
                           .Attr<int32_t>("num_warps")
                           .Attr<int32_t>("warp_size")
                           .Attr<int32_t>("shared")
                           .Attr<Span<const int64_t>>("grid")
                           .Attr<Span<const int32_t>>("scalars")
                           .Attr<int64_t>("global_scratch_size")
                           .Attr<int64_t>("global_scratch_align")
                           .Attr<int64_t>("profile_scratch_size")
                           .Attr<int64_t>("profile_scratch_align"));

// The kernel's arguments are the operand buffers, the result buffers and the
// 32-bit scalars, in that order, after the device's DevComm and window handles
// when `cco` is set. Triton's HIP launch ABI appends two hidden pointers,
// global then profile scratch: null when the kernel declares no scratch,
// otherwise `size` bytes per block.
Error Launch(hipStream_t stream, ScratchAllocator& scratch, GluonCallState* state,
             RemainingArgs& args, RemainingRets& rets, bool cco) try {
  int device = -1;
  Check(hipStreamGetDevice(stream, &device), "cannot get the stream's device");
  CcoDevice handles;
  if (cco) handles = GetCcoDevice(device);

  std::vector<void*> buffers;
  buffers.reserve(args.size() + rets.size());
  for (size_t i = 0; i < args.size(); ++i) {
    auto arg = args.get<AnyBuffer>(i);
    if (arg.has_error()) return arg.error();
    buffers.push_back(arg->untyped_data());
  }
  for (size_t i = 0; i < rets.size(); ++i) {
    auto ret = rets.get<AnyBuffer>(i);
    if (ret.has_error()) return ret.error();
    buffers.push_back((*ret)->untyped_data());
  }
  std::vector<int32_t> ints = state->scalars;
  const auto& grid = state->grid;
  const int64_t blocks = int64_t{grid[0]} * grid[1] * grid[2];
  void* global = AllocateScratch(scratch, blocks, state->global_scratch_size,
                                 state->global_scratch_align, "global");
  void* profile = AllocateScratch(scratch, blocks, state->profile_scratch_size,
                                  state->profile_scratch_align, "profile");

  std::vector<void*> params;
  params.reserve(buffers.size() + ints.size() + 4);
  if (cco) {
    params.push_back(&handles.dev_comm);
    params.push_back(&handles.window);
  }
  for (auto& buffer : buffers) params.push_back(&buffer);
  for (auto& value : ints) params.push_back(&value);
  params.push_back(&global);
  params.push_back(&profile);

  hipFunction_t function = state->Function(device);
  ScopedDevice guard(device);
  Check(hipModuleLaunchKernel(function, grid[0], grid[1], grid[2], state->block, 1, 1,
                              state->shared, stream, params.data(), nullptr),
        "cannot launch " + state->symbol);
  return Error::Success();
} catch (const std::exception& e) {
  return Error::Internal(e.what());
}

Error GluonCallImpl(hipStream_t stream, ScratchAllocator scratch, GluonCallState* state,
                    RemainingArgs args, RemainingRets rets, Dictionary /*attrs*/) {
  return Launch(stream, scratch, state, args, rets, /*cco=*/false);
}

Error GluonCcoCallImpl(hipStream_t stream, ScratchAllocator scratch, GluonCallState* state,
                       RemainingArgs args, RemainingRets rets, Dictionary /*attrs*/) {
  return Launch(stream, scratch, state, args, rets, /*cco=*/true);
}

XLA_FFI_DEFINE_HANDLER(GluonCallHandler, GluonCallImpl,
                       Ffi::Bind()
                           .Ctx<PlatformStream<hipStream_t>>()
                           .Ctx<ScratchAllocator>()
                           .Ctx<State<GluonCallState>>()
                           .RemainingArgs()
                           .RemainingRets()
                           .Attrs());

XLA_FFI_DEFINE_HANDLER(GluonCcoCallHandler, GluonCcoCallImpl,
                       Ffi::Bind()
                           .Ctx<PlatformStream<hipStream_t>>()
                           .Ctx<ScratchAllocator>()
                           .Ctx<State<GluonCallState>>()
                           .RemainingArgs()
                           .RemainingRets()
                           .Attrs());

// A chain of kernels launched in order on one stream, each with an argument
// recipe: 0 the DevComm, 1 the window handle, 2 the window's local address
// plus the kernel's next offset (a kernel argument, so the compiler knows it
// is wave-uniform), 3 + b the call's buffer b (operands, then results), -1
// scratch of the next offset's size, allocated for the launch, -2 the next
// offset itself (a 64-bit integer argument). The kernel's i32 scalars and
// Triton's two hidden scratch pointers follow.
struct ChainKernel {
  std::unique_ptr<GluonCallState> call;
  std::vector<int32_t> recipe;
  std::vector<int64_t> offsets;
};

struct GluonChainState {
  static TypeId id;
  std::vector<ChainKernel> kernels;
};

TypeId GluonChainState::id = {};

template <typename T>
T Get(Dictionary& attrs, const std::string& name) {
  auto v = attrs.get<T>(name);
  if (v.has_error()) throw std::runtime_error("mori_gluon_cco_chain: attribute " + name);
  return *v;
}

ErrorOr<std::unique_ptr<GluonChainState>> GluonChainInstantiate(Dictionary attrs) try {
  auto state = std::make_unique<GluonChainState>();
  const int32_t n = Get<int32_t>(attrs, "kernels");
  for (int32_t i = 0; i < n; ++i) {
    const std::string k = "k" + std::to_string(i) + "_";
    auto call = GluonCallInstantiate(
        Get<std::string_view>(attrs, k + "code_object"), Get<std::string_view>(attrs, k + "symbol"),
        Get<int32_t>(attrs, k + "num_warps"), Get<int32_t>(attrs, k + "warp_size"),
        Get<int32_t>(attrs, k + "shared"), Get<Span<const int64_t>>(attrs, k + "grid"),
        Get<Span<const int32_t>>(attrs, k + "scalars"),
        Get<int64_t>(attrs, k + "global_scratch_size"),
        Get<int64_t>(attrs, k + "global_scratch_align"),
        Get<int64_t>(attrs, k + "profile_scratch_size"),
        Get<int64_t>(attrs, k + "profile_scratch_align"));
    if (call.has_error()) return call.error();
    auto recipe = Get<Span<const int32_t>>(attrs, k + "recipe");
    auto offsets = Get<Span<const int64_t>>(attrs, k + "offsets");
    state->kernels.push_back(ChainKernel{std::move(*call),
                                         std::vector<int32_t>(recipe.begin(), recipe.end()),
                                         std::vector<int64_t>(offsets.begin(), offsets.end())});
  }
  return state;
} catch (const std::exception& e) {
  return Error::InvalidArgument(e.what());
}

XLA_FFI_DEFINE_HANDLER(GluonChainInstantiateHandler, GluonChainInstantiate,
                       Ffi::BindInstantiate().Attrs());

Error GluonChainImpl(hipStream_t stream, ScratchAllocator scratch, GluonChainState* state,
                     RemainingArgs args, RemainingRets rets, Dictionary /*attrs*/) try {
  int device = -1;
  Check(hipStreamGetDevice(stream, &device), "cannot get the stream's device");
  const CcoDevice handles = GetCcoDevice(device);
  std::vector<void*> buffers;
  buffers.reserve(args.size() + rets.size());
  for (size_t i = 0; i < args.size(); ++i) {
    auto arg = args.get<AnyBuffer>(i);
    if (arg.has_error()) return arg.error();
    buffers.push_back(arg->untyped_data());
  }
  for (size_t i = 0; i < rets.size(); ++i) {
    auto ret = rets.get<AnyBuffer>(i);
    if (ret.has_error()) return ret.error();
    buffers.push_back((*ret)->untyped_data());
  }
  ScopedDevice guard(device);
  for (const ChainKernel& k : state->kernels) {
    GluonCallState& call = *k.call;
    // Values first, then pointers to them: the vector must not move after.
    std::vector<uint64_t> values;
    values.reserve(k.recipe.size());
    size_t next_offset = 0;
    for (int32_t code : k.recipe) {
      if (code == -1) {
        // Scratch for this launch, its size the next offset. XLA's FFI
        // allocator takes alignments up to 16 and returns the memory when the
        // handler returns, before the kernel runs: its next user is ordered
        // after the kernel only through the stream, as XLA's own users are.
        if (next_offset >= k.offsets.size()) {
          return Error::InvalidArgument("mori_gluon_cco_chain: no scratch size");
        }
        values.push_back(reinterpret_cast<uint64_t>(
            AllocateScratch(scratch, 1, k.offsets[next_offset++], 16, "launch")));
      } else if (code == -2) {
        if (next_offset >= k.offsets.size()) {
          return Error::InvalidArgument("mori_gluon_cco_chain: no integer argument");
        }
        values.push_back(static_cast<uint64_t>(k.offsets[next_offset++]));
      } else if (code == 0) {
        values.push_back(handles.dev_comm);
      } else if (code == 1) {
        values.push_back(handles.window);
      } else if (code == 2) {
        if (next_offset >= k.offsets.size() || handles.base == 0) {
          return Error::InvalidArgument("mori_gluon_cco_chain: no window address");
        }
        values.push_back(handles.base + static_cast<uint64_t>(k.offsets[next_offset++]));
      } else {
        const size_t b = static_cast<size_t>(code - 3);
        if (b >= buffers.size()) {
          return Error::InvalidArgument("mori_gluon_cco_chain: no buffer " + std::to_string(b));
        }
        values.push_back(reinterpret_cast<uint64_t>(buffers[b]));
      }
    }
    std::vector<int32_t> ints = call.scalars;
    const auto& grid = call.grid;
    const int64_t blocks = int64_t{grid[0]} * grid[1] * grid[2];
    void* global = AllocateScratch(scratch, blocks, call.global_scratch_size,
                                   call.global_scratch_align, "global");
    void* profile = AllocateScratch(scratch, blocks, call.profile_scratch_size,
                                    call.profile_scratch_align, "profile");
    std::vector<void*> params;
    params.reserve(values.size() + ints.size() + 2);
    for (auto& v : values) params.push_back(&v);
    for (auto& v : ints) params.push_back(&v);
    params.push_back(&global);
    params.push_back(&profile);
    Check(hipModuleLaunchKernel(call.Function(device), grid[0], grid[1], grid[2], call.block, 1, 1,
                                call.shared, stream, params.data(), nullptr),
          "cannot launch " + call.symbol);
  }
  return Error::Success();
} catch (const std::exception& e) {
  return Error::Internal(e.what());
}

XLA_FFI_DEFINE_HANDLER(GluonChainHandler, GluonChainImpl,
                       Ffi::Bind()
                           .Ctx<PlatformStream<hipStream_t>>()
                           .Ctx<ScratchAllocator>()
                           .Ctx<State<GluonChainState>>()
                           .RemainingArgs()
                           .RemainingRets()
                           .Attrs());

// mori_fused_op: the chain's attributes come from a Python resolver (set by
// mori.jax) given the op's name and its integer parameters; the chain then
// runs as mori_gluon_cco_chain's. The instantiate stage runs on a thread that
// does not hold the GIL (XLA compiles with it released).
std::mutex resolver_mu;
py::object* fused_resolver = nullptr;  // never destroyed: outlives the interpreter's shutdown

template <typename T>
T PyGet(const py::dict& d, const std::string& name) {
  if (!d.contains(name.c_str()))
    throw std::runtime_error("mori_fused_op: resolver gave no " + name);
  return d[name.c_str()].cast<T>();
}

std::unique_ptr<GluonChainState> ChainFromPython(const py::dict& d) {
  auto state = std::make_unique<GluonChainState>();
  const int32_t n = PyGet<int32_t>(d, "kernels");
  for (int32_t i = 0; i < n; ++i) {
    const std::string k = "k" + std::to_string(i) + "_";
    auto grid = PyGet<std::vector<int64_t>>(d, k + "grid");
    auto scalars = PyGet<std::vector<int32_t>>(d, k + "scalars");
    auto call = GluonCallInstantiate(
        PyGet<std::string>(d, k + "code_object"), PyGet<std::string>(d, k + "symbol"),
        PyGet<int32_t>(d, k + "num_warps"), PyGet<int32_t>(d, k + "warp_size"),
        PyGet<int32_t>(d, k + "shared"), Span<const int64_t>(grid.data(), grid.size()),
        Span<const int32_t>(scalars.data(), scalars.size()),
        PyGet<int64_t>(d, k + "global_scratch_size"), PyGet<int64_t>(d, k + "global_scratch_align"),
        PyGet<int64_t>(d, k + "profile_scratch_size"),
        PyGet<int64_t>(d, k + "profile_scratch_align"));
    if (call.has_error()) throw std::runtime_error("mori_fused_op: a kernel's attributes are bad");
    state->kernels.push_back(ChainKernel{std::move(*call),
                                         PyGet<std::vector<int32_t>>(d, k + "recipe"),
                                         PyGet<std::vector<int64_t>>(d, k + "offsets")});
  }
  return state;
}

// The parameters an op may carry, all int64 attributes.
const char* const kFusedParams[] = {"m",           "n",         "k",           "world",  "slot",
                                    "data_offset", "workspace", "queue",       "chunks", "walk",
                                    "when",        "after",     "region_bytes"};

ErrorOr<std::unique_ptr<GluonChainState>> MoriFusedOpInstantiate(Dictionary attrs) try {
  auto op = attrs.get<std::string_view>("op");
  if (op.has_error()) return Error::InvalidArgument("mori_fused_op: no op attribute");
  std::lock_guard<std::mutex> lock(resolver_mu);
  if (fused_resolver == nullptr) {
    return Error::Internal("mori_fused_op: no resolver; import mori.jax first");
  }
  py::gil_scoped_acquire gil;
  py::dict params;
  for (const char* name : kFusedParams) {
    if (!attrs.contains(name)) continue;
    auto v = attrs.get<int64_t>(name);
    if (v.has_error())
      return Error::InvalidArgument(std::string("mori_fused_op: ") + name + " is not int64");
    params[name] = *v;
  }
  py::object chain = (*fused_resolver)(std::string(*op), params);
  return ChainFromPython(chain.cast<py::dict>());
} catch (const std::exception& e) {
  return Error::Internal(e.what());
}

XLA_FFI_DEFINE_HANDLER(MoriFusedOpInstantiateHandler, MoriFusedOpInstantiate,
                       Ffi::BindInstantiate().Attrs());

}  // namespace

namespace mori {

void RegisterXLAFFIGluon(py::module_& m) {
  m.def("mori_gluon_type_info", []() {
    static auto kStateTypeInfo =
#if XLA_FFI_API_MINOR >= 2
        MakeTypeInfo<GluonCallState>();
#else
        TypeInfo<GluonCallState>();
#endif
    py::dict d;
    d["type_id"] = py::capsule(reinterpret_cast<void*>(&GluonCallState::id));
    d["type_info"] = py::capsule(reinterpret_cast<void*>(&kStateTypeInfo));
    return d;
  });
  m.def("mori_gluon_handler", []() {
    py::dict d;
    d["instantiate"] = py::capsule(reinterpret_cast<void*>(GluonCallInstantiateHandler));
    d["execute"] = py::capsule(reinterpret_cast<void*>(GluonCallHandler));
    return d;
  });
  m.def("mori_gluon_chain_type_info", []() {
    static auto kStateTypeInfo =
#if XLA_FFI_API_MINOR >= 2
        MakeTypeInfo<GluonChainState>();
#else
        TypeInfo<GluonChainState>();
#endif
    py::dict d;
    d["type_id"] = py::capsule(reinterpret_cast<void*>(&GluonChainState::id));
    d["type_info"] = py::capsule(reinterpret_cast<void*>(&kStateTypeInfo));
    return d;
  });
  m.def("mori_gluon_chain_handler", []() {
    py::dict d;
    d["instantiate"] = py::capsule(reinterpret_cast<void*>(GluonChainInstantiateHandler));
    d["execute"] = py::capsule(reinterpret_cast<void*>(GluonChainHandler));
    return d;
  });
  m.def("mori_fused_op_handler", []() {
    py::dict d;
    d["instantiate"] = py::capsule(reinterpret_cast<void*>(MoriFusedOpInstantiateHandler));
    d["execute"] = py::capsule(reinterpret_cast<void*>(GluonChainHandler));
    return d;
  });
  m.def(
      "mori_fused_set_resolver",
      [](py::object resolver) {
        std::lock_guard<std::mutex> lock(resolver_mu);
        if (fused_resolver == nullptr) fused_resolver = new py::object();
        *fused_resolver = std::move(resolver);
      },
      py::arg("resolver"));
  m.def("mori_gluon_cco_handler", []() {
    py::dict d;
    d["instantiate"] = py::capsule(reinterpret_cast<void*>(GluonCallInstantiateHandler));
    d["execute"] = py::capsule(reinterpret_cast<void*>(GluonCcoCallHandler));
    return d;
  });
  m.def(
      "mori_gluon_set_cco_device",
      [](int device, uint64_t dev_comm, uint64_t window, uint64_t base) {
        std::lock_guard<std::mutex> lock(cco_mu);
        cco_devices[device] = CcoDevice{dev_comm, window, base};
      },
      py::arg("device"), py::arg("dev_comm"), py::arg("window"), py::arg("base") = 0);
  m.def(
      "mori_gluon_clear_cco_device",
      [](int device) {
        std::lock_guard<std::mutex> lock(cco_mu);
        cco_devices.erase(device);
      },
      py::arg("device"));
}

}  // namespace mori
