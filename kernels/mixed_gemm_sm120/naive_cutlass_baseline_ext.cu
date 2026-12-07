// naive_cutlass_baseline_ext.cu — ATC27 Exp7 Part B "naive two-launch" baseline.
//
// 100% STOCK CUTLASS 4.x. This file contains NO forked collective, NO forked
// glue, NO hand-tuned config. It instantiates the official SM120 (Blackwell
// GeForce / RTX Pro 6000) block-scaled narrow-precision GEMMs straight from the
// CUTLASS CollectiveBuilder with Auto schedules + the examples' default optimal
// tile (128x128x128, cluster 1x1x1, auto stages), exactly as shipped in:
//
//   examples/79_blackwell_geforce_gemm/79a_blackwell_geforce_nvfp4_bf16_gemm.cu
//       -> NVFP4 (A,B = nv_float4_t<e2m1>, block-16 ue4m3 SF) -> bf16
//   examples/79_blackwell_geforce_gemm/79c_blackwell_geforce_mixed_mxfp8_mxfp6_bf16_gemm.cu
//       -> MXFP8 config; here ElementB is switched from mx_float6_t to
//          mx_float8_t<e4m3> (official builder, official type) so BOTH operands
//          are MXFP8 (block-32 ue8m0 SF) -> bf16. One operand-type swap of the
//          example's config; CUTLASS source is unchanged.
//
// The Table-5 Row-1 measured naive two-launch baseline is therefore:
//   Launch 1: CUTLASS 79a NVFP4 GEMM over K_low          -> Y_low  [M,N] bf16
//   Launch 2: CUTLASS builder MXFP8 GEMM over K_high WITH the official
//             LinearCombination epilogue residual-add (beta=1.0, source=Y_low):
//                 D = alpha*acc_mx + 1.0*Y_low
//             i.e. the "+ reduction" of the two-GEMM baseline is done by
//             CUTLASS's own epilogue (CUTLASS ships no standalone 2-tensor
//             elementwise-add device kernel; the epilogue residual-add is the
//             sanctioned, strongest, 100%-official form).
//
// Both GEMMs consume the SAME prepacked operands + interleaved scale factors
// the fused kernel uses: the activation/weight SF are laid out by the SAME
// Sm1xxBlkScaledConfig::tile_atom_to_shape_SF* atom (identical builder params),
// so the quantized VALUES fed here are bit-identical to the fused path's.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

using namespace cute;

static inline void nb_check_cuda(cudaError_t e, const char* what) {
  TORCH_CHECK(e == cudaSuccess, what, ": ", cudaGetErrorString(e));
}

// ===================================================================================
// Stock config #1 — NVFP4 GEMM, verbatim from example 79a.
// ===================================================================================
namespace nv_cfg {
using ElementA    = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using LayoutATag  = cutlass::layout::RowMajor;
constexpr int AlignmentA = 32;
using ElementB    = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using LayoutBTag  = cutlass::layout::ColumnMajor;
constexpr int AlignmentB = 32;
using ElementD    = cutlass::bfloat16_t;
using ElementC    = cutlass::bfloat16_t;
using LayoutCTag  = cutlass::layout::RowMajor;
using LayoutDTag  = cutlass::layout::RowMajor;
constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;
constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementC>::value;
using ElementAccumulator = float;
using ArchTag         = cutlass::arch::Sm120;
using OperatorClass   = cutlass::arch::OpClassBlockScaledTensorOp;
using ThreadBlockShape = Shape<_128,_128,_128>;
using ClusterShape     = Shape<_1,_1,_1>;

using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    ArchTag, OperatorClass, ThreadBlockShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAccumulator, ElementAccumulator,
    ElementC, LayoutCTag, AlignmentC,
    ElementD, LayoutDTag, AlignmentD,
    cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;

using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag, OperatorClass,
    ElementA, LayoutATag, AlignmentA,
    ElementB, LayoutBTag, AlignmentB,
    ElementAccumulator, ThreadBlockShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
    cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;

using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    Shape<int,int,int,int>, CollectiveMainloop, CollectiveEpilogue, void>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

using StrideA = typename Gemm::GemmKernel::StrideA;
using StrideB = typename Gemm::GemmKernel::StrideB;
using StrideC = typename Gemm::GemmKernel::StrideC;
using StrideD = typename Gemm::GemmKernel::StrideD;
using Sm1xxBlkScaledConfig = typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
}  // namespace nv_cfg

// ===================================================================================
// Stock config #2 — MXFP8 GEMM, example 79c config with ElementB swapped to
// mx_float8_t<e4m3> (both operands MXFP8). Official builder, official type.
// ===================================================================================
namespace mx_cfg {
using ElementA    = cutlass::mx_float8_t<cutlass::float_e4m3_t>;
using LayoutATag  = cutlass::layout::RowMajor;
constexpr int AlignmentA = 16;
using ElementB    = cutlass::mx_float8_t<cutlass::float_e4m3_t>;
using LayoutBTag  = cutlass::layout::ColumnMajor;
constexpr int AlignmentB = 16;
using ElementD    = cutlass::bfloat16_t;
using ElementC    = cutlass::bfloat16_t;
using LayoutCTag  = cutlass::layout::RowMajor;
using LayoutDTag  = cutlass::layout::RowMajor;
constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;
constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementC>::value;
using ElementAccumulator = float;
using ArchTag         = cutlass::arch::Sm120;
using OperatorClass   = cutlass::arch::OpClassBlockScaledTensorOp;
using ThreadBlockShape = Shape<_128,_128,_128>;
using ClusterShape     = Shape<_1,_1,_1>;

using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    ArchTag, OperatorClass, ThreadBlockShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto,
    ElementAccumulator, ElementAccumulator,
    ElementC, LayoutCTag, AlignmentC,
    ElementD, LayoutDTag, AlignmentD,
    cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;

using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag, OperatorClass,
    ElementA, LayoutATag, AlignmentA,
    ElementB, LayoutBTag, AlignmentB,
    ElementAccumulator, ThreadBlockShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<
        static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
    cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;

using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    Shape<int,int,int,int>, CollectiveMainloop, CollectiveEpilogue, void>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

using StrideA = typename Gemm::GemmKernel::StrideA;
using StrideB = typename Gemm::GemmKernel::StrideB;
using StrideC = typename Gemm::GemmKernel::StrideC;
using StrideD = typename Gemm::GemmKernel::StrideD;
using Sm1xxBlkScaledConfig = typename Gemm::GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;
}  // namespace mx_cfg

// Capture-safe run with a persistent (grows-only) workspace; can_implement once.
template <class Gemm>
static void nb_run(Gemm& gemm, typename Gemm::Arguments& args, torch::Device dev,
                   cudaStream_t stream, torch::Tensor& ws, bool& checked, const char* tag) {
  size_t wsz = Gemm::get_workspace_size(args);
  if (!ws.defined() || (size_t)ws.numel() < std::max<size_t>(wsz, 1)) {
    ws = torch::empty({(int64_t)std::max<size_t>(wsz, 1)},
                      torch::TensorOptions().dtype(torch::kUInt8).device(dev));
  }
  if (!checked) {
    auto st = gemm.can_implement(args);
    TORCH_CHECK(st == cutlass::Status::kSuccess, tag, " can_implement: ", cutlassGetStatusString(st));
    checked = true;
  }
  auto st = gemm.initialize(args, ws.data_ptr(), stream);
  TORCH_CHECK(st == cutlass::Status::kSuccess, tag, " initialize: ", cutlassGetStatusString(st));
  st = gemm.run(stream);
  TORCH_CHECK(st == cutlass::Status::kSuccess, tag, " run: ", cutlassGetStatusString(st));
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap == cudaStreamCaptureStatusNone)
    nb_check_cuda(cudaStreamSynchronize(stream), "nb run sync");
}

// Launch 1: stock NVFP4 GEMM (example 79a). beta=0 (no source). Returns bf16 [M,N].
torch::Tensor baseline_nvfp4_gemm(torch::Tensor A, torch::Tensor physSFA,
                                  torch::Tensor B, torch::Tensor physSFB,
                                  int64_t M, int64_t N, int64_t K, double alpha) {
  using namespace nv_cfg;
  TORCH_CHECK(K % 16 == 0, "NVFP4 K%16");
  A = A.contiguous(); B = B.contiguous();
  physSFA = physSFA.contiguous(); physSFB = physSFB.contiguous();
  auto dev = A.device();
  auto stream = at::cuda::getCurrentCUDAStream(dev.index());
  int Mi=(int)M, Ni=(int)N, Ki=(int)K;
  auto D = torch::empty({M, N}, torch::TensorOptions().dtype(torch::kBFloat16).device(dev));

  StrideA sA = cutlass::make_cute_packed_stride(StrideA{}, {Mi, Ki, 1});
  StrideB sB = cutlass::make_cute_packed_stride(StrideB{}, {Ni, Ki, 1});
  StrideC sC = cutlass::make_cute_packed_stride(StrideC{}, {Mi, Ni, 1});
  StrideD sD = cutlass::make_cute_packed_stride(StrideD{}, {Mi, Ni, 1});
  auto lSFA = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(make_shape(Mi, Ni, Ki, 1));
  auto lSFB = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(make_shape(Mi, Ni, Ki, 1));
  using ElemData = typename ElementA::DataType;
  using ElemSF   = typename ElementA::ScaleFactorType;

  typename Gemm::Arguments arguments{
    cutlass::gemm::GemmUniversalMode::kGemm,
    {Mi, Ni, Ki, 1},
    { reinterpret_cast<ElemData const*>(A.data_ptr<uint8_t>()), sA,
      reinterpret_cast<ElemData const*>(B.data_ptr<uint8_t>()), sB,
      reinterpret_cast<ElemSF const*>(physSFA.data_ptr<uint8_t>()), lSFA,
      reinterpret_cast<ElemSF const*>(physSFB.data_ptr<uint8_t>()), lSFB },
    { {(float)alpha, 0.0f},
      reinterpret_cast<ElementC const*>(D.data_ptr()), sC,
      reinterpret_cast<ElementD*>(D.data_ptr()), sD }
  };

  static Gemm gemm;
  static torch::Tensor ws;
  static bool checked = false;
  nb_run(gemm, arguments, dev, stream, ws, checked, "baseline_nvfp4");
  return D;
}

// Launch 2: stock MXFP8 GEMM (example 79c config, both operands mxfp8) WITH the
// official LinearCombination epilogue residual-add: D = alpha*acc + 1.0*C_ylow.
torch::Tensor baseline_mxfp8_gemm_residual(torch::Tensor A, torch::Tensor physSFA,
                                           torch::Tensor B, torch::Tensor physSFB,
                                           torch::Tensor C_ylow,
                                           int64_t M, int64_t N, int64_t K, double alpha) {
  using namespace mx_cfg;
  TORCH_CHECK(K % 32 == 0, "MXFP8 K%32");
  A = A.contiguous(); B = B.contiguous();
  physSFA = physSFA.contiguous(); physSFB = physSFB.contiguous();
  C_ylow = C_ylow.contiguous();
  TORCH_CHECK(C_ylow.scalar_type() == torch::kBFloat16, "residual source must be bf16");
  auto dev = A.device();
  auto stream = at::cuda::getCurrentCUDAStream(dev.index());
  int Mi=(int)M, Ni=(int)N, Ki=(int)K;
  auto D = torch::empty({M, N}, torch::TensorOptions().dtype(torch::kBFloat16).device(dev));

  StrideA sA = cutlass::make_cute_packed_stride(StrideA{}, {Mi, Ki, 1});
  StrideB sB = cutlass::make_cute_packed_stride(StrideB{}, {Ni, Ki, 1});
  StrideC sC = cutlass::make_cute_packed_stride(StrideC{}, {Mi, Ni, 1});
  StrideD sD = cutlass::make_cute_packed_stride(StrideD{}, {Mi, Ni, 1});
  auto lSFA = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(make_shape(Mi, Ni, Ki, 1));
  auto lSFB = Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(make_shape(Mi, Ni, Ki, 1));
  using ElemData = typename ElementA::DataType;
  using ElemSF   = typename ElementA::ScaleFactorType;

  typename Gemm::Arguments arguments{
    cutlass::gemm::GemmUniversalMode::kGemm,
    {Mi, Ni, Ki, 1},
    { reinterpret_cast<ElemData const*>(A.data_ptr<uint8_t>()), sA,
      reinterpret_cast<ElemData const*>(B.data_ptr<uint8_t>()), sB,
      reinterpret_cast<ElemSF const*>(physSFA.data_ptr<uint8_t>()), lSFA,
      reinterpret_cast<ElemSF const*>(physSFB.data_ptr<uint8_t>()), lSFB },
    { {(float)alpha, 1.0f},                                   // beta = 1.0: residual add
      reinterpret_cast<ElementC const*>(C_ylow.data_ptr()), sC,  // source = Y_low
      reinterpret_cast<ElementD*>(D.data_ptr()), sD }
  };

  static Gemm gemm;
  static torch::Tensor ws;
  static bool checked = false;
  nb_run(gemm, arguments, dev, stream, ws, checked, "baseline_mxfp8_residual");
  return D;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("baseline_nvfp4_gemm", &baseline_nvfp4_gemm,
        "stock CUTLASS 79a NVFP4 block-scaled GEMM -> bf16 (naive two-launch low slice)",
        pybind11::arg("A"), pybind11::arg("physSFA"), pybind11::arg("B"), pybind11::arg("physSFB"),
        pybind11::arg("M"), pybind11::arg("N"), pybind11::arg("K"), pybind11::arg("alpha") = 1.0);
  m.def("baseline_mxfp8_gemm_residual", &baseline_mxfp8_gemm_residual,
        "stock CUTLASS builder MXFP8xMXFP8 block-scaled GEMM with epilogue residual-add "
        "(beta=1, source=Y_low) -> bf16 (naive two-launch high slice + official reduction)",
        pybind11::arg("A"), pybind11::arg("physSFA"), pybind11::arg("B"), pybind11::arg("physSFB"),
        pybind11::arg("C_ylow"),
        pybind11::arg("M"), pybind11::arg("N"), pybind11::arg("K"), pybind11::arg("alpha") = 1.0);
}
