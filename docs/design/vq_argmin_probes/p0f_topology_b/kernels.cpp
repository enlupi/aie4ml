#include "kernels.h"
#include "probe_kernel.h"
#include "probe_data.h"  // W_DATA_c, BIAS_c, LANES_c per chain; written by check.py gen

static constexpr int M = TB_M, K = 8, N = 8;
static constexpr int colA = TB_D_PAD, colB = TB_NS;

static inline aie::vector<int32, M * N> bias_block(const int32* p) {
  const aie::vector<int32, N> row = aie::load_v<N>(p);
  return aie::concat(row, row, row, row);
}

// The design doc's section 7.2 epilogue inside the two-band, two-column-tile Dense loop.
static inline void dist_tile(const int8* pA, int32* partial, const int8* W, const int32* BIAS, const int32* LANES) {
  using MMUL = aie::mmul<M, K, N, int8, int8, acc32>;
  const int8 __aie_dm_resource_a* pB = (const int8 __aie_dm_resource_a*)W;
  for (unsigned z = 0; z < TB_B / M; z += 2) {
    aie::vector<int32, M * N> run0 = aie::broadcast<int32, M * N>(0x7fffffff);
    aie::vector<int32, M * N> run1 = aie::broadcast<int32, M * N>(0x7fffffff);
    aie::vector<int32, M * N> g_idx = aie::load_v<M * N>(LANES);  // c * N_slice + (l mod N)
    for (unsigned u = 0; u < colB / N; u += 2)
      chess_prepare_for_pipelining chess_loop_range(2, )
    {
      const int8* __restrict pA1 = pA + (z * (colA / K)) * MMUL::size_A;
      const int8* __restrict pA2 = pA + ((z + 1) * (colA / K)) * MMUL::size_A;
      const int8 __aie_dm_resource_a* __restrict pB1 = pB + u * MMUL::size_B;
      const int8 __aie_dm_resource_a* __restrict pB2 = pB + (u + 1) * MMUL::size_B;
      auto A0 = aie::load_v<MMUL::size_A>(pA1);
      auto A1 = aie::load_v<MMUL::size_A>(pA2);
      auto B0 = aie::load_v<MMUL::size_B>(pB1);
      auto B1 = aie::load_v<MMUL::size_B>(pB2);
      const auto b0 = bias_block(BIAS + u * N);
      const auto b1 = bias_block(BIAS + (u + 1) * N);
      MMUL C00(b0), C01(b1), C10(b0), C11(b1);
      C00.mac(A0, B0); C01.mac(A0, B1); C10.mac(A1, B0); C11.mac(A1, B1);
      A0 = aie::load_v<MMUL::size_A>(pA1 + MMUL::size_A);
      A1 = aie::load_v<MMUL::size_A>(pA2 + MMUL::size_A);
      B0 = aie::load_v<MMUL::size_B>(pB1 + MMUL::size_B * (colB / N));
      B1 = aie::load_v<MMUL::size_B>(pB2 + MMUL::size_B * (colB / N));
      C00.mac(A0, B0); C01.mac(A0, B1); C10.mac(A1, B0); C11.mac(A1, B1);

      const aie::vector<int32, M * N> g1 = aie::add(g_idx, (int32)N);
      const auto k00 = aie::add(aie::upshift(C00.template to_vector<int32>(), TB_L), g_idx);
      const auto k01 = aie::add(aie::upshift(C01.template to_vector<int32>(), TB_L), g1);
      const auto k10 = aie::add(aie::upshift(C10.template to_vector<int32>(), TB_L), g_idx);
      const auto k11 = aie::add(aie::upshift(C11.template to_vector<int32>(), TB_L), g1);
      run0 = aie::min(run0, aie::min(k00, k01));
      run1 = aie::min(run1, aie::min(k10, k11));
      g_idx = aie::add(g_idx, (int32)(2 * N));
    }
    for (int m = 0; m < M; ++m) {
      partial[z * M + m] = aie::reduce_min(run0.template extract<N>(m));
      partial[(z + 1) * M + m] = aie::reduce_min(run1.template extract<N>(m));
    }
  }
}

void dist0(input_buffer<int8>& a, output_buffer<int32>& part) {
  aie::set_saturation(aie::saturation_mode::saturate);
  dist_tile(a.data(), part.data(), W_DATA_0, BIAS_0, LANES_0);
}
void dist1(input_buffer<int8>& a, output_buffer<int32>& part) {
  aie::set_saturation(aie::saturation_mode::saturate);
  dist_tile(a.data(), part.data(), W_DATA_1, BIAS_1, LANES_1);
}

void reduce_top(input_buffer<int32>& part, output_cascade<int32>* south) {
  const int32* __restrict p = part.data();
  for (unsigned v = 0; v < TB_B / 16; ++v) {
    writeincr(south, aie::load_v<16>(p));
    p += 16;
  }
}

void reduce_bottom(input_buffer<int32>& part, input_cascade<int32>* north, output_buffer<int32>& idx) {
  const int32* __restrict p = part.data();
  int32* __restrict o = idx.data();
  for (unsigned v = 0; v < TB_B / 16; ++v) {
    aie::store_v(o, aie::bit_and((int32)((1 << TB_L) - 1), aie::min(aie::load_v<16>(p), readincr_v<16>(north))));
    p += 16;
    o += 16;
  }
}
