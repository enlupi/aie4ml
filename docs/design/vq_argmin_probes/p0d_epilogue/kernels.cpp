#include "kernels.h"
#include "probe_kernel.h"
#include "probe_data.h"  // W_DATA (microtile-blocked -E_c^T), BIAS_DATA (||E_c||^2 + C_c); written by check.py gen

static constexpr int N = EP_N, K = EP_KM;
static constexpr int colA = EP_D_PAD, colB = EP_NS;

template<int M>
static inline aie::vector<int32, M * N> bias_block(const int32* p) {
  const aie::vector<int32, N> row = aie::load_v<N>(p);
  if constexpr (M == 4) return aie::concat(row, row, row, row);
  else return aie::concat(row, row, row, row, row, row, row, row);
}

// Lane l of an M x N result holds codeword column l mod N (design doc section 6).
alignas(64) static const int32 LANES4[32] = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7,
                                             0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};
alignas(64) static const int32 LANES8[64] = {0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5,
                                             6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3,
                                             4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};

// Two row bands by two column tiles a step, as dense_tile in aie4ml's dense_bias_relu.cpp. EPI selects the store.
template<int M, bool ARGMIN, typename OutT>
static inline void tile_loop(const int8* pA, OutT* pOut) {
  using MMUL = aie::mmul<M, K, N, int8, int8, acc32>;
  const int8 __aie_dm_resource_a* pB = (const int8 __aie_dm_resource_a*)W_DATA;
  const int32* lanes = (M == 4) ? LANES4 : LANES8;

  for (unsigned z = 0; z < EP_B / M; z += 2) {
    OutT* __restrict pC1 = pOut + (z * (colB / N)) * MMUL::size_C;
    OutT* __restrict pC2 = pOut + ((z + 1) * (colB / N)) * MMUL::size_C;
    aie::vector<int32, M * N> run0 = aie::broadcast<int32, M * N>(0x7fffffff);
    aie::vector<int32, M * N> run1 = aie::broadcast<int32, M * N>(0x7fffffff);
    aie::vector<int32, M * N> g_idx = aie::load_v<M * N>(lanes);

    for (unsigned j = 0; j < colB / N; j += 2)
      chess_prepare_for_pipelining chess_loop_range(2, )
    {
      const int8* __restrict pA1 = pA + (z * (colA / K)) * MMUL::size_A;
      const int8* __restrict pA2 = pA + ((z + 1) * (colA / K)) * MMUL::size_A;
      const int8 __aie_dm_resource_a* __restrict pB1 = pB + j * MMUL::size_B;
      const int8 __aie_dm_resource_a* __restrict pB2 = pB + (j + 1) * MMUL::size_B;

      aie::vector<int8, MMUL::size_A> A0 = aie::load_v<MMUL::size_A>(pA1);
      aie::vector<int8, MMUL::size_A> A1 = aie::load_v<MMUL::size_A>(pA2);
      aie::vector<int8, MMUL::size_B> B0 = aie::load_v<MMUL::size_B>(pB1);
      aie::vector<int8, MMUL::size_B> B1 = aie::load_v<MMUL::size_B>(pB2);
      const auto b0 = bias_block<M>(BIAS_DATA + j * N);
      const auto b1 = bias_block<M>(BIAS_DATA + (j + 1) * N);
      MMUL C00(b0), C01(b1), C10(b0), C11(b1);
      C00.mac(A0, B0);
      C01.mac(A0, B1);
      C10.mac(A1, B0);
      C11.mac(A1, B1);

      // Second (last) K step: D_pad = 16 is two microtiles deep.
      A0 = aie::load_v<MMUL::size_A>(pA1 + MMUL::size_A);
      A1 = aie::load_v<MMUL::size_A>(pA2 + MMUL::size_A);
      B0 = aie::load_v<MMUL::size_B>(pB1 + MMUL::size_B * (colB / N));
      B1 = aie::load_v<MMUL::size_B>(pB2 + MMUL::size_B * (colB / N));
      C00.mac(A0, B0);
      C01.mac(A0, B1);
      C10.mac(A1, B0);
      C11.mac(A1, B1);

      if constexpr (ARGMIN) {
        const aie::vector<int32, M * N> g1 = aie::add(g_idx, (int32)N);
        const auto k00 = aie::add(aie::upshift(C00.template to_vector<int32>(), EP_L), g_idx);
        const auto k01 = aie::add(aie::upshift(C01.template to_vector<int32>(), EP_L), g1);
        const auto k10 = aie::add(aie::upshift(C10.template to_vector<int32>(), EP_L), g_idx);
        const auto k11 = aie::add(aie::upshift(C11.template to_vector<int32>(), EP_L), g1);
        run0 = aie::min(run0, aie::min(k00, k01));
        run1 = aie::min(run1, aie::min(k10, k11));
        g_idx = aie::add(g_idx, (int32)(2 * N));
      } else {
        aie::store_v(pC1, C00.template to_vector<int8>(EP_SHIFT)); pC1 += MMUL::size_C;
        aie::store_v(pC1, C01.template to_vector<int8>(EP_SHIFT)); pC1 += MMUL::size_C;
        aie::store_v(pC2, C10.template to_vector<int8>(EP_SHIFT)); pC2 += MMUL::size_C;
        aie::store_v(pC2, C11.template to_vector<int8>(EP_SHIFT)); pC2 += MMUL::size_C;
      }
    }
    if constexpr (ARGMIN) {
      for (int m = 0; m < M; ++m) {
        pOut[z * M + m] = aie::reduce_min(run0.template extract<N>(m));
        pOut[(z + 1) * M + m] = aie::reduce_min(run1.template extract<N>(m));
      }
    }
  }
}

template<int M, bool ARGMIN, typename OutT>
static inline void timed(const char* name, const int8* a, OutT* out, int& it) {
  aie::set_rounding(aie::rounding_mode::conv_even);
  aie::set_saturation(aie::saturation_mode::saturate);
  PROBE_SEP();
  const unsigned t0 = probe_cycles();
  PROBE_SEP();
  tile_loop<M, ARGMIN, OutT>(a + (M == 4 ? 0 : EP_A_BYTES), out);
  PROBE_SEP();
  const unsigned t1 = probe_cycles();
  printf("PROBE %s it=%d cycles=%u\n", name, it++, t1 - t0);
}

void dense_plain_m4(input_buffer<int8>& a, output_buffer<int8>& out) {
  static int it = 0;
  timed<4, false>("plain_m4", a.data(), out.data(), it);
}
void dense_plain_m8(input_buffer<int8>& a, output_buffer<int8>& out) {
  static int it = 0;
  timed<8, false>("plain_m8", a.data(), out.data(), it);
}
void dense_argmin_m4(input_buffer<int8>& a, output_buffer<int32>& out) {
  static int it = 0;
  timed<4, true>("argmin_m4", a.data(), out.data(), it);
}
void dense_argmin_m8(input_buffer<int8>& a, output_buffer<int32>& out) {
  static int it = 0;
  timed<8, true>("argmin_m8", a.data(), out.data(), it);
}

// Semantics on the hardware model, one row of 16 int32 results each:
//  0: accum<acc32>.to_vector<int32>(4)     1: accum<acc32>.to_vector<int16>(4), widened
//  2: upshift(y, 2), saturate mode          3: upshift(y, 2), saturation off
//  4: aie::min on uint32                    5: mmul<4,8,8,int8,int8,acc32>.to_vector<int32>(4), first 16 lanes
alignas(64) static const int32 X_VALS[16] = {0x12345, -0x12345, 100, -100, 24, -24, 8, -8,
                                             40, -40, 0x7ffffff0, -0x7ffffff0, 1, -1, 0, 31};
alignas(64) static const int32 Y_VALS[16] = {0x1fffffff, 0x20000000, 0x40000000, -0x20000000, -0x20000001, 1, -1, 0,
                                             0x0fffffff, 0x10000000, 7, -7, 0x7fffffff, (int32)0x80000000, 3, -3};
alignas(64) static const uint32 U_VALS[16] = {0x80000000u, 1u, 0xffffffffu, 5u, 0u, 0x7fffffffu, 6u, 0x80000001u,
                                              9u, 9u, 0xfffffff0u, 0x10u, 2u, 3u, 0x90000000u, 0x8fffffffu};
alignas(64) static const uint32 V_VALS[16] = {1u, 0x80000000u, 0u, 6u, 0xffffffffu, 0x80000000u, 5u, 0x80000000u,
                                              9u, 8u, 0x10u, 0xfffffff0u, 3u, 2u, 0x8fffffffu, 0x90000000u};

void api_check(input_buffer<int8>& a, output_buffer<int32>& out) {
  int32* o = out.data();
  aie::set_rounding(aie::rounding_mode::conv_even);

  aie::accum<acc32, 16> acc;
  acc.from_vector(aie::load_v<16>(X_VALS), 0);
  aie::store_v(o, acc.to_vector<int32>(4));
  const aie::vector<int16, 16> h = acc.to_vector<int16>(4);
  for (int i = 0; i < 16; ++i) o[16 + i] = h[i];

  const aie::vector<int32, 16> y = aie::load_v<16>(Y_VALS);
  aie::set_saturation(aie::saturation_mode::saturate);
  aie::store_v(o + 32, aie::upshift(y, 2));
  aie::set_saturation(aie::saturation_mode::none);
  aie::store_v(o + 48, aie::upshift(y, 2));
  aie::set_saturation(aie::saturation_mode::saturate);

  const aie::vector<uint32, 16> mn = aie::min(aie::load_v<16>(U_VALS), aie::load_v<16>(V_VALS));
  aie::store_v(o + 64, mn.cast_to<int32>());

  // A = the first 32 bytes of the input buffer as a 4 x 8 tile, B = all 100: each result is 100 * (row sum of A).
  using MMUL = aie::mmul<4, 8, 8, int8, int8, acc32>;
  MMUL mm;
  mm.mul(aie::load_v<MMUL::size_A>(a.data()), aie::broadcast<int8, MMUL::size_B>((int8)100));
  const aie::vector<int32, 32> mv = mm.template to_vector<int32>(4);
  aie::store_v(o + 80, mv.template extract<16>(0));
}
