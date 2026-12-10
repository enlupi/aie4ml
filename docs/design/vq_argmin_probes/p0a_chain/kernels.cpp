#include "kernels.h"
#include "probe_kernel.h"

static constexpr unsigned B = PROBE_B;
static constexpr unsigned WORDS = B / 16;

template<int C>
static inline void produce(input_buffer<int32>& in, output_buffer<int32>& part) {
  const int32* __restrict p = in.data() + C * B;
  int32* __restrict o = part.data();
  for (unsigned v = 0; v < WORDS; ++v)
    chess_prepare_for_pipelining chess_loop_range(1, )
  {
    aie::store_v(o, aie::load_v<16>(p));
    p += 16;
    o += 16;
  }
}

void producer0(input_buffer<int32>& in, output_buffer<int32>& part) { produce<0>(in, part); }
void producer1(input_buffer<int32>& in, output_buffer<int32>& part) { produce<1>(in, part); }
void producer2(input_buffer<int32>& in, output_buffer<int32>& part) { produce<2>(in, part); }

void reduce_top(input_buffer<int32>& part, output_cascade<int32>* south) {
  static int it = 0;
  const unsigned t0 = probe_cycles();
  PROBE_SEP();
  const int32* __restrict p = part.data();
  for (unsigned v = 0; v < WORDS; ++v)
    chess_prepare_for_pipelining chess_loop_range(1, )
  {
    writeincr(south, aie::load_v<16>(p));
    p += 16;
  }
  PROBE_SEP();
  const unsigned t1 = probe_cycles();
  printf("PROBE rr_top it=%d t0=%u t1=%u words=%u\n", it++, t0, t1, WORDS);
}

void reduce_mid(input_buffer<int32>& part, input_cascade<int32>* north, output_cascade<int32>* south) {
  static int it = 0;
  const unsigned t0 = probe_cycles();
  PROBE_SEP();
  const int32* __restrict p = part.data();
  for (unsigned v = 0; v < WORDS; ++v)
    chess_prepare_for_pipelining chess_loop_range(1, )
  {
    writeincr(south, aie::min(aie::load_v<16>(p), readincr_v<16>(north)));
    p += 16;
  }
  PROBE_SEP();
  const unsigned t1 = probe_cycles();
  printf("PROBE rr_mid it=%d t0=%u t1=%u words=%u\n", it++, t0, t1, WORDS);
}

void reduce_bottom(input_buffer<int32>& part, input_cascade<int32>* north, output_buffer<int32>& out) {
  static int it = 0;
  const unsigned t0 = probe_cycles();
  PROBE_SEP();
  const int32* __restrict p = part.data();
  int32* __restrict o = out.data();
  for (unsigned v = 0; v < WORDS; ++v)
    chess_prepare_for_pipelining chess_loop_range(1, )
  {
    aie::store_v(o, aie::min(aie::load_v<16>(p), readincr_v<16>(north)));
    p += 16;
    o += 16;
  }
  PROBE_SEP();
  const unsigned t1 = probe_cycles();
  printf("PROBE rr_bottom it=%d t0=%u t1=%u words=%u\n", it++, t0, t1, WORDS);
}

void fifo_src(input_buffer<int32>& trig, output_cascade<int32>* south) {
  static int it = 0;
  unsigned t[FIFO_WORDS + 1];
  aie::vector<int32, 16> x = aie::load_v<16>(trig.data());
  PROBE_SEP();
  t[0] = probe_cycles();
  for (unsigned w = 0; w < FIFO_WORDS; ++w) {
    PROBE_SEP();
    writeincr(south, aie::add(x, (int32)w));
    PROBE_SEP();
    t[w + 1] = probe_cycles();
  }
  printf("PROBE fifo_src it=%d t0=%u", it++, t[0]);
  for (unsigned w = 0; w < FIFO_WORDS; ++w) printf(" w%u=%u", w, t[w + 1]);
  printf("\n");
}

void fifo_dst(input_buffer<int32>& trig, input_cascade<int32>* north, output_buffer<int32>& out) {
  static int it = 0;
  const int32 seed = trig.data()[0];
  const unsigned t0 = probe_cycles();
#if !defined(__X86SIM__)  // x86simulator's cycle counter does not advance
  while (probe_cycles() - t0 < FIFO_DELAY) {
  }
#endif
  PROBE_SEP();
  const unsigned t1 = probe_cycles();
  int32* __restrict o = out.data();
  for (unsigned w = 0; w < FIFO_WORDS; ++w) {
    aie::store_v(o, aie::sub(readincr_v<16>(north), seed));
    o += 16;
  }
  PROBE_SEP();
  const unsigned t2 = probe_cycles();
  printf("PROBE fifo_dst it=%d t0=%u first_read_at=%u done=%u\n", it++, t0, t1, t2);
}
