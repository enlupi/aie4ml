#include "kernels.h"
#include "probe_kernel.h"

void t_first(input_buffer<int32>& in, output_cascade<int32>* out) {
  const int32* p = in.data();
  for (unsigned w = 0; w < TURN_WORDS; ++w) {
    writeincr(out, aie::load_v<16>(p));
    p += 16;
  }
}

void t_mid(input_cascade<int32>* in, output_cascade<int32>* out) {
  for (unsigned w = 0; w < TURN_WORDS; ++w) writeincr(out, aie::add(readincr_v<16>(in), (int32)1));
}

void t_last(input_cascade<int32>* in, output_buffer<int32>& out) {
  int32* o = out.data();
  for (unsigned w = 0; w < TURN_WORDS; ++w) {
    aie::store_v(o, aie::add(readincr_v<16>(in), (int32)1));
    o += 16;
  }
}
