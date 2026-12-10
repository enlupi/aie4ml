#include "kernels.h"
#include "probe_kernel.h"

void big_sum(adf::input_buffer<int32>& trig, const int8 (&w)[BIG_BYTES], adf::output_buffer<int32>& out) {
  int32 sum = trig.data()[0];
  for (unsigned i = 0; i < BIG_BYTES; ++i)
    chess_prepare_for_pipelining
  {
    sum += w[i];
  }
  int32* o = out.data();
  o[0] = sum;
  o[1] = w[0];
  o[2] = w[16383];
  o[3] = w[16384];
  o[4] = w[BIG_BYTES - 1];
  for (int i = 5; i < 16; ++i) o[i] = 0;
  printf("PROBE big_sum w_addr=%p\n", (const void*)w);
}
