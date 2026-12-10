// P0-e graph: one kernel, a 32 KB weight RTP (connected as aie4ml connects Dense weights), unconstrained placement.
#include <adf.h>
#include "kernels.h"

using namespace adf;

class big_graph : public graph {
public:
  input_plio pin;
  output_plio pout;
  input_port wts;
  kernel k;

  big_graph() {
    pin = input_plio::create("in", plio_32_bits, "data/in.txt");
    pout = output_plio::create("out", plio_32_bits, "data/out.txt");
    k = kernel::create(big_sum);
    source(k) = "kernels.cpp";
    runtime<ratio>(k) = 0.9;
    location<kernel>(k) = tile(10, 0);
    single_buffer(k.in[1]);
    connect<parameter>(wts, async(k.in[1]));
    connect<>(pin.out[0], k.in[0]);
    dimensions(k.in[0]) = {16};
    connect<>(k.out[0], pout.in[0]);
    dimensions(k.out[0]) = {16};
  }
};

big_graph g;

#if defined(__AIESIM__) || defined(__X86SIM__)
static int8 W[BIG_BYTES];
int main() {
  for (int i = 0; i < BIG_BYTES; ++i) W[i] = (int8)((i * 7 + 3) % 251 - 125);
  g.init();
  g.update(g.wts, W, BIG_BYTES);
  g.run(2);
  g.end();
  return 0;
}
#endif
