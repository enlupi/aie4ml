// P0-d graph: five independent single-tile kernels sharing one multicast input.
#include <adf.h>
#include "kernels.h"

using namespace adf;

#ifndef PROBE_COL
#define PROBE_COL 10
#endif
#ifndef PROBE_ITER
#define PROBE_ITER 4
#endif

class epilogue_graph : public graph {
public:
  input_plio pin;
  output_plio pout[5];
  kernel k[5];

  epilogue_graph() {
    const int COL = PROBE_COL;
    pin = input_plio::create("a", plio_32_bits, "data/in.txt");
    const char* names[5] = {"plain_m4", "plain_m8", "argmin_m4", "argmin_m8", "api_check"};
    k[0] = kernel::create(dense_plain_m4);
    k[1] = kernel::create(dense_plain_m8);
    k[2] = kernel::create(dense_argmin_m4);
    k[3] = kernel::create(dense_argmin_m8);
    k[4] = kernel::create(api_check);
    const unsigned out_elems[5] = {EP_B * EP_NS, EP_B * EP_NS, EP_B, EP_B, 96};
    for (int i = 0; i < 5; ++i) {
      source(k[i]) = "kernels.cpp";
      runtime<ratio>(k[i]) = 0.9;
      location<kernel>(k[i]) = tile(COL + i, 0);
      pout[i] = output_plio::create(names[i], plio_32_bits, std::string("data/out_") + names[i] + ".txt");
      connect<>(pin.out[0], k[i].in[0]);
      dimensions(k[i].in[0]) = {2 * EP_A_BYTES};
      connect<>(k[i].out[0], pout[i].in[0]);
      dimensions(k[i].out[0]) = {out_elems[i]};
    }
  }
};

epilogue_graph g;

#if defined(__AIESIM__) || defined(__X86SIM__)
int main() {
  g.init();
  g.run(PROBE_ITER);
  g.end();
  return 0;
}
#endif
