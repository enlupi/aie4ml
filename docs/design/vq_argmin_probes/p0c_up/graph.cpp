// P0-c negative control: a cascade from a tile to the tile above it (South to North). The hardware has no North
// output or South input (design doc section 2.2), so the compiler is expected to refuse this graph.
#include <adf.h>
#include "kernels.h"

using namespace adf;

#ifndef PROBE_COL
#define PROBE_COL 10
#endif

class up_graph : public graph {
public:
  input_plio pin;
  output_plio pout;
  kernel t[2];

  up_graph() {
    const int COL = PROBE_COL;
    pin = input_plio::create("in", plio_32_bits, "data/in.txt");
    pout = output_plio::create("out", plio_32_bits, "data/out.txt");
    t[0] = kernel::create(t_first);
    t[1] = kernel::create(t_last);
    for (int i = 0; i < 2; ++i) {
      source(t[i]) = "kernels.cpp";
      runtime<ratio>(t[i]) = 0.9;
    }
    location<kernel>(t[0]) = tile(COL, 0);
    location<kernel>(t[1]) = tile(COL, 1);
    connect<>(pin.out[0], t[0].in[0]);
    dimensions(t[0].in[0]) = {TURN_WORDS * 16};
    connect<cascade>(t[0].out[0], t[1].in[0]);
    connect<>(t[1].out[0], pout.in[0]);
    dimensions(t[1].out[0]) = {TURN_WORDS * 16};
  }
};

up_graph g;

#if defined(__AIESIM__) || defined(__X86SIM__)
int main() {
  g.init();
  g.run(2);
  g.end();
  return 0;
}
#endif
