// P0-c: t0 -> t1 (West to East), t1 -> t2 (North to South), t2 -> t3 (West to East).
// t1 takes its cascade from the West and sends it South; t2 takes it from the North and sends it East.
#include <adf.h>
#include "kernels.h"

using namespace adf;

#ifndef PROBE_COL
#define PROBE_COL 10
#endif

class turn_graph : public graph {
public:
  input_plio pin;
  output_plio pout;
  kernel t[4];

  turn_graph() {
    const int COL = PROBE_COL, ROW = 0;
    pin = input_plio::create("in", plio_32_bits, "data/in.txt");
    pout = output_plio::create("out", plio_32_bits, "data/out.txt");
    t[0] = kernel::create(t_first);
    t[1] = kernel::create(t_mid);
    t[2] = kernel::create(t_mid);
    t[3] = kernel::create(t_last);
    for (int i = 0; i < 4; ++i) {
      source(t[i]) = "kernels.cpp";
      runtime<ratio>(t[i]) = 0.9;
    }
    location<kernel>(t[0]) = tile(COL, ROW + 1);
    location<kernel>(t[1]) = tile(COL + 1, ROW + 1);
    location<kernel>(t[2]) = tile(COL + 1, ROW);
    location<kernel>(t[3]) = tile(COL + 2, ROW);

    connect<>(pin.out[0], t[0].in[0]);
    dimensions(t[0].in[0]) = {TURN_WORDS * 16};
    connect<cascade>(t[0].out[0], t[1].in[0]);
    connect<cascade>(t[1].out[0], t[2].in[0]);
    connect<cascade>(t[2].out[0], t[3].in[0]);
    connect<>(t[3].out[0], pout.in[0]);
    dimensions(t[3].out[0]) = {TURN_WORDS * 16};
  }
};

turn_graph g;

#if defined(__AIESIM__) || defined(__X86SIM__)
int main() {
  g.init();
  g.run(2);
  g.end();
  return 0;
}
#endif
