// P0-f graph: distance tiles kk[c] at (COL, ROW + c), reducers rr[c] at (COL + 1, ROW + c), cascade rr[1] -> rr[0].
#include <adf.h>
#include "kernels.h"

using namespace adf;

#ifndef PROBE_ITER
#define PROBE_ITER 8
#endif

class topo_b_graph : public graph {
public:
  input_plio pin;
  output_plio pout;
  kernel kk[TB_R], rr[TB_R];

  topo_b_graph() {
    const int COL = 10, ROW = 0;
    pin = input_plio::create("a", plio_32_bits, "data/in.txt");
    pout = output_plio::create("idx", plio_32_bits, "data/out_idx.txt");
    kk[0] = kernel::create(dist0);
    kk[1] = kernel::create(dist1);
    rr[0] = kernel::create(reduce_bottom);
    rr[1] = kernel::create(reduce_top);
    for (int c = 0; c < TB_R; ++c) {
      source(kk[c]) = "kernels.cpp";
      source(rr[c]) = "kernels.cpp";
      runtime<ratio>(kk[c]) = 0.9;
      runtime<ratio>(rr[c]) = 0.9;
      location<kernel>(kk[c]) = tile(COL, ROW + c);
      location<kernel>(rr[c]) = tile(COL + 1, ROW + c);
      connect<>(pin.out[0], kk[c].in[0]);
      dimensions(kk[c].in[0]) = {TB_B * TB_D_PAD};
      connect<>(kk[c].out[0], rr[c].in[0]);
      dimensions(kk[c].out[0]) = {TB_B};
      dimensions(rr[c].in[0]) = {TB_B};
      location<buffer>(kk[c].out[0]) = {bank(COL, ROW + c, 0), bank(COL, ROW + c, 3)};
    }
    connect<cascade>(rr[1].out[0], rr[0].in[1]);
    connect<>(rr[0].out[0], pout.in[0]);
    dimensions(rr[0].out[0]) = {TB_B};
  }
};

topo_b_graph g;

#if defined(__AIESIM__) || defined(__X86SIM__)
int main() {
  g.init();
  g.run(PROBE_ITER);
  g.end();
  return 0;
}
#endif
