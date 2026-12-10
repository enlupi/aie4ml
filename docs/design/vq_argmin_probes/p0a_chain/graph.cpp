// P0-a / P0-b graph. Reducers rr[c] sit East of producers kk[c]; the reducer cascade runs North to South.
#include <adf.h>
#include "kernels.h"

using namespace adf;

#ifndef PROBE_COL
#define PROBE_COL 10
#endif
#ifndef PROBE_ROW
#define PROBE_ROW 0
#endif
#ifndef PROBE_ITER
#define PROBE_ITER 4
#endif

class chain_graph : public graph {
public:
  input_plio pin;
  output_plio pout_idx;
  output_plio pout_fifo;
  kernel kk[PROBE_R];
  kernel rr[PROBE_R];
  kernel fs, fd;

  chain_graph() {
    const int COL = PROBE_COL, ROW = PROBE_ROW, R = PROBE_R, B = PROBE_B;
    pin = input_plio::create("in", plio_32_bits, "data/in.txt");
    pout_idx = output_plio::create("idx", plio_32_bits, "data/out_idx.txt");
    pout_fifo = output_plio::create("fifo", plio_32_bits, "data/out_fifo.txt");

    kk[0] = kernel::create(producer0);
    kk[1] = kernel::create(producer1);
    kk[2] = kernel::create(producer2);
    rr[0] = kernel::create(reduce_bottom);
    rr[1] = kernel::create(reduce_mid);
    rr[2] = kernel::create(reduce_top);

    for (int c = 0; c < R; ++c) {
      source(kk[c]) = "kernels.cpp";
      source(rr[c]) = "kernels.cpp";
      runtime<ratio>(kk[c]) = 0.9;
      runtime<ratio>(rr[c]) = 0.9;
      location<kernel>(kk[c]) = tile(COL, ROW + c);
      location<kernel>(rr[c]) = tile(COL + 1, ROW + c);

      connect<>(pin.out[0], kk[c].in[0]);
      dimensions(kk[c].in[0]) = {(unsigned)(R * B)};

      // The hand-over: kk[c] writes its keys into its own memory; rr[c], one column East, reads them in place.
      connect<>(kk[c].out[0], rr[c].in[0]);
      dimensions(kk[c].out[0]) = {(unsigned)B};
      dimensions(rr[c].in[0]) = {(unsigned)B};
      location<buffer>(kk[c].out[0]) = {bank(COL, ROW + c, 0), bank(COL, ROW + c, 3)};
    }

    // North to South: rr[2] (top) -> rr[1] -> rr[0] (bottom).
    connect<cascade>(rr[2].out[0], rr[1].in[1]);
    connect<cascade>(rr[1].out[0], rr[0].in[1]);
    connect<>(rr[0].out[0], pout_idx.in[0]);
    dimensions(rr[0].out[0]) = {(unsigned)B};

    // Buffering probe, two columns further East: fs above fd.
    fs = kernel::create(fifo_src);
    fd = kernel::create(fifo_dst);
    source(fs) = "kernels.cpp";
    source(fd) = "kernels.cpp";
    runtime<ratio>(fs) = 0.9;
    runtime<ratio>(fd) = 0.9;
    location<kernel>(fs) = tile(COL + 3, ROW + 1);
    location<kernel>(fd) = tile(COL + 3, ROW);
    connect<>(pin.out[0], fs.in[0]);
    dimensions(fs.in[0]) = {(unsigned)(R * B)};
    connect<>(pin.out[0], fd.in[0]);
    dimensions(fd.in[0]) = {(unsigned)(R * B)};
    connect<cascade>(fs.out[0], fd.in[1]);
    connect<>(fd.out[0], pout_fifo.in[0]);
    dimensions(fd.out[0]) = {(unsigned)(FIFO_WORDS * 16)};
  }
};

chain_graph g;

#if defined(__AIESIM__) || defined(__X86SIM__)
int main() {
  g.init();
  g.run(PROBE_ITER);
  g.end();
  return 0;
}
#endif
