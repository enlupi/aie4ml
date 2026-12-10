// P0-d: cost of the fused argmin epilogue against today's Dense store, and API semantics on the hardware model.
#pragma once
#include "probe_util.h"

#define EP_B 16        // tokens per call
#define EP_D_PAD 16    // codeword dimension, padded to 2 * microtile_k
#define EP_NS 512      // codewords on the tile (N_slice)
#define EP_KM 8        // microtile reduction depth
#define EP_N 8         // microtile columns
#define EP_L 9         // index bits, ceil(log2 EP_NS)
#define EP_SHIFT 10    // requantization shift of the plain Dense
#define EP_A_BYTES (EP_B * EP_D_PAD)  // one layout of the input; the buffer holds the M = 4 then the M = 8 layout

using adf::input_buffer;
using adf::output_buffer;

void dense_plain_m4(input_buffer<int8>& a, output_buffer<int8>& out);
void dense_plain_m8(input_buffer<int8>& a, output_buffer<int8>& out);
void dense_argmin_m4(input_buffer<int8>& a, output_buffer<int32>& out);
void dense_argmin_m8(input_buffer<int8>& a, output_buffer<int32>& out);
void api_check(input_buffer<int8>& a, output_buffer<int32>& out);
