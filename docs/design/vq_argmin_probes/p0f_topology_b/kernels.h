// P0-f: topology B end to end, R = 2. Two distance tiles (Dense + fused argmin epilogue, per-chain lane ROM) write
// partial keys; reducers one column East read them in place and combine them over a North-to-South cascade.
#pragma once
#include "probe_util.h"

#define TB_R 2         // chains
#define TB_B 16        // tokens per iteration
#define TB_D_PAD 16    // codeword dimension D = 8, padded to 2 * microtile_k
#define TB_NS 512      // codewords per tile (N_slice)
#define TB_M 4         // microtile (4, 8, 8)
#define TB_L 10        // index bits, ceil(log2(R * N_slice))

using adf::input_buffer;
using adf::output_buffer;

void dist0(input_buffer<int8>& a, output_buffer<int32>& part);
void dist1(input_buffer<int8>& a, output_buffer<int32>& part);
void reduce_top(input_buffer<int32>& part, output_cascade<int32>* south);
void reduce_bottom(input_buffer<int32>& part, input_cascade<int32>* north, output_buffer<int32>& idx);
