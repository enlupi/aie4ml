// P0-a / P0-b: topology B in miniature (R = 3), plus a two-tile vertical pair that measures cascade buffering.
#pragma once
#include "probe_util.h"

#ifndef PROBE_B
#define PROBE_B 256  // tokens (keys) per iteration; 16 per cascade word
#endif
#ifndef PROBE_R
#define PROBE_R 3
#endif
#ifndef FIFO_WORDS
#define FIFO_WORDS 8   // cascade words the FIFO source writes per iteration
#endif
#ifndef FIFO_DELAY
#define FIFO_DELAY 4000  // cycles the FIFO sink waits before its first read
#endif

using adf::input_buffer;
using adf::output_buffer;

// Distance-tile stand-in: copies slice c of the multicast input into its partial-key buffer.
void producer0(input_buffer<int32>& in, output_buffer<int32>& part);
void producer1(input_buffer<int32>& in, output_buffer<int32>& part);
void producer2(input_buffer<int32>& in, output_buffer<int32>& part);

// Reducers, as in the design doc's section 7.3. The partial-key buffer is read in place from the West neighbour.
void reduce_top(input_buffer<int32>& part, output_cascade<int32>* south);
void reduce_mid(input_buffer<int32>& part, input_cascade<int32>* north, output_cascade<int32>* south);
void reduce_bottom(input_buffer<int32>& part, input_cascade<int32>* north, output_buffer<int32>& out);

// Buffering probe: the source time-stamps each cascade write; the sink waits FIFO_DELAY cycles before reading.
void fifo_src(input_buffer<int32>& trig, output_cascade<int32>* south);
void fifo_dst(input_buffer<int32>& trig, input_cascade<int32>* north, output_buffer<int32>& out);
