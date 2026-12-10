// P0-e: can a kernel own a 32 KB weight array, twice the 16 KB bank, as an asynchronous run-time parameter?
#pragma once
#include "probe_util.h"

#define BIG_BYTES 32768

void big_sum(adf::input_buffer<int32>& trig, const int8 (&w)[BIG_BYTES], adf::output_buffer<int32>& out);
