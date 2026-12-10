// P0-c: a cascade chain that changes direction. Each stage adds 1 to every element.
#pragma once
#include "probe_util.h"

#ifndef TURN_WORDS
#define TURN_WORDS 4
#endif

using adf::input_buffer;
using adf::output_buffer;

void t_first(input_buffer<int32>& in, output_cascade<int32>* out);
void t_mid(input_cascade<int32>* in, output_cascade<int32>* out);
void t_last(input_cascade<int32>* in, output_buffer<int32>& out);
