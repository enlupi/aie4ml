// Kernel-side helpers only: the graph front end and the x86 graph wrapper parse kernel headers without the tile API.
#pragma once
#include <cstdio>
#include "probe_util.h"

// The tile's cycle counter (aie_api/tile.hpp:45-49). Only aiesimulator gives it meaning.
static inline unsigned probe_cycles() { return (unsigned)aie::tile::current().cycles(); }

// Keeps the scheduler from moving work across a timestamp.
#if defined(__chess__)
#define PROBE_SEP() chess_separator_scheduler()
#else
#define PROBE_SEP() do {} while (0)
#endif
