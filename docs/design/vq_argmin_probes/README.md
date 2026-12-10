# Stage 0 probes for the topology-B argmin

Hand-written ADF designs that answer the hardware questions of `../vq_argmin_topology_b.md` (§2, §11 Stage 0,
§12). They do not use aie4ml. Results are recorded in the design doc, §13.

| Probe | Question |
| --- | --- |
| `p0a_chain` | P0-a/P0-b: does aiecompiler accept a pinned North-to-South reducer chain, with each reducer reading its West neighbour's buffer in place? What does a reducer step cost, and how many cascade words does a link buffer? |
| `p0c_turn` | P0-c: does a chain that changes direction (West-in/South-out, North-in/East-out) compile and run? |
| `p0c_up` | Negative control: a South-to-North cascade, which the hardware cannot do. The hw compile should refuse it; the x86 compile accepts it. |
| `p0d_epilogue` | R7/R8/R12 and §4.3: the cycle cost of the fused argmin epilogue against today's Dense store at microtiles (4, 8, 8) and (8, 8, 8); `acc32` to `int32` conversion, `upshift` saturation and `aie::min<uint32>` on the hardware model. |
| `p0e_bigweights` | R9: can a kernel own a 32 KB weight array (two banks) as an asynchronous run-time parameter? |
| `p0f_topology_b` | Topology B end to end: two distance tiles with the fused epilogue and per-chain lane ROMs, a pad-lane codebook (K = 1000 of 1024), reducers over a North-to-South cascade. `CODEBOOK=toy` or `full`; `LANE_BUG=1` is the negative control. |

Run one at a time (the machine runs one Vitis job at a time). For `hw`, also limit the per-tile ELF builds, e.g.
`--aie.Xelfgen=-j2`: aiecompiler defaults to `make -j8`, and the machine crashed during that step once. The x86
compile does not place or route, so x86 results say nothing about cascade direction (see `p0c_up`).

```
BUILD_ROOT=/some/scratch ./run_probe.sh p0a_chain vek385 hw sim
```

Arguments: probe folder, `vek385` or `vek280`, `x86` or `hw`, `sim` or `nosim`, then extra `v++` arguments. Builds go
to `$BUILD_ROOT/<probe>_<device>_<target>`, outside the repository. Each probe's `check.py` writes the stimulus
before the compile and checks the simulator output after it. Kernels print `PROBE ...` lines with cycle stamps,
which only aiesimulator makes meaningful.
