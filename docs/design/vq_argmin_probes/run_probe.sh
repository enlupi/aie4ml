#!/usr/bin/env bash
# Builds and optionally simulates one Stage 0 probe, out of tree.
# Usage: run_probe.sh <probe_dir> <vek385|vek280> <x86|hw> <sim|nosim> [extra v++ arguments...]
# BUILD_ROOT (default: $TMPDIR/vq_argmin_probes, outside the repository) and TAG (a suffix for the build folder) may be set.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
probe=$1 dev=$2 tgt=$3 sim=$4
shift 4
BUILD_ROOT=${BUILD_ROOT:-${TMPDIR:-/tmp}/vq_argmin_probes}
out=$BUILD_ROOT/${probe}_${dev}_${tgt}${TAG:+_$TAG}
PY=${PY:-$HOME/miniconda3/envs/aie4ml_env/bin/python}

rm -rf "$out" && mkdir -p "$out"
cp "$HERE/$probe"/* "$HERE/common"/* "$out"/
cd "$out" || exit 1
# shellcheck disable=SC1090
set +u  # settings64.sh reads unset variables
source "$HOME/AMD/2026.1.1/Vitis/settings64.sh" >/dev/null 2>&1
set -u

case $dev in
  vek385) target_arg="--part=xc2ve3858-ssva2112-2MP-e-S" ;;
  vek280) target_arg="--platform=$XILINX_VITIS/base_platforms/xilinx_vek280_base_202610_1/xilinx_vek280_base_202610_1.xpfm" ;;
  *) echo "unknown device $dev" >&2; exit 2 ;;
esac
case $tgt in
  x86) vtarget=x86sim; work=Work_x86 ;;
  hw) vtarget=hw; work=Work ;;
  *) echo "unknown target $tgt" >&2; exit 2 ;;
esac

[ -f check.py ] && "$PY" check.py gen

start=$(date +%s)
v++ --compile --mode aie --target=$vtarget --config aie.cfg $target_arg --include=. \
  --aie.workdir=./$work --aie.output-archive=libadf.a graph.cpp "$@" >compile.log 2>&1
rc=$?
echo "[$probe $dev $tgt] compile rc=$rc in $(( $(date +%s) - start )) s (log: $out/compile.log)"
[ $rc -ne 0 ] && exit $rc
[ "$sim" = nosim ] && exit 0

start=$(date +%s)
if [ "$tgt" = x86 ]; then
  timeout ${SIM_TIMEOUT:-600} x86simulator --pkg-dir=./$work >sim.log 2>&1; rc=$?; simout=x86simulator_output/data
else
  timeout ${SIM_TIMEOUT:-1800} aiesimulator --pkg-dir=./$work >sim.log 2>&1; rc=$?; simout=aiesimulator_output/data
fi
echo "[$probe $dev $tgt] sim rc=$rc in $(( $(date +%s) - start )) s (log: $out/sim.log)"
[ $rc -ne 0 ] && exit $rc
[ -f check.py ] && "$PY" check.py check "$simout"
exit $?
