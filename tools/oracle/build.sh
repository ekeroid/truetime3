#!/bin/sh
# Build the TrueTime 2.0 oracle and regenerate the golden traces.
#
#   TRUETIME2_DIR=/path/to/truetime-2.0 tools/oracle/build.sh
#
# The oracle compiles the ORIGINAL kernel sources (kernel/*.cpp, unmodified)
# against a tiny MEX shim, so no MATLAB is needed.
set -eu
: "${TRUETIME2_DIR:?set TRUETIME2_DIR to an unpacked truetime-2.0 directory}"
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
BUILD="$HERE/build"
mkdir -p "$BUILD"
# runKernel and the kernel primitives, without the Simulink callbacks
head -461 "$TRUETIME2_DIR/kernel/ttkernel.cpp" > "$BUILD/ttkernel_core.cpp"
echo "#endif" >> "$BUILD/ttkernel_core.cpp"
${CXX:-g++} -O2 -std=c++11 -w -I"$HERE/shim" -I"$BUILD" -I"$TRUETIME2_DIR/kernel" \
  "$HERE/oracle.cpp" -o "$BUILD/oracle"
for s in servo1 servo1cs servo3 servo4 three_dm three_edf three_edf_kill three_edf_skip \
         three_nonpreempt three_multicore three_wcet \
         mon_pi mon_pi_cs mon_multicore mon_event sem mbox \
         cbs_soft cbs_hard tbs hooks trigger \
         clock_slow clock_fast clock_sync dvs ttdisp; do
  "$BUILD/oracle" "$s" 2.0 > "$ROOT/golden/$s.csv"
  echo "golden/$s.csv"
done
