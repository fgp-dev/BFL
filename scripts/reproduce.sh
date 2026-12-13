#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
output=${1:-results/local}
mkdir -p "$output"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
python3 benchmarks/paper.py --output "$output/paper.json"
python3 benchmarks/additional.py --output "$output"
python3 benchmarks/logic.py --output "$output"
/usr/bin/time -f '%M' -o "$output/performance-peak-rss-kib.txt" \
  build/bfl_performance > "$output/performance.csv"
python3 scripts/report.py --results "$output" --build build
