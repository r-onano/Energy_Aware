#!/bin/bash
# Resume a large HTTP download using parallel byte-range requests (per-connection throughput limited).
# usage: fetch_parallel.sh URL FILE TOTAL_BYTES NPARTS
URL=$1; F=$2; TOT=$3; P=$4
S=$(stat -c %s "$F"); REM=$((TOT-S)); CH=$(( (REM + P - 1)/P )); mkdir -p parts
for i in $(seq 0 $((P-1))); do
  st=$((S + i*CH)); en=$((st+CH-1)); [ $en -ge $TOT ] && en=$((TOT-1))
  ( n=0; while :; do have=$(stat -c %s parts/p$i 2>/dev/null || echo 0); want=$((en-st+1)); [ $have -ge $want ] && break
      curl -s -r $((st+have))-$en "$URL" >> parts/p$i; n=$((n+1)); [ $n -gt 20 ] && break; done ) &
done
wait
for i in $(seq 0 $((P-1))); do cat parts/p$i >> "$F"; done
echo "final size $(stat -c %s "$F") expected $TOT"
