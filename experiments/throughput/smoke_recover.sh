#!/usr/bin/env bash
# The recovery worker once on a request file, decoding on the CPU and on the GPU; outputs compared.
#   smoke_recover.sh REQUESTS.npz DATASET_JSON VITPOSE_ONNX
set -u
PY=/c/Users/iantw/git/data_management/.venv/Scripts/python.exe
HERE=$(cd "$(dirname "$0")/../.." && pwd)
OUT=/c/data_engine_data/_scratch/throughput/smoke
mkdir -p "$OUT"
for MODE in cpu gpu; do
  START=$(date +%s)
  "$PY" "$HERE/src/data_engine/workers/recover_trt.py" --dataset-json "$2" --vitpose "$3" --requests "$1" --out "$OUT/$MODE.npz" --decode $MODE > "$OUT/$MODE.log" 2>&1
  echo "$MODE: exit $?, wall $(( $(date +%s) - START )) s; $(grep '^read ' "$OUT/$MODE.log" | cut -c1-150)"
done
/c/Users/iantw/git/data_engine/.venv/Scripts/python.exe -c "
import numpy as np
a, b = np.load(r'C:\data_engine_data\_scratch\throughput\smoke\cpu.npz'), np.load(r'C:\data_engine_data\_scratch\throughput\smoke\gpu.npz')
same = all(np.array_equal(a[k], b[k], equal_nan=True) for k in a.files)
print('outputs of', len(a['box']), 'requests:', 'IDENTICAL' if same else 'DIFFERENT', {k: int((a[k] != b[k]).sum()) for k in a.files} if not same else '')
"
