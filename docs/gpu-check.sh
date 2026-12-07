#!/usr/bin/env bash
# ORACLE song engine: test which settings let PyTorch run on this AMD GPU.
# Run from anywhere:  bash gpu-check.sh "/path/to/Oracle Storage/song-engine/python"
PY_DIR="${1:-$HOME/.local/share/oracle/music/song-engine/python}"
PY="$PY_DIR/bin/python3"
LIB="$(ls -d "$PY_DIR"/lib/python3.*/site-packages/torch/lib 2>/dev/null | head -1)"
TEST='
import torch, sys
try:
    x = torch.randn(256, 256, device="cuda"); r = (x @ x).sum().item(); torch.cuda.synchronize(); res = "OK"
except Exception as e:
    res = "FAIL: " + str(e).splitlines()[0]
devs = ", ".join(f"{torch.cuda.get_device_name(i)} ({torch.cuda.get_device_properties(i).gcnArchName})"
                 for i in range(torch.cuda.device_count()))
libs = sorted({l.split()[-1] for l in open("/proc/self/maps") if any(k in l for k in ("libamdhip64", "libhsa-runtime", "librocblas", "libhipblaslt", "libdrm_amdgpu"))})
print(res, "|", devs)
if "-v" in sys.argv: print("   libraries:", *libs, sep="\n     ")
'
run() { echo "== $1"; shift; env "$@" "$PY" -c "$TEST" ${VERBOSE:+-v} 2>&1 | tail -3; }
echo "PyTorch: $("$PY" -c 'import torch;print(torch.__version__)' 2>&1 | tail -1)   kernel: $(uname -r)"
echo "System ROCm: $(cat /opt/rocm/.info/version 2>/dev/null || echo none)"
VERBOSE=1 run "as is" -u ROCM_PATH
run "only the big GPU (ROCR_VISIBLE_DEVICES=0)" -u ROCM_PATH ROCR_VISIBLE_DEVICES=0
run "only GPU 1 (ROCR_VISIBLE_DEVICES=1)" -u ROCM_PATH ROCR_VISIBLE_DEVICES=1
run "chip family 11.0.0" -u ROCM_PATH HSA_OVERRIDE_GFX_VERSION=11.0.0
run "big GPU + chip family 11.0.0" -u ROCM_PATH ROCR_VISIBLE_DEVICES=0 HSA_OVERRIDE_GFX_VERSION=11.0.0
run "PyTorch's own libraries + big GPU" -u ROCM_PATH LD_LIBRARY_PATH="$LIB" ROCR_VISIBLE_DEVICES=0
run "no SDMA (copy engine off) + big GPU" -u ROCM_PATH HSA_ENABLE_SDMA=0 ROCR_VISIBLE_DEVICES=0
run "system ROCm libraries first + big GPU" LD_LIBRARY_PATH=/opt/rocm/lib ROCR_VISIBLE_DEVICES=0
