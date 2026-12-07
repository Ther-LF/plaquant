#!/bin/bash
# run_ncu.sh RUN_NAME SHAPE M CFG STAGES
# Profiles the fused b1 kernel with ncu --set full. GB10 has RmProfilingAdminOnly=1
# so ncu MUST run under sudo; we preserve HOME/PATH so the root-launched python finds
# the venv + cached sm_121 .so. Writes to profile/RUN_NAME/.
set -e
RUN=${1:?}; SHAPE=${2:?}; M=${3:?}; CFG=${4:?}; ST=${5:?}
WS=/home/luofan/plaquant/kernels/mixed_gemm_sm120/gb10_kda
D=$WS/profile/$RUN
mkdir -p $D/reports $D/analysis
PY=/home/luofan/.venv/bin/python
NCU=/usr/local/cuda-13.0/bin/ncu
KREGEX="b1_mw_kernel|b1_ws_kernel"
sudo -n env HOME=/home/luofan PATH=/home/luofan/.venv/bin:/usr/local/cuda-13.0/bin:/usr/bin:/bin \
     TORCH_CUDA_ARCH_LIST=12.1a \
     $NCU --set full --launch-count 1 --launch-skip 2 \
     --kernel-name-base demangled --kernel-name "regex:$KREGEX" \
     -f -o $D/reports/full \
     $PY $WS/ncu_oneshot.py $SHAPE $M $CFG $ST 5 2>&1 | tee $D/reports/full.log
sudo -n chown -R luofan:luofan $D 2>/dev/null || true
echo NCU_FULL_DONE
