#!/usr/bin/env bash
# Shared CPU-only statistics settings. Source after PYTHON is configured.
# Explicit STATS_NUM_WORKERS overrides automatic sizing.
# GPFS scan probe on 166 physical cores: 160 workers beat 128 and 256;
# see STATS_RUNTIME.md for workload, timings and limitations.
uam_configure_stats_runtime() {
  if [[ "${STATS_NUM_WORKERS:-auto}" == "auto" ]]; then
    STATS_NUM_WORKERS="$("${PYTHON}" - <<'PY'
import os
from pathlib import Path

# Bound process parallelism by physical cores, affinity, quota and available RAM.
affinity = os.sched_getaffinity(0)
cores = set()
for cpu in affinity:
    topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
    try:
        cores.add(((topology / "physical_package_id").read_text().strip(),
                   (topology / "core_id").read_text().strip()))
    except OSError:
        cores.add(("cpu", cpu))
cpu_budget = min(len(affinity), len(cores))
try:
    quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
    if quota != "max":
        cpu_budget = min(cpu_budget, max(1, int(quota) // int(period)))
except OSError:
    pass
available = next(int(line.split()[1]) * 1024
                 for line in Path("/proc/meminfo").read_text().splitlines()
                 if line.startswith("MemAvailable:"))
try:
    limit = Path("/sys/fs/cgroup/memory.max").read_text().strip()
    if limit != "max":
        current = int(Path("/sys/fs/cgroup/memory.current").read_text())
        available = min(available, max(0, int(limit) - current))
except OSError:
    pass
# Leave CPU/memory headroom; sampled Verse workers use about 1.4 GiB each.
print(max(1, min(160, cpu_budget - 4, (available - 8 * 1024**3) // (2 * 1024**3))))
PY
)" || return
  fi
  if [[ ! "${STATS_NUM_WORKERS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "STATS_NUM_WORKERS must be auto or a positive integer: ${STATS_NUM_WORKERS}" >&2
    return 1
  fi
  echo "Action statistics: ${STATS_NUM_WORKERS} CPU workers; math/reader/io threads=${STATS_MATH_THREADS:-1}/${STATS_READER_THREADS:-1}/${STATS_IO_THREADS:-2}"
}

uam_run_action_stats() {
  local -a stats_args=("$@")
  case "${STATS_INCLUDE_DIAGNOSTICS:-0}" in
    0) ;;
    1) stats_args+=(--include-diagnostics) ;;
    *) echo "STATS_INCLUDE_DIAGNOSTICS must be 0 or 1" >&2; return 1 ;;
  esac
  if [[ "${UAM_STATS_COORDINATE:-0}" == 1 ]]; then
    local runtime_dir
    runtime_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
    stats_args=("${PYTHON}" "${runtime_dir}/distributed_stats.py" -- "${stats_args[@]}")
  fi
  # These limits apply only to statistics, including spawned worker processes.
  env OMP_NUM_THREADS="${STATS_MATH_THREADS:-1}" \
    OPENBLAS_NUM_THREADS="${STATS_MATH_THREADS:-1}" \
    MKL_NUM_THREADS="${STATS_MATH_THREADS:-1}" \
    NUMEXPR_NUM_THREADS="${STATS_MATH_THREADS:-1}" \
    TOKIO_WORKER_THREADS="${STATS_READER_THREADS:-1}" \
    RAYON_NUM_THREADS="${STATS_READER_THREADS:-1}" \
    LANCE_CPU_THREADS="${STATS_READER_THREADS:-1}" \
    LANCE_IO_THREADS="${STATS_IO_THREADS:-2}" \
    "${stats_args[@]}"
}
