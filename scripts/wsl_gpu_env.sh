#!/usr/bin/env bash
# Export LD_LIBRARY_PATH so PyTorch can load nvidia-* wheel libraries in WSL.
# Source after wsl_ensure_env.sh (venv must exist).

# shellcheck source=scripts/wsl_common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/wsl_common.sh"

if [[ ! -d "${WSL_VENV}" ]]; then
  return 0 2>/dev/null || exit 0
fi

_wsl_nvidia_libs="$(
  find "${WSL_VENV}" -path '*/nvidia/*/lib*' -type d 2>/dev/null | sort -u | paste -sd: -
)"

if [[ -f /usr/lib/wsl/lib/libcuda.so ]]; then
  case ":${LIBRARY_PATH:-}:" in
    *:/usr/lib/wsl/lib:*) ;;
    *) export LIBRARY_PATH="/usr/lib/wsl/lib${LIBRARY_PATH:+:${LIBRARY_PATH}}" ;;
  esac
  case ":${LD_LIBRARY_PATH:-}:" in
    *:/usr/lib/wsl/lib:*) ;;
    *) export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" ;;
  esac
fi

if [[ -n "${_wsl_nvidia_libs}" ]]; then
  export LD_LIBRARY_PATH="${_wsl_nvidia_libs}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

unset _wsl_nvidia_libs

export TORCHINDUCTOR_FX_GRAPH_CACHE="${TORCHINDUCTOR_FX_GRAPH_CACHE:-1}"
export TORCHINDUCTOR_AUTOGRAD_CACHE="${TORCHINDUCTOR_AUTOGRAD_CACHE:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
if [[ -z "${TORCHINDUCTOR_CACHE_DIR:-}" ]]; then
  _cache_home="${XDG_CACHE_HOME:-${HOME}/.cache}"
  if [[ -n "${_cache_home}" && "${_cache_home}" != /mnt/* ]]; then
    export TORCHINDUCTOR_CACHE_DIR="${_cache_home}/stepcovnet/torchinductor_cache"
  else
    export TORCHINDUCTOR_CACHE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_tmp/torchinductor_cache"
  fi
  unset _cache_home
fi
