#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
case "${1:-furnished}" in
    furnished|kitchen) world="rc2025_${1:-furnished}.sdf" ;;
    *) echo 'Usage: ./preview.sh [furnished|kitchen]' >&2; exit 2 ;;
esac
export GZ_SIM_RESOURCE_PATH="$HOME/gz_models${GZ_SIM_RESOURCE_PATH:+:$GZ_SIM_RESOURCE_PATH}"
export GZ_PARTITION="rc2025_preview_$$"
exec gz sim -r "$PWD/$world"
