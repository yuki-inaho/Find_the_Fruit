#!/usr/bin/env bash
set -euo pipefail

# Use the NVIDIA Vulkan ICD on hosts that also expose software or iGPU ICDs.
if [[ -z "${VK_DRIVER_FILES:-}${VK_ICD_FILENAMES:-}" ]]; then
    for icd in /usr/share/vulkan/icd.d/nvidia_icd.json \
               /usr/local/share/vulkan/icd.d/nvidia_icd.json \
               /etc/vulkan/icd.d/nvidia_icd.json; do
        if [[ -r "$icd" ]]; then
            export VK_DRIVER_FILES="$icd"
            export VK_ICD_FILENAMES="$icd"
            break
        fi
    done
fi

export OMNI_KIT_ACCEPT_EULA=YES
export PYTHONUNBUFFERED=1
if [[ "${1:-}" == "--robot-bench" ]]; then
    shift
    command=(python -m find_the_fruit.robot_bench "$@")
else
    command=(find-the-fruit-train --headless "$@")
fi
exec env -u DISPLAY -u WAYLAND_DISPLAY -u XAUTHORITY uv run --no-sync "${command[@]}"
