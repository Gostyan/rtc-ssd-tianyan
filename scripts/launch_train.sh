#!/usr/bin/env bash
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
config_path="$(realpath "${1:?Usage: scripts/launch_train.sh CONFIG [--resume]}")"
shift
run_output="$(python -c 'import sys; from pathlib import Path; from rtc_sdd.runtime import load_config; print(Path(load_config(sys.argv[1])[0]["output_dir"]).resolve())' "$config_path")"
mkdir -p "$run_output"
nohup setsid python -u -m rtc_sdd.runtime --config "$config_path" "$@" >>"$run_output/launcher.log" 2>&1 < /dev/null &
printf 'Launched PID %s\n' "$!"
printf 'tail -f %q\ncat %q\nwatch -n 2 nvidia-smi\n' "$run_output/launcher.log" "$run_output/status.json"
