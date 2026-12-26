#!/bin/sh
# Copies the saved answers and the 7B model's engine from the folder the experiment ran in.
# usage: sh collect_results.sh ~/blood-translate
set -eu
from="${1:?usage: sh collect_results.sh FOLDER}"
to="$(dirname "$0")/results"
for f in "$from"/results-*.jsonl "$from"/trial-*.jsonl "$from"/first-plan-run.jsonl "$from"/second-plan-run.jsonl; do
    [ -f "$f" ] || continue
    case "$f" in
        # These two are saved under clearer names (trial-30-tries, second-plan-run).
        */results-qwen2.5_coder_1.5b-engine.jsonl|*/results-qwen2.5_coder_7b-planned.jsonl) continue ;;
    esac
    cp "$f" "$to/"
done
engine="$from/engine-qwen2.5_coder_7b"
if [ -d "$engine" ]; then
    mkdir -p "$to/engine-7b"
    cp "$engine"/*.blood "$to/engine-7b/"
fi
echo "Collected into $to:"
ls "$to"
