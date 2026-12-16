#!/bin/sh
set -eu
target=/run/hawkeye-npu
while :; do
    if cat /sys/kernel/debug/rknpu/load > "$target/.load" 2>/dev/null && [ -s "$target/.load" ]; then
        mv -f "$target/.load" "$target/load"
    else
        rm -f "$target/.load" "$target/load"
    fi
    sleep 1
done
