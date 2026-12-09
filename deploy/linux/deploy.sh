#!/usr/bin/env bash
set -euo pipefail

base=/srv/hawkeye
units=(hawkeye-web.service hawkeye-worker.service)
mode=${1:-}
release_id=${2:-}
case "$mode:$#" in
    prepare:1|activate:2) ;;
    *) echo "Usage: $0 prepare | activate <commit>" >&2; exit 2 ;;
esac

exec 9>"$base/.deploy.lock"
flock -n 9 || { echo "A Hawkeye deployment is already in progress" >&2; exit 1; }

if [[ $mode == prepare ]]; then
    git -C "$base/repo" fetch origin refs/heads/main
    release_id=$(git -C "$base/repo" rev-parse 'FETCH_HEAD^{commit}')
fi
[[ $release_id =~ ^[0-9a-f]{40}$ ]] || { echo "Expected a full Git commit SHA" >&2; exit 2; }
release="$base/releases/$release_id"

if [[ $mode == prepare ]]; then
    if [[ ! -f "$release/.prepared" ]]; then
        # Reuse the same absolute path so virtualenv entry points stay valid on retry.
        mkdir -p "$release"
        git -C "$base/repo" archive "$release_id" | tar -x -C "$release"
        manifest="$release/deploy/linux/models.sha256"
        model_set=$(sha256sum "$manifest" | cut -d ' ' -f 1)
        weights="/var/lib/hawkeye/models/$model_set"
        (cd "$weights" && sha256sum -c "$manifest")
        while read -r _ model; do
            ln -sfn "$weights/$model" "$release/runtime/$model"
        done < "$manifest"

        "$base/python/bin/python3.12" -m venv "$release/.venv"
        python="$release/.venv/bin/python"
        "$python" -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
        "$python" -m pip install -r "$release/requirements-web.txt" -r "$release/requirements-engine.txt" \
            -r "$release/deploy/linux/requirements-postgres.txt"
        "$python" -m pip check
        (cd "$release" && YOLO_CONFIG_DIR="$release/.ultralytics-preflight" \
            "$python" -c 'import cv2, torch, torchvision, web.app, web.worker; assert not torch.version.cuda')
        "$python" -m pip freeze > "$release/installed-dependencies.txt"
        touch "$release/.prepared"
    fi
    printf 'Prepared commit %s\n' "$release_id"
    exit 0
fi

if [[ ! -f "$release/.prepared" ]]; then
    echo "Commit $release_id has no prepared release" >&2
    exit 1
fi

# Run only after the operator has drained active scoring jobs and applied compatible migrations.
current="$base/current"
previous=$(readlink "$current" || true)
scratch=$(mktemp -d "$base/.activate.XXXXXXXX")
trap 'rmdir "$scratch"' EXIT
point_current_to() {
    ln -s "$1" "$scratch/current"
    mv -Tf "$scratch/current" "$current"
}
start_and_check() {
    sudo -n systemctl start "${units[@]}" || return 1
    for attempt in {1..12}; do
        if curl -fsS --max-time 2 http://127.0.0.1:8016/login >/dev/null &&
            systemctl is-active --quiet hawkeye-web.service &&
            systemctl is-active --quiet hawkeye-worker.service; then
            return 0
        fi
        sleep 1
    done
    return 1
}

sudo -n systemctl stop "${units[@]}"
point_current_to "$release"
if start_and_check; then
    printf 'Active commit %s\n' "$release_id"
    exit 0
fi

echo "Release startup check failed" >&2
sudo -n systemctl stop "${units[@]}"
if [[ -n $previous ]]; then
    point_current_to "$previous"
    start_and_check || echo "Previous release also failed its startup check" >&2
else
    unlink "$current"
fi
exit 1
