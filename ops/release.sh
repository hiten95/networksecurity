#!/usr/bin/env bash
# Run only on a dedicated Linux Docker host. Keep the previous container for rollback.
set -euo pipefail
image="${1:?Provide a tested local image ID}"
name=phishguard
opts=(--read-only --tmpfs /tmp:rw,noexec,nosuid,size=64m --cap-drop ALL --security-opt no-new-privileges)
docker image inspect "$image" >/dev/null
test_id=$(docker run -d "${opts[@]}" -p 127.0.0.1::8000 "$image")
trap 'docker rm -f "$test_id" >/dev/null' EXIT
python3 ops/smoke.py "http://$(docker port "$test_id" 8000/tcp)"
previous=""
if docker inspect "$name" >/dev/null 2>&1; then
  previous="phishguard-previous-$(date +%s)"
  docker rename "$name" "$previous"
  docker stop "$previous"
fi
if docker run -d "${opts[@]}" --name "$name" --restart unless-stopped -p 127.0.0.1:8080:8000 "$image" &&
    python3 ops/smoke.py http://127.0.0.1:8080; then
  echo "Release healthy. Prior container: $previous"
else
  docker rm -f "$name" || true
  if [[ -n "$previous" ]]; then
    docker rename "$previous" "$name"
    docker start "$name"
  fi
  exit 1
fi
