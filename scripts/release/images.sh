#!/bin/bash
# Creates a multi-architecture image tag and refuses to change one that exists.
#
#   images.sh join DST DIGEST_REF...   an index over per-architecture images
#   images.sh copy DST SRC             the same index under another name
#
# A rerun finds DST already there. It passes when DST is what this call would
# have made and fails otherwise, so a published version tag never moves.
set -euo pipefail

inspect() { docker buildx imagetools inspect "$@"; }

index_digest() { inspect --raw "$1" | sha256sum | cut -d' ' -f1; }

verify() {
  local platforms
  platforms=$(inspect "$1" | grep 'Platform:')
  echo "$platforms"
  for p in linux/amd64 linux/arm64; do
    grep -q "$p\$" <<<"$platforms" || { echo "$1 has no $p image" >&2; exit 1; }
  done
}

cmd=${1:?join or copy}
dst=${2:?destination}
shift 2
[ "$#" -gt 0 ] || { echo "no source" >&2; exit 2; }

exists=false
inspect --raw "$dst" > /dev/null 2>&1 && exists=true

case "$cmd" in
  join)
    if $exists; then
      raw=$(inspect --raw "$dst")
      for ref in "$@"; do
        grep -q "${ref#*@}" <<<"$raw" || { echo "$dst exists and lacks ${ref#*@}" >&2; exit 1; }
      done
      echo "$dst already joins these images"
    else
      docker buildx imagetools create -t "$dst" "$@"
    fi
    ;;
  copy)
    [ "$#" -eq 1 ] || { echo "copy takes one source" >&2; exit 2; }
    if $exists; then
      [ "$(index_digest "$dst")" = "$(index_digest "$1")" ] ||
        { echo "$dst exists and differs from $1" >&2; exit 1; }
      echo "$dst already matches $1"
    else
      docker buildx imagetools create -t "$dst" "$1"
    fi
    ;;
  *) echo "usage: images.sh join|copy DST SRC..." >&2; exit 2 ;;
esac
verify "$dst"
