#!/bin/bash
# Attaches every file in DIR to the GitHub release TAG and refuses to replace
# one. A file already attached passes when its bytes match and fails when they
# do not, so a rerun cannot swap what a candidate was built from.
#
#   upload.sh TAG DIR
set -euo pipefail

tag=${1:?tag}
dir=${2:?directory}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

have=$(gh release view "$tag" --json assets --jq '.assets[].name')
for f in "$dir"/*; do
  name=$(basename "$f")
  if grep -qxF -- "$name" <<<"$have"; then
    gh release download "$tag" --pattern "$name" --dir "$tmp" --clobber
    cmp -s -- "$f" "$tmp/$name" || { echo "$tag already has a different $name" >&2; exit 1; }
    echo "$name is already attached"
  else
    gh release upload "$tag" "$f"
  fi
done
