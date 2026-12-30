#!/usr/bin/env bash
# Build the Ductus film in its own pinned Bloodshot checkout.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
engine="$root/third_party/bloodshot"
pin=2d430d99d0ce8c589e4a0974941e642e71423b85
film=handwriting_studio
if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --setup ) ]]; then
    echo "Usage: bash scripts/build_renderer.sh [--setup]" >&2
    exit 2
fi
if [[ ${1:-} == --setup && ! -e "$engine" ]]; then
    mkdir -p "$engine"
    git -C "$engine" init -q
    git -C "$engine" remote add origin https://github.com/anomalyco/bloodshot.git
    git -C "$engine" fetch --depth=1 origin "$pin"
    git -C "$engine" checkout --detach "$pin"
fi
if [[ ! -d "$engine/.git" || "$(git -C "$engine" rev-parse HEAD)" != "$pin" ]]; then
    echo "Expected a dedicated Bloodshot checkout at $engine ($pin)." >&2
    echo "On a fresh clone, run: bash scripts/build_renderer.sh --setup" >&2
    exit 1
fi
cd "$engine"
if [[ ${1:-} == --setup ]]; then
    ./scripts/bloodshot setup
fi

mkdir -p src/examples/studies
src="$root/src/bloodshot/$film.blood"
dst="src/examples/studies/$film.blood"
# Only replace copies made by this script. Never clobber edits in the engine.
stamp=".git/ductus-film.sha"
if [[ -L "$dst" ]]; then
    echo "Refusing to overwrite a symlink: $dst" >&2
    exit 1
fi
if [[ -f "$dst" ]] && ! cmp -s "$src" "$dst"; then
    if [[ ! -f "$stamp" || "$(git hash-object "$dst")" != "$(<"$stamp")" ]]; then
        echo "Local edits in $engine/$dst; move them aside before building." >&2
        exit 1
    fi
fi
cp "$src" "$dst"
git hash-object "$dst" > "$stamp"
./scripts/bloodshot build "$film"
test -x "target/$film"
