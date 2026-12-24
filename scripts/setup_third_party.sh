#!/usr/bin/env bash
# clone the public code that PoseLoop builds on, at the versions we used. Read the licence of every project before use.
set -euo pipefail; ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); mkdir -p "$ROOT/third_party"; cd "$ROOT/third_party"
get() { [ -d "$2" ] || git clone "https://github.com/$1.git" "$2"; git -C "$2" checkout -q "$3"; }
get WangYuLin-SEU/WAPR WAPR 2150b17
get thodan/bop_toolkit bop_toolkit de5451f
git -C WAPR apply --check "$ROOT/patches/wapr_box_only.patch" 2>/dev/null && git -C WAPR apply "$ROOT/patches/wapr_box_only.patch" && echo "WAPR: memory patch applied"
echo "WAPR weights need an accepted licence on Hugging Face (SEU-WYL/WAPR); then run: hf auth login"
