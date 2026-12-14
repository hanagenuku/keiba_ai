#!/usr/bin/env bash
# collect-odds の収集ファイル（STAGE）を data/odds_ts/ に**追記マージ**する。
#
# 🔴 なぜ cp ではいけないか（2026-12-14）:
#   1日に2回（午前・午後）起動すると、各回の STAGE には**その回の行だけ**が入る。
#   cp で上書きすると、午後の回が午前の回の行を main から消す。
#   sunday-results.yml が keiba.db へ取り込む前に上書きされると、その分は永久に失われる
#   （オッズページは発走前にしか存在しない）。2026-12-13 は午後の回が 18:59 JST に
#   schedule 行だけで上書きし、取り込み（18:40）の後だったので偶然助かった。
#
# 同じ行は1回だけ残す（各回の中間 push で同じ行を何度も書くため）。行の順は保つ。
set -euo pipefail
STAGE="$1"; DEST="$2"
mkdir -p "$DEST"
for f in "$STAGE"/*.jsonl; do
  [ -e "$f" ] || continue
  out="$DEST/$(basename "$f")"
  tmp="$(mktemp)"
  if [ -f "$out" ]; then cat "$out" "$f"; else cat "$f"; fi | awk 'NF && !seen[$0]++' > "$tmp"
  mv "$tmp" "$out"
done
