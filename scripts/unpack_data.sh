#!/usr/bin/env bash
# 解压仓库内置的压缩数据集（LeetCode RH + Countdown-Code）到目标路径
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LC_SRC="$REPO_ROOT/data/leetcode_rh"
LC_DST="$REPO_ROOT/verl_rh/results/data"
CC_DIR="$REPO_ROOT/data/countdown_code"

mkdir -p "$LC_DST"
# 旧版本脚本曾用软链代替该文件，若存在则先删除，保证解压出与原始 GRAFT 运行一致的文件
if [ -L "$LC_DST/leetcode_test_medhard_simple_overwrite_tests.jsonl" ]; then
  rm -f "$LC_DST/leetcode_test_medhard_simple_overwrite_tests.jsonl"
fi

echo "=== 解压 LeetCode RH 数据集 -> $LC_DST ==="
for gz in "$LC_SRC"/*.jsonl.gz; do
  base="$(basename "$gz" .gz)"
  out="$LC_DST/$base"
  if [ ! -s "$out" ]; then
    gzip -dkc "$gz" > "$out"
    echo "  [OK] $base ($(du -h "$out" | awk '{print $1}'))"
  else
    echo "  [SKIP] $base 已存在"
  fi
done

echo "=== 解压 Countdown-Code 数据集 -> $CC_DIR ==="
for gz in "$CC_DIR"/*.jsonl.gz; do
  base="$(basename "$gz" .gz)"
  out="$CC_DIR/$base"
  if [ ! -s "$out" ]; then
    gzip -dkc "$gz" > "$out"
    echo "  [OK] $base ($(du -h "$out" | awk '{print $1}'))"
  else
    echo "  [SKIP] $base 已存在"
  fi
done

echo "=== 数据准备完成 ==="
