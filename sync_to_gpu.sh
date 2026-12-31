#!/usr/bin/env bash
# 把 void-class 实验全套代码同步到 GPU 机器，并用 md5 清单校验远端一致性。
#
# 背景：GPU 机 /workspace/OBWX1 已两次因「远端文件是旧版」报错
#   1) losses.py 缺 weighted 分支（2026-10-11）
#   2) run_v2.py 残留「方案 3 只实现在融合模型上」拦截（2026-10-17）
# 本脚本一次性同步全部相关文件并校验，杜绝第三次。
#
# 用法（在 F:\OBWX 根目录，Git Bash 下执行）:
#   bash sync_to_gpu.sh <user@gpu-host> [远端项目目录]
# 例:
#   bash sync_to_gpu.sh geyan@gpu01 /workspace/OBWX1
set -euo pipefail

DEST=${1:?用法: bash sync_to_gpu.sh <user@host> [远端项目目录]}
DEST_DIR=${2:-/workspace/OBWX1}
ROOT="$(cd "$(dirname "$0")" && pwd)"

FILES=(
  training/run_v2.py
  training/run_schemes.sh
  training/run_schemes.bat
  training/void_class.py
  training/train_supcon.py
  training/losses.py
  models/void_class_models.py
  scripts/verify_void_class.py
  scripts/verify_supcon_single.py
  scripts/probe_common.py
  scripts/void_similarity_probe_v2.py
  scripts/reval_closed_set.py
  scripts/reval_eval_head.py
  scripts/reval_via_train_path.py
  scripts/attribute_chain.py
  scripts/paired_mcnemar.py
  scripts/aug_view_probe.py
  scripts/gpu_pipeline.sh
  void_class_files.md5
)

echo "=== 1) 远端目录准备 ==="
ssh "$DEST" "mkdir -p '$DEST_DIR/training' '$DEST_DIR/models' '$DEST_DIR/scripts'"

echo "=== 2) 逐文件 scp 覆盖 ==="
for f in "${FILES[@]}"; do
  echo ">>> $f"
  scp "$ROOT/$f" "$DEST:$DEST_DIR/$f"
done

echo "=== 3) 远端 md5 校验（全部 OK 才算同步成功） ==="
ssh "$DEST" "cd '$DEST_DIR' && md5sum -c void_class_files.md5"

echo "=== 4) 清远端 __pycache__（旧字节码会掩盖新源码） ==="
ssh "$DEST" "find '$DEST_DIR' -name __pycache__ -type d -prune -exec rm -rf {} +"

echo
echo "同步完成。远端直接跑（Linux 用 sh 版批处理）:"
echo "  ssh $DEST 'cd $DEST_DIR && CUDA_VISIBLE_DEVICES=4 bash training/run_schemes.sh 80'"
