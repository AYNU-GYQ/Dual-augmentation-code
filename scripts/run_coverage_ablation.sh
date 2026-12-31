#!/usr/bin/env bash
# scripts/run_coverage_ablation.sh
# ======================================================================
# 负样本类别覆盖量梯度消融（C2 = M1「扩大负样本类别覆盖」的对应实验行）
#
# 用法（仓库根目录、GPU 机上执行，与 gpu_pipeline.sh 同源约定）：
#   bash scripts/run_coverage_ablation.sh build    # 仅建数据根（零训练，几分钟）
#   bash scripts/run_coverage_ablation.sh train    # 训练 4 个覆盖比例（需机时）
#   bash scripts/run_coverage_ablation.sh reval    # 同口径复评（reval_eval_head --scheme 3）
#   bash scripts/run_coverage_ablation.sh all      # build -> train -> reval
#
# 环境变量：
#   EPOCHS=80                 训练轮数
#   PY=python                 Python 解释器
#   MODEL=maxvit_t            主载体骨干（论文主结果单骨干 maxvit_t）
#   BASE_ROOT=./data/obwx_processed   基准已处理数据根（GPU 上的数据副本）
#   OUT_ROOT=output/coverage_ablation 全部新产物落点（不污染主实验结果）
#   COVERAGES=0.25,0.5,0.75,1.0       覆盖比例梯度
#   LINK_MODE=symlink         数据根链接方式（symlink/copy）
#
# 隔离铁律：不动 run_v2.py / void_class.py；所有新产物落在 OUT_ROOT。
# 内部一致性：cov_1.0 行应≈表 3 G1（77.66%）——若偏差大说明数据根构建有问题。
# ======================================================================
set -euo pipefail

EPOCHS=${EPOCHS:-80}
PY=${PY:-python}
MODEL=${MODEL:-maxvit_t}
BASE_ROOT=${BASE_ROOT:-./data/obwx_processed}
OUT_ROOT=${OUT_ROOT:-output/coverage_ablation}
DATA_ROOT="$OUT_ROOT/data"
COVERAGES=${COVERAGES:-0.25,0.5,0.75,1.0}
LINK_MODE=${LINK_MODE:-symlink}

hr() { echo "------------------------------------------------------------"; }
covtag() { echo "$1" | tr -d '.'; }   # 0.25 -> 025

find_ckpt() {
    # $1: tag 片段（如 cov025_sc05）
    ls -t "$OUT_ROOT"/models/best_${MODEL}_*$1*.pth 2>/dev/null | head -1 || true
}

# ======================================================================
stage_build() {
    hr
    echo "阶段 0　建数据根（零训练）"
    hr
    $PY data/void_coverage_ablation.py \
        --base-root "$BASE_ROOT" --out-dir "$DATA_ROOT" \
        --coverages "$COVERAGES" --link-mode "$LINK_MODE" --seed 0
}

# ======================================================================
stage_train() {
    hr
    echo "阶段 1　训练（scheme 3，supcon-weight 0.5，void-neg 1 —— 即 G1 配置但 void 负样本池受控）"
    echo "        runner 版本 2026-11-05-r2（若报错路径里出现『cov_0.25 0.5 0.75 1.0』带空格的整体路径，说明远端是旧版脚本，请重跑 sync_to_gpu.sh）"
    hr
    local cov tag droot
    local -a COV_ARR
    IFS=',' read -ra COV_ARR <<< "$COVERAGES"
    for cov in "${COV_ARR[@]}"; do
        cov="${cov//[[:space:]]/}"
        tag="cov$(covtag "$cov")_sc05"
        droot="$DATA_ROOT/cov_$cov"
        if [[ ! -f "$droot/class_mapping.json" ]]; then
            echo "!! [cov_$cov] 数据根不完整：$droot/class_mapping.json 缺失"
            echo "   先跑: bash scripts/run_coverage_ablation.sh build"
            exit 1
        fi
        echo ">> [cov_$cov] 训练  tag=$tag  data-root=$droot"
        $PY -m training.run_v2 --scheme 3 --model "$MODEL" --epochs "$EPOCHS" \
            --supcon-weight 0.5 --supcon-void-neg 1 \
            --data-root "$droot" \
            --out-dir "$OUT_ROOT" \
            --tag "$tag" \
        || echo "   （cov_$cov 训练失败，见上方报错）"
    done
}

# ======================================================================
stage_reval() {
    hr
    echo "阶段 2　同口径复评（reval_eval_head --scheme 3，eval_only 无关、reordered 头=3447）"
    hr
    # 注意：不要在此处设 IFS=','——否则下面按空格展开 COVERAGES 时不切分，
    # cov 会拿到整串 "0.25 0.5 0.75 1.0"，拼出畸形 tag 导致全部 ckpt 找不到。
    # 与 stage_train 保持一致，改用 read -ra 按逗号切分。
    local cov tag ck
    local -a COV_ARR
    IFS=',' read -ra COV_ARR <<< "$COVERAGES"
    for cov in "${COV_ARR[@]}"; do
        cov="${cov//[[:space:]]/}"
        [[ -z "$cov" ]] && continue
        tag="cov$(covtag "$cov")_sc05"
        ck=$(find_ckpt "$tag")
        if [[ -z "$ck" ]]; then
            echo "!! 跳过 cov_$cov（未找到 ckpt，tag=$tag）"
            continue
        fi
        echo ">> [cov_$cov] 复评  ckpt=$(basename "$ck")"
        $PY scripts/reval_eval_head.py --ckpt "$ck" --model "$MODEL" --scheme 3 \
            --data-root "$DATA_ROOT/cov_$cov" \
            --out "$OUT_ROOT/results" \
            --tag "${MODEL}_cov$(covtag "$cov")_sc05" \
        || echo "   （cov_$cov 复评失败，见上方报错）"
    done
    hr
    echo "复评产物： $OUT_ROOT/results/evalhead_${MODEL}_cov*_sc05.json"
    echo "回填位置：论文新增「覆盖量梯度」对照行（与 G1 的 Δ 即类别覆盖的边际贡献）。"
    echo "判读：若 cov 越低（覆盖类越少）准确率越低 → 支持 M1（类别覆盖本身有增益）；"
    echo "      若各 cov 持平 → 负样本总量而非类别多样性在起作用，需改写 C2 表述。"
}

# ======================================================================
case "${1:-all}" in
    build)  stage_build ;;
    train)  stage_train ;;
    reval)  stage_reval ;;
    all)    stage_build; stage_train; stage_reval ;;
    *)      echo "用法: bash scripts/run_coverage_ablation.sh {build|train|reval|all}"; exit 1 ;;
esac
