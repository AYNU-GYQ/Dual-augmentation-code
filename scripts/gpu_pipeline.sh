#!/usr/bin/env bash
# scripts/gpu_pipeline.sh
# ======================================================================
# 论文实验的一键执行流程（Linux GPU 版）
#
# 设计原则：**先跑零训练成本的探针，再排训练机时**。
#   阶段 0（probe）与阶段 1（verify）都只需几分钟，却分别决定
#   §4.12 贡献 C2 的表述口径与表 3 的绝对值口径（74 系 vs 90 系），
#   因此务必先于任何训练执行。
#
# 用法（项目根目录执行）:
#   bash scripts/gpu_pipeline.sh probe     # 阶段 0：零训练探针（几分钟）
#   bash scripts/gpu_pipeline.sh verify    # 阶段 1：确认性复评 + B 行（几分钟，最优先）
#   bash scripts/gpu_pipeline.sh train     # 阶段 2：D / E / F 等训练（需机时）
#   bash scripts/gpu_pipeline.sh attrib    # 阶段 3：表 3 归因链拆解（秒级）
#   bash scripts/gpu_pipeline.sh status    # 盘点已有产物与待回填项
#   bash scripts/gpu_pipeline.sh all       # probe -> verify -> train -> attrib -> status
#
# 环境变量:
#   EPOCHS=80                 训练轮数
#   PY=python                 Python 解释器
#   MODEL=maxvit_t            主载体骨干（论文主结果为单骨干 maxvit_t）
#   TAG_SUFFIX=               tag 后缀；为空时与 10.24 批命名一致（s0_base 等）
#   CUDA_VISIBLE_DEVICES=0    GPU 选择（沿用外部环境变量）
#
# 注意：checkpoint 命名由 training/train.py:get_safe_name 决定，
#   model_name = f"{model}[{tag}]" -> 非字母数字全部替换为 "_"
#   例：maxvit_t + s0_base -> best_maxvit_t_s0_base_.pth（末尾多一个下划线）
#   本脚本用 glob `best_<model>_*<tag>*.pth` 自动定位，避免手写下划线出错，
#   也避免误匹配到另一个骨干的同名 tag ckpt。
# ======================================================================
set -euo pipefail

EPOCHS=${EPOCHS:-80}
PY=${PY:-python}
MODEL=${MODEL:-maxvit_t}
SUF=${TAG_SUFFIX:-}
STAGE=${1:-all}

OUT="output/void_class_results"
MODELS="$OUT/models"
PROBES="output/void_class_results/probe"

mkdir -p "$PROBES"

find_ckpt() {
    # $1: tag 片段（如 s0_base）
    # 带骨干前缀，避免 maxvit_t / fusion 同名 tag 互相串台
    local f
    f=$(ls -t "$MODELS"/best_${MODEL}_*$1*.pth 2>/dev/null | head -1 || true)
    echo "$f"
}

hr() { echo "------------------------------------------------------------"; }

# ======================================================================
stage_probe() {
    hr
    echo "阶段 0　零训练成本探针"
    hr

    # --- (1) 表 9 / 表 10：void 类形近性四路检验（决定 C2 表述口径）---
    local CKPT
    CKPT=$(find_ckpt "s0_base${SUF}")
    if [[ -z "$CKPT" ]]; then
        echo "!! 未找到基线 checkpoint（best_${MODEL}_*s0_base${SUF}*.pth）"
        echo "!! 表 9/表 10 需要一个已训好的 6650 类权重。请二选一："
        echo "     a) 若 10.7/10.24 的历史权重在别的目录，设 CKPT_OVERRIDE=/path/to/best.pth"
        echo "     b) 先跑阶段 2 的 A 行： bash scripts/gpu_pipeline.sh train"
        if [[ -n "${CKPT_OVERRIDE:-}" ]]; then
            CKPT="$CKPT_OVERRIDE"
            echo ">> 使用 CKPT_OVERRIDE=$CKPT"
        else
            echo ">> 跳过 (1)"
            CKPT=""
        fi
    fi

    if [[ -n "$CKPT" ]]; then
        echo ">> [1/3] void 形近性四路检验  ckpt=$(basename "$CKPT")"
        $PY scripts/void_similarity_probe_v2.py \
            --ckpt "$CKPT" --model "$MODEL" --scheme 0 \
            --max-ref 8 --knn 10 --tag "s0_base${SUF}" \
            --out "$PROBES/void_sim_v2_${MODEL}_s0_base${SUF}.json" \
        || echo "   （失败，见上方报错；表 9/表 10 保持【待回填】）"

        echo ">> [2/3] 逐类训练图像数导出（表 6 分层用）"
        $PY scripts/reval_closed_set.py \
            --ckpt "$CKPT" --model "$MODEL" --tag "reval_${MODEL}_s0_base${SUF}" \
            --tta 0 \
        || echo "   （失败；表 6 保持【待回填】）"
    fi

    echo ">> [3/3] 双增广视图相似度（表 11 的相似度列，无需 ckpt 也可跑）"
    $PY scripts/aug_view_probe.py \
        --alphas 0.25,0.5,1.0,1.5 --n 400 \
        ${CKPT:+--ckpt "$CKPT"} --model "$MODEL" \
    || echo "   （失败；表 11 相似度列保持【待回填】）"

    hr
    echo "阶段 0 完成。产物目录：$PROBES"
    echo "表 9/表 10 读法：T2 lift>1 且 T3 断点跳跃 -> 情形一；"
    echo "                T2 lift>1 但连续        -> 情形二；"
    echo "                T2 lift≈1               -> 情形三（见 §4.12）。"
}

# ======================================================================
stage_verify() {
    hr
    echo "阶段 1　确认性复评（决定表 3 用 74 系还是 90 系）"
    hr
    echo "同一份 A 行 checkpoint，两条评测路径此前给出相差约 16pp 的结果："
    echo "  训练记录路径（training/train.py 测试段，TTA 9 视图）  = 74.34%"
    echo "  独立复评路径（scripts/reval_closed_set.py，CPU 单视图）= 90.56%"
    echo "此前只在本地 CPU 上跑过后者。本阶段在 GPU 机上用与训练相同的数据副本"
    echo "把两条路径各跑一遍，从而判定差异来自「机器/数据副本」还是「评测代码」。"
    hr

    local CKPT
    CKPT=$(find_ckpt "s0_base${SUF}")
    if [[ -z "$CKPT" && -n "${CKPT_OVERRIDE:-}" ]]; then CKPT="$CKPT_OVERRIDE"; fi
    if [[ -z "$CKPT" ]]; then
        echo "!! 未找到 A 行 checkpoint，无法做确认性复评。"
        echo "!! 请先跑 train，或设 CKPT_OVERRIDE=/path/to/best_maxvit_t_s0_base_.pth"
        return 1
    fi
    echo ">> ckpt = $CKPT"

    echo ">> [1/4] 独立复评路径 · TTA 9 视图（与训练记录同 TTA 设置）"
    $PY scripts/reval_closed_set.py \
        --ckpt "$CKPT" --model "$MODEL" \
        --tag "reval_${MODEL}_s0_base${SUF}_tta1" --tta 1 \
    || echo "   （失败）"

    echo ">> [2/4] 独立复评路径 · 单视图（本地复评用的是这一档）"
    $PY scripts/reval_closed_set.py \
        --ckpt "$CKPT" --model "$MODEL" \
        --tag "reval_${MODEL}_s0_base${SUF}_tta0" --tta 0 \
    || echo "   （失败）"

    echo ">> [3/4] 训练侧路径复现（TTA 9 视图 + prior_bias，复刻 train.py 测试段）"
    $PY scripts/reval_via_train_path.py \
        --ckpt "$CKPT" --model "$MODEL" --scheme 0 \
        --tag "reval_${MODEL}_s0_base${SUF}_trainpath" --tta 1 --prior-bias 1 \
    || echo "   （失败）"

    echo ">> [4/4] 两条路径逐样本比对（TTA 一致的一对）"
    $PY scripts/reval_via_train_path.py \
        --tag "reval_${MODEL}_s0_base${SUF}_trainpath" \
        --compare-only "closed_set_reval_${MODEL}_s0_base${SUF}_tta1.json" \
    || echo "   （失败；可用 --compare 重跑一次以得到比对）"

    hr
    echo "判读（四个数字摆在一起即可判定）："
    echo "  · 训练侧路径 ≈ 74 且独立复评 ≈ 90  -> 差异在**评测代码路径**，"
    echo "    且两路径在同一台机上复现；用 [4/4] 的逐样本一致率定位到具体样本，"
    echo "    再逐层关闭 TTA / prior_bias / AMP 二分查找。表 3 暂用训练记录口径。"
    echo "  · 两条路径都 ≈ 90  -> 训练期的 74 源于当时的**数据副本或权重状态**，"
    echo "    表 3 改用独立复评口径（90 系），并在 §4.x 说明该次确认性复评。"
    echo "  · 两条路径都 ≈ 74  -> 本地复评脚本有问题（数据根 / 归一化 / 标签空间），"
    echo "    表 3 沿用训练记录口径（74 系），复评脚本须修复后再用于表 6/表 9。"
    hr
    echo "B 行数字来源：[1/4] 或 [2/4] 的 closed_set_accuracy；"
    echo "A 行开放集数字来源：同一份 JSON 的 open_set_accuracy。"
}

# ======================================================================
stage_train() {
    hr
    echo "阶段 2　训练（主载体单骨干 $MODEL，epochs=$EPOCHS，tag 后缀='$SUF'）"
    hr
    echo "按论证强度排序；机时不足时按此顺序截断即可。"
    echo "A/G1/G2/C/C' 五行 10.24 批已有，本阶段重点是 D / E / F 三行。"

    # A 行：开放集 CE 基线（若已有 10.7/10.24 权重可跳过，但建议同脚本重跑以保证自洽）
    echo ">> [A] 开放集 CE 基线"
    $PY -m training.run_v2 --scheme 0 --model "$MODEL" --epochs "$EPOCHS" --tag "s0_base${SUF}"

    # G1 行：本文方法（双增广 SupCon + void 负样本池，μ=0.5）
    echo ">> [G1] 本文方法 μ=0.5"
    $PY -m training.run_v2 --scheme 3 --model "$MODEL" --epochs "$EPOCHS" \
        --supcon-weight 0.5 --tag "s3_sc05${SUF}"

    # G2 行：μ=0.1（表 5 超参敏感性）
    echo ">> [G2] 本文方法 μ=0.1"
    $PY -m training.run_v2 --scheme 3 --model "$MODEL" --epochs "$EPOCHS" \
        --supcon-weight 0.1 --tag "s3_sc01${SUF}"

    # D 行：删类基线 —— 回答「保留数据 vs 丢弃数据」
    echo ">> [D] 删类基线（丢弃 3,203 个 void 类及 48,045 张图）"
    $PY -m training.run_v2 --scheme 4 --model "$MODEL" --epochs "$EPOCHS" --tag "s4_prune${SUF}"

    # F 行：无 void 负样本 —— 隔离 Δ_void
    echo ">> [F] 双增广 SupCon，负样本池不含 void 类"
    $PY -m training.run_v2 --scheme 3 --model "$MODEL" --epochs "$EPOCHS" \
        --supcon-weight 0.5 --supcon-void-neg 0 --tag "s3_f_novoid${SUF}"

    # E 行：原版 SupCon —— 实证 §3.2 的失效论断
    echo ">> [E] 原版 SupCon（批次内同类共现）"
    $PY -m training.run_v2 --scheme 3 --model "$MODEL" --epochs "$EPOCHS" \
        --supcon-weight 0.5 --supcon-pos label --tag "s3_e_inbatch${SUF}"

    # C / C' 行：类权 CE
    echo ">> [C/C'] 类权 CE λ=0.3 / 0.1"
    $PY -m training.run_v2 --scheme 2 --model "$MODEL" --epochs "$EPOCHS" \
        --void-weight 0.3 --tag "s2_w03${SUF}"
    $PY -m training.run_v2 --scheme 2 --model "$MODEL" --epochs "$EPOCHS" \
        --void-weight 0.1 --tag "s2_w01${SUF}"

    hr
    echo "训练完成。接下来必须做**同口径复评**（否则 D/E/F 的记录数字不能与 A/B 相减）："
    echo "   bash scripts/gpu_pipeline.sh reval"
    echo "双骨干对照（表 4）如需执行： MODEL=fusion bash scripts/gpu_pipeline.sh train"
}

# ======================================================================
stage_reval() {
    hr
    echo "阶段 2b　同口径复评（把 D / E / F 的记录数字换成可与 A/B 相减的口径）"
    hr

    for spec in "4:s4_prune" "3:s3_f_novoid" "3:s3_e_inbatch" "3:s3_sc05" "3:s3_sc01"; do
        local sc="${spec%%:*}" tag="${spec##*:}"
        local ck
        ck=$(find_ckpt "${tag}${SUF}")
        if [[ -z "$ck" ]]; then
            echo "!! 跳过 ${tag}（未找到 ckpt）"
            continue
        fi
        echo ">> [${tag}] scheme=${sc}  ckpt=$(basename "$ck")"
        $PY scripts/reval_eval_head.py \
            --ckpt "$ck" --model "$MODEL" --scheme "$sc" \
            --tag "${MODEL}_${tag}${SUF}" \
        || echo "   （失败）"
    done

    # A / C / C' 走 full 空间闭集复评
    for tag in s0_base s2_w03 s2_w01; do
        local ck
        ck=$(find_ckpt "${tag}${SUF}")
        if [[ -z "$ck" ]]; then
            echo "!! 跳过 ${tag}（未找到 ckpt）"
            continue
        fi
        echo ">> [${tag}] full 空间双口径复评"
        $PY scripts/reval_closed_set.py \
            --ckpt "$ck" --model "$MODEL" --tag "reval_${MODEL}_${tag}${SUF}" --tta 0 \
        || echo "   （失败）"
    done

    hr
    echo "复评完成。产物在 $PROBES，接下来跑归因： bash scripts/gpu_pipeline.sh attrib"
}

# ======================================================================
stage_attrib() {
    hr
    echo "阶段 3　表 3 归因链拆解"
    hr

    $PY scripts/attribute_chain.py \
        --probe-dir "$PROBES" --tag "${MODEL}${SUF}" \
        --items \
            "A=closed_set_reval_${MODEL}_s0_base${SUF}_tta1.json" \
            "B=closed_set_reval_${MODEL}_s0_base${SUF}_tta1.json" \
            "D=evalhead_${MODEL}_s4_prune${SUF}.json" \
            "F=evalhead_${MODEL}_s3_f_novoid${SUF}.json" \
            "G1=evalhead_${MODEL}_s3_sc05${SUF}.json" \
            "E=evalhead_${MODEL}_s3_e_inbatch${SUF}.json" \
    || echo "   （缺行时会给出预览；补齐后重跑即可）"

    echo
    echo "配对显著性（同口径内，Holm–Bonferroni 校正）："
    echo "  --pairs 放 full 空间（6,650）的复评结果，--heads 放 3,447 空间的结果；"
    echo "  reordered 与 eval_only 两种空间对可评测类的下标完全一致，故 D/F 可直接配对。"
    $PY scripts/paired_mcnemar.py \
        --probe-dir "$PROBES" --tag "final_${MODEL}${SUF}" \
        --pairs "A=closed_set_reval_${MODEL}_s0_base${SUF}_tta1.json" \
        --heads "G1=evalhead_${MODEL}_s3_sc05${SUF}.json" \
                "D=evalhead_${MODEL}_s4_prune${SUF}.json" \
                "F=evalhead_${MODEL}_s3_f_novoid${SUF}.json" \
                "E=evalhead_${MODEL}_s3_e_inbatch${SUF}.json" \
        --comparisons "A:G1,D:G1,F:G1,E:G1" \
    || echo "   （失败；表 9 保持【待回填】）"
}

# ======================================================================
stage_status() {
    hr
    echo "已有产物盘点"
    hr
    echo "== checkpoints =="
    ls -lt "$MODELS"/*.pth 2>/dev/null | head -20 || echo "  （无）"
    echo
    echo "== 训练结果 JSON =="
    ls -lt "$OUT"/results/result_*.json 2>/dev/null | head -20 || echo "  （无）"
    echo
    echo "== 探针 / 复评输出 =="
    ls -lt "$PROBES"/*.json 2>/dev/null | head -30 || echo "  （无）"
    echo
    echo "== 回填对照：结果文件 -> 论文位置 =="
    echo "  result_${MODEL}_s0_base${SUF}_s42.json        -> 表 3 的 A 行（记录口径）"
    echo "  closed_set_reval_${MODEL}_s0_base${SUF}.json  -> 表 3 的 A_open / B_closed + 表 6"
    echo "  trainpath_reval_${MODEL}_s0_base${SUF}_trainpath.json -> 确认性复评（训练侧路径）"
    echo "  closed_set_reval_${MODEL}_s0_base${SUF}_tta1.json    -> 表 3 的 A_open / B_closed（主口径）"
    echo "  evalhead_${MODEL}_s3_sc05${SUF}.json          -> 表 3 的 G1 行（复评口径）"
    echo "  evalhead_${MODEL}_s4_prune${SUF}.json         -> 表 3 的 D 行"
    echo "  evalhead_${MODEL}_s3_f_novoid${SUF}.json      -> 表 3 的 F 行（Δ_void = G1 − F）"
    echo "  evalhead_${MODEL}_s3_e_inbatch${SUF}.json     -> 表 3 的 E 行（含 pos_rate）"
    echo "  attribute_chain_${MODEL}${SUF}.json           -> 表 3 归因小节四段 Δ"
    echo "  void_sim_v2_${MODEL}_s0_base${SUF}.json       -> 表 10 / 表 11"
    echo "  aug_view_*.json                        -> 表 12（增广强度）"
}

# ======================================================================
case "$STAGE" in
    probe)   stage_probe ;;
    verify)  stage_verify ;;
    train)   stage_train ;;
    reval)   stage_reval ;;
    attrib)  stage_attrib ;;
    status)  stage_status ;;
    all)     stage_probe; stage_verify; stage_train; stage_reval; stage_attrib; stage_status ;;
    *)       echo "用法: bash scripts/gpu_pipeline.sh {probe|verify|train|reval|attrib|status|all}"; exit 1 ;;
esac
