#!/bin/bash

# =============================================================================
# ==      最终决战：自动化双靶点抗炎肽发现流程 v2.0 (“联合作战”版)     ==
# =============================================================================
#
# 策略: 1. 整合多个候选池 -> 2. 去重 -> 3. 并行化对接 -> 4. 汇总分析
#
# =============================================================================

# --- [阶段 0] 作战参数配置 ---
echo "🎖️  [阶段 0] 正在加载作战参数..."

# 定义所有需要整合的“候选部队”名单
CANDIDATE_DIR="/mnt/pub/sht/ProteinMPNN/outputs/phase2_alphafold2"
CANDIDATE_FILES=(
    "$CANDIDATE_DIR/conservative_top200_sequences_for_docking.csv"
    "$CANDIDATE_DIR/final_top100_sequences.csv"
    "$CANDIDATE_DIR/final_top200_sequences.csv"
    "$CANDIDATE_DIR/final_top200_sequences_with_dual_targets.csv"
)

# 临时“弹药清单”
RAW_SEQUENCE_LIST="tmp_raw_list.tsv"
FINAL_SEQUENCE_LIST="tmp_final_unique_list.tsv"

# 精确制导目标
IL23R_POCKET="data/IL23R_pocket_final.pdb"
TNFR1_POCKET="data/TNFR1_pocket_final.pdb"

# 最终战果保存位置
OUTPUT_ROOT="results/final_campaign_$(date +%Y%m%d_%H%M%S)"

# 并行计算参数
GPU_COUNT=4
N_SAMPLES=5
echo "GPU 数量: $GPU_COUNT"

# =============================================================================
# --- [阶段 1] 组建联军：整合并去重 ---
echo -e "\n📦  [阶段 1] 正在组建联合作战部队..."

# 清空临时文件，以防上次运行残留
> "$RAW_SEQUENCE_LIST"

# 遍历所有CSV文件，提取Seq_ID和Sequence
for csv_file in "${CANDIDATE_FILES[@]}"; do
    if [ -f "$csv_file" ]; then
        echo "  - 正在从 $csv_file 征召部队..."
        # awk: 跳过表头, 提取第2和第3列 (Seq_ID, Sequence)
        awk -F, 'NR>1 {print $2"\t"$3}' "$csv_file" >> "$RAW_SEQUENCE_LIST"
    else
        echo "  - ⚠️ 警告: 找不到文件 $csv_file，已跳过。"
    fi
done

# 使用 awk 进行强大的去重操作
# !seen[$2]++ 的意思是：如果第2列(序列)是第一次出现，则条件为真，打印该行
awk -F'\t' '!seen[$2]++' "$RAW_SEQUENCE_LIST" > "$FINAL_SEQUENCE_LIST"

CANDIDATE_COUNT=$(wc -l < "$FINAL_SEQUENCE_LIST")
if [ "$CANDIDATE_COUNT" -eq 0 ]; then
    echo "❌ 致命错误: 最终弹药清单为空！"
    exit 1
fi
echo "✅  联合作战部队组建完毕！最终名单 '$FINAL_SEQUENCE_LIST' 包含 $CANDIDATE_COUNT 名独特的精英候选者。"

# =============================================================================
# --- [阶段 2] 并行化总攻 (稳健版) ---
echo -e "\n🚀  [阶段 2] 发动总攻！"
mkdir -p "$OUTPUT_ROOT/IL23R_results"
mkdir -p "$OUTPUT_ROOT/TNFR1_results"

process_one_peptide() {
    local seq_id=$1
    local sequence=$2
    local gpu_id=$3
    local task_num=$4
    local total_tasks=$5
    
    echo "--- [任务 $task_num/$total_tasks | GPU $gpu_id] --- 开始处理序列: $seq_id ---"

    # 任务 1: 对接 IL-23R
    local il23r_out_dir="$OUTPUT_ROOT/IL23R_results/$seq_id"
    echo "  [任务 $task_num | GPU $gpu_id] -> 对接 IL-23R..."
    CUDA_VISIBLE_DEVICES=$gpu_id python inference.py \
        --config default_inference_args.yaml \
        --complex_name "${seq_id}_vs_IL23R" \
        --protein_description "$IL23R_POCKET" \
        --peptide_description "$sequence" \
        --output_dir "$il23r_out_dir" \
        --model_dir train_models/CGTensorProductEquivariantModel \
        --ckpt rapidock_local.pt \
        --scoring_function ref2015 \
        --N $N_SAMPLES > "${il23r_out_dir}.log" 2>&1

    # 任务 2: 对接 TNFR1
    local tnfr1_out_dir="$OUTPUT_ROOT/TNFR1_results/$seq_id"
    echo "  [任务 $task_num | GPU $gpu_id] -> 对接 TNFR1..."
    CUDA_VISIBLE_DEVICES=$gpu_id python inference.py \
        --config default_inference_args.yaml \
        --complex_name "${seq_id}_vs_TNFR1" \
        --protein_description "$TNFR1_POCKET" \
        --peptide_description "$sequence" \
        --output_dir "$tnfr1_out_dir" \
        --model_dir train_models/CGTensorProductEquivariantModel \
        --ckpt rapidock_local.pt \
        --scoring_function ref2015 \
        --N $N_SAMPLES > "${tnfr1_out_dir}.log" 2>&1
    
    echo "--- [任务 $task_num/$total_tasks | GPU $gpu_id] --- ✅ 完成序列: $seq_id ---"
}

job_count=0
while IFS=$'\t' read -r seq_id sequence || [[ -n "$seq_id" ]]; do
    gpu_to_use=$(($job_count % $GPU_COUNT))
    job_count=$(($job_count + 1))
    
    # 在后台启动任务，并传递任务编号
    process_one_peptide "$seq_id" "$sequence" "$gpu_to_use" "$job_count" "$CANDIDATE_COUNT" &
    
    if [ $(jobs -r -p | wc -l) -ge $GPU_COUNT ]; then
        wait -n
    fi
done < "$FINAL_SEQUENCE_LIST"

echo "⏳ 等待所有对接任务最终完成..."
wait
echo "✅  所有对接任务已完成。"

# =============================================================================
# --- [阶段 3] 战果分析 ---
echo -e "\n📊  [阶段 3] 正在汇总战报，筛选王牌特工..."

SUMMARY_FILE="$OUTPUT_ROOT/final_summary_report.csv"
echo "Seq_ID,Best_Score_IL23R,Best_Score_TNFR1" > "$SUMMARY_FILE"

while IFS=$'\t' read -r seq_id sequence || [[ -n "$seq_id" ]]; do
    score_file_il23r="$OUTPUT_ROOT/IL23R_results/$seq_id/${seq_id}_vs_IL23R/ref2015_score.csv"
    score_il23r=$(awk -F, 'NR>1 {print $2; exit}' "$score_file_il23r" 2>/dev/null) || score_il23r="N/A"

    score_file_tnfr1="$OUTPUT_ROOT/TNFR1_results/$seq_id/${seq_id}_vs_TNFR1/ref2015_score.csv"
    score_tnfr1=$(awk -F, 'NR>1 {print $2; exit}' "$score_file_tnfr1" 2>/dev/null) || score_tnfr1="N/A"

    echo "$seq_id,$score_il23r,$score_tnfr1" >> "$SUMMARY_FILE"
done < "$FINAL_SEQUENCE_LIST"

echo "✅  最终战报 '$SUMMARY_FILE' 已生成！"

echo -e "\n👑  王牌候选人推荐 (两个分数都低于+500的精英):"
echo "--------------------------------------------------------"
(head -n 1 "$SUMMARY_FILE" && awk -F, 'NR>1 && $2 != "N/A" && $3 != "N/A" && $2 < 500 && $3 < 500' "$SUMMARY_FILE" | sort -t, -k2,2n -k3,3n)
echo "--------------------------------------------------------"
echo "请重点关注以上列表中的序列！"

# =============================================================================
echo -e "\n🎉🎉🎉  最终决战胜利完成！  🎉🎉🎉\n"
# =============================================================================
