#!/bin/bash
# 并行生成短肽骨架，充分利用4张GPU（安全版本）
echo "🧬 并行生成抗炎短肽骨架"
echo "GPU设备: 0, 1, 2, 3"
echo "============================================================"

# 创建输出目录
mkdir -p outputs/short_peptides
cd outputs/short_peptides

# 定义所有任务
declare -a TASKS=(
    "0:short_IL23R_5mzv:target/5mzv_IL-23R_comx.pdb:3-3/C145-165/3-3:9"
    "1:medium_IL23R_5mzv:target/5mzv_IL-23R_comx.pdb:5-5/C145-165/5-5:15"
    "2:short_IL23R_AF:target/AF-Q5VWK5-IL23R.pdb:3-3/A210-230/3-3:9"
    "3:medium_IL23R_AF:target/AF-Q5VWK5-IL23R.pdb:5-5/A210-230/5-5:15"
    "0:short_TNFR1_7kp7:target/7kp7_TNFR1_comx.pdb:3-3/A90-110/3-3:9"
    "1:medium_TNFR1_7kp7:target/7kp7_TNFR1_comx.pdb:5-5/A90-110/5-5:15"
    "2:short_TNFR1_AF:target/AF-P19438-TNFAR.pdb:3-3/A120-140/3-3:9"
    "3:medium_TNFR1_AF:target/AF-P19438-TNFAR.pdb:5-5/A120-140/5-5:15"
)

# 启动并行任务
echo "启动8个并行任务..."
PIDS=()

run_rfdiffusion() {
    local gpu=$1
    local prefix=$2
    local target=$3
    local contig=$4
    local binderlen=$5
    local logfile=$6
    
    CUDA_VISIBLE_DEVICES=$gpu python ../../scripts/run_inference.py \
        inference.input_pdb=../../$target \
        contigmap.contigs="[$contig]" \
        inference.num_designs=200 \
        inference.output_prefix=$prefix \
        potentials.guiding_potentials="[\"type:binder_ROG,binderlen:${binderlen},weight:5,min_dist:8\", \"type:interface_ncontacts,binderlen:${binderlen},weight:3,r_0:6,d_0:3\"]" \
        > $logfile 2>&1
}

for task in "${TASKS[@]}"; do
    IFS=':' read -r gpu prefix target contig binderlen <<< "$task"
    
    echo "启动任务: $prefix (GPU:$gpu, 长度:~${binderlen}AA)"
    
    # 后台运行函数
    run_rfdiffusion "$gpu" "$prefix" "$target" "$contig" "$binderlen" "${prefix}.log" &
    PID=$!
    PIDS+=($PID)
    
    echo "  PID: $PID, 日志: ${prefix}.log"
    
    # 避免同时启动过多任务
    sleep 5
done

echo ""
echo "等待所有任务完成..."
echo "您可以用以下命令监控进度:"
echo "  tail -f outputs/short_peptides/*.log"
echo "  watch 'ls -la outputs/short_peptides/*.pdb | wc -l'"

# 等待所有后台任务完成
for i in "${!PIDS[@]}"; do
    PID=${PIDS[$i]}
    task=${TASKS[$i]}
    IFS=':' read -r gpu prefix target contig binderlen <<< "$task"
    
    echo "等待任务: $prefix (PID: $PID)..."
    wait $PID
    status=$?
    
    if [ $status -eq 0 ]; then
        pdb_count=$(ls -1 ${prefix}*.pdb 2>/dev/null | wc -l)
        echo "  ✅ $prefix 完成: 生成 $pdb_count 个结构"
    else
        echo "  ❌ $prefix 失败 (退出码: $status)"
        echo "     检查日志: ${prefix}.log"
        echo "     设置 HYDRA_FULL_ERROR=1 查看完整错误信息"
    fi
done

echo ""
echo "============================================================"
echo "📊 任务统计:"
# 统计结果
total_pdbs=$(ls -1 *.pdb 2>/dev/null | wc -l)
echo "总生成结构: $total_pdbs"
# 按类型统计
short_pdbs=$(ls -1 short_*.pdb 2>/dev/null | wc -l)
medium_pdbs=$(ls -1 medium_*.pdb 2>/dev/null | wc -l)
echo "短肽 (~9AA): $short_pdbs"
echo "中肽 (~15AA): $medium_pdbs"

if [ $total_pdbs -gt 0 ]; then
    echo ""
    echo "🔧 开始后处理..."
    cd ../..
    
    # 解析结构
    echo "解析PDB结构..."
    python helper_scripts/parse_multiple_chains.py \
        --input_path=outputs/short_peptides/ \
        --output_path=outputs/parsed_pdbs_short.jsonl
    
    if [ -f "outputs/parsed_pdbs_short.jsonl" ]; then
        short_count=$(wc -l < outputs/parsed_pdbs_short.jsonl)
        echo "✅ 成功解析 $short_count 个短肽结构"
        echo "📁 输出文件: outputs/parsed_pdbs_short.jsonl"
        
        echo ""
        echo "🧬 下一步: 运行ProteinMPNN序列设计"
        echo "python protein_mpnn_run.py \\"
        echo "  --jsonl_path outputs/parsed_pdbs_short.jsonl \\"
        echo "  --out_folder outputs/proteinmpnn_short/ \\"
        echo "  --num_seq_per_target 20 \\"
        echo "  --sampling_temp \"0.15 0.2 0.25\" \\"
        echo "  --use_soluble_model \\"
        echo "  --save_score 1"
    else
        echo "❌ 结构解析失败"
    fi
else
    echo "❌ 没有生成任何PDB文件"
    echo "请检查日志文件: outputs/short_peptides/*.log"
    echo ""
    echo "🔍 调试建议:"
    echo "1. 检查目标PDB文件是否存在: ls -la ../../target/"
    echo "2. 手动运行单个任务进行调试"
    echo "3. 设置 HYDRA_FULL_ERROR=1 获得完整错误信息"
fi

echo "============================================================"
echo "短肽生成流程完成!"
