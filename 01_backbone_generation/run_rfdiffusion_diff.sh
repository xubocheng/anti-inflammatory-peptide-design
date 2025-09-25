#!/bin/bash
#
# 阶段 1: 使用 RFdiffusion 并行生成肽骨架
#
# 这个脚本会针对项目输入中的所有四个靶点PDB文件，
# 并行运行 RFdiffusion 的 Binder Design 模式。
#
# 前提:
# 1. 脚本在 '01_backbone_generation' 目录下执行。
# 2. RFdiffusion 的模型已按 README 说明下载并放置好。
# 3. 靶点 PDB 文件位于 '00_project_inputs/targets/' 目录。
#
# 注意: 此过程需要大量 GPU 资源，并且耗时较长。
#

echo "🧬 [Phase 1] Starting backbone generation with RFdiffusion..."

# --- 配置区 ---
# 使用相对路径定位项目根目录和工具目录
PROJECT_ROOT=$(cd "$(dirname "$0")/.." && pwd)
RFDIFFUSION_SCRIPT="${PROJECT_ROOT}/tools/RFdiffusion/scripts/run_inference.py"
TARGETS_DIR="${PROJECT_ROOT}/00_project_inputs/targets"
OUTPUT_DIR="./results"

# 确保输出目录存在
mkdir -p ${OUTPUT_DIR}

echo "Project Root: ${PROJECT_ROOT}"
echo "RFdiffusion Script: ${RFDIFFUSION_SCRIPT}"
echo "Output will be saved to: ${OUTPUT_DIR}"
echo "----------------------------------------------------------"

# --- 并行任务启动区 ---

# 任务 1: 针对 5mzv_IL-23R_comx.pdb
echo "🚀 Launching job for 5mzv_IL-23R_comx..."
python ${RFDIFFUSION_SCRIPT} \
  inference.input_pdb=${TARGETS_DIR}/5mzv_IL-23R_comx.pdb \
  'contigmap.contigs=[10-10/C145-165/10-10]' \
  inference.num_designs=1000 \
  inference.output_prefix=${OUTPUT_DIR}/binder_5mzv_IL_23R_comx \
  "potentials.guiding_potentials=[\"type:binder_ROG,binderlen:20,weight:5,min_dist:10\", \"type:interface_ncontacts,binderlen:20,weight:2,r_0:8,d_0:4\"]" &

# 任务 2: 针对 7kp7_TNFR1_comx.pdb
echo "🚀 Launching job for 7kp7_TNFR1_comx..."
python ${RFDIFFUSION_SCRIPT} \
  inference.input_pdb=${TARGETS_DIR}/7kp7_TNFR1_comx.pdb \
  'contigmap.contigs=[10-10/A90-110/10-10]' \
  inference.num_designs=1000 \
  inference.output_prefix=${OUTPUT_DIR}/binder_7kp7_TNFR1_comx \
  "potentials.guiding_potentials=[\"type:binder_ROG,binderlen:20,weight:5,min_dist:10\", \"type:interface_ncontacts,binderlen:20,weight:2,r_0:8,d_0:4\"]" &

# 任务 3: 针对 AF-P19438-TNFAR.pdb (AlphaFold 预测的 TNFR1)
echo "🚀 Launching job for AF-P19438-TNFAR..."
python ${RFDIFFUSION_SCRIPT} \
  inference.input_pdb=${TARGETS_DIR}/AF-P19438-TNFAR.pdb \
  'contigmap.contigs=[10-10/A120-140/10-10]' \
  inference.num_designs=1000 \
  inference.output_prefix=${OUTPUT_DIR}/binder_AF_P19438_TNFAR \
  "potentials.guiding_potentials=[\"type:binder_ROG,binderlen:20,weight:5,min_dist:10\", \"type:interface_ncontacts,binderlen:20,weight:2,r_0:8,d_0:4\"]" &

# 任务 4: 针对 AF-Q5VWK5-IL23R.pdb (AlphaFold 预测的 IL23R)
echo "🚀 Launching job for AF-Q5VWK5-IL23R..."
python ${RFDIFFUSION_SCRIPT} \
  inference.input_pdb=${TARGETS_DIR}/AF-Q5VWK5-IL23R.pdb \
  'contigmap.contigs=[10-10/A210-230/10-10]' \
  inference.num_designs=1000 \
  inference.output_prefix=${OUTPUT_DIR}/binder_AF_Q5VWK5_IL23R \
  "potentials.guiding_potentials=[\"type:binder_ROG,binderlen:20,weight:5,min_dist:10\", \"type:interface_ncontacts,binderlen:20,weight:2,r_0:8,d_0:4\"]" &

# --- 等待所有后台任务完成 ---
echo "----------------------------------------------------------"
echo "⏳ All RFdiffusion jobs have been launched in the background."
echo "Waiting for all processes to complete. This may take several hours..."
wait
echo "✅ All RFdiffusion backbone generation tasks are complete."
