# 计算驱动的双靶点抗炎肽设计项目

本项目旨在通过一个多阶段、AI驱动的计算流程，设计并筛选能够同时与 **IL-23受体 (IL-23R)** 和 **肿瘤坏死因子受体1 (TNFR1)** 结合的创新抗炎肽。

## 项目总览与技术流程

我们采用了一个从头设计的策略，该策略始于靶点分析，通过深度学习模型生成全新的肽骨架和序列，经过多轮严格的计算筛选和验证，最终产出一批具有高潜力用于分子动力学模拟和实验验证的候选肽。

```mermaid
flowchart TD
    %% 阶段一：准备与生成
    subgraph A ["阶段一：靶点分析与AI生成"]
        A1[靶点结构准备<br/>IL-23R + TNFR1<br/>PDB + AlphaFold结构] --> A2[热点区域定义<br/>关键结合位点分析]
        A2 --> A3[RFdiffusion骨架生成<br/>Binder + Motif双模式<br/>6000+全新骨架结构]
        A3 --> A4[ProteinMPNN序列设计<br/>抗炎偏置优化<br/>多温度采样策略]
    end

    %% 阶段二：筛选与评估  
    subgraph B ["阶段二：多级质控与筛选"]
        B1[结构质控与去冗余<br/>QC检查 + Foldseek聚类<br/>~2000高质量候选] --> B2[AlphaFold2结构预测<br/>独立折叠能力验证]
        B2 --> B3[Phase 1综合评分<br/>四维度加权筛选<br/>Top 500候选]
        B3 --> B4[Phase 2双靶点评估<br/>结构整合 + 特异性分析<br/>Top 200精选]
    end

    %% 阶段三：最终验证
    subgraph C ["阶段三：分子对接与交付"]
        C1[RAPiDock局部对接<br/>双靶点口袋精准对接<br/>多GPU并行计算] --> C2[综合排名与筛选<br/>结合亲和力 + 综合评分<br/>结构质量验证]
        C2 --> C3[Top 50抗炎肽候选<br/>用于MD模拟验证]
    end

    %% 连接各阶段
    A4 --> B1
    B4 --> C1

    %% 样式定义
    classDef stageBox fill:#f8f9fa,stroke:#495057,stroke-width:2px
    classDef phase1 fill:#e3f2fd,stroke:#1976d2,stroke-width:2px
    classDef phase2 fill:#e8f5e8,stroke:#388e3c,stroke-width:2px  
    classDef phase3 fill:#fff3e0,stroke:#f57c00,stroke-width:2px
    classDef final fill:#ffcdd2,stroke:#c62828,stroke-width:4px,font-weight:bold
    
    class A stageBox
    class B stageBox
    class C stageBox
    class A1,A2,A3,A4 phase1
    class B1,B2,B3,B4 phase2
    class C1,C2 phase3
    class C3 final
```

## 项目结构

本项目采用自包含的结构，将所有核心工具、脚本、配置和数据整合在一起，以确保最佳的可移植性和可复现性。

```
Anti_Inflammatory_Peptide_Project/
├── README.md                 # 本文件：项目总览、依赖与操作指南
│
├── tools/                    # 存放所有核心工具
│   ├── RFdiffusion/
│   ├── ProteinMPNN/
│   └── RAPiDock/
│
├── 00_project_inputs/        # 存放项目的所有初始输入
│   └── targets/              # 靶点PDB文件
│
├── 01_backbone_generation/   # 阶段一：使用RFdiffusion生成骨架
│   ├── run_rfdiffusion.sh
│   └── results/              # 存放生成的PDB骨架
│
├── 02_sequence_design/       # 阶段二：QC、聚类和序列设计
│   ├── run_qc_cluster_mpnn.sh  # 总控脚本(待填充逻辑)
│   ├── config/                 # ProteinMPNN配置文件
│   └── results/                # 存放QC、聚类和序列设计结果
│
├── 03_candidate_filtering/   # 阶段三：多轮候选序列筛选
│   ├── run_phase1_filter.py
│   ├── run_phase2_filter.py
│   └── results/                # 存放各阶段筛选出的候选序列
│
├── 04_structure_validation/  # 阶段四：AlphaFold2结构预测
│   ├── run_colabfold.sh
│   └── results/              # 存放预测的PDB结构
│
├── 05_docking_and_selection/ # 阶段五：分子对接与最终选择
│   ├── 1_prepare_pockets.py
│   ├── 2_run_docking_campaign.sh
│   ├── config/               # RAPiDock配置文件
│   └── results/              # 存放最终对接结果
│
└── notebooks/                # Jupyter Notebooks用于数据分析和可视化
    └── analyze_docking_results.ipynb
```

## 安装与配置

在运行本项目之前，除了配置好基本的 `conda` 环境外，还需要手动下载核心工具所需的预训练模型。

### 1. 下载 RFdiffusion 模型

RFdiffusion 需要一系列模型文件才能运行。请执行以下命令，将它们下载到正确的位置。

```bash
# 进入项目内的 RFdiffusion 工具目录
cd tools/RFdiffusion/

# 创建 models 目录并进入
mkdir models && cd models

# 下载所有必需的模型文件
wget http://files.ipd.uw.edu/pub/RFdiffusion/6f5902ac237024bdd0c176cb93063dc4/Base_ckpt.pt
wget http://files.ipd.uw.edu/pub/RFdiffusion/e29311f6f1bf1af907f9ef9f44b8328b/Complex_base_ckpt.pt
wget http://files.ipd.uw.edu/pub/RFdiffusion/60f09a193fb5e5ccdc4980417708dbab/Complex_Fold_base_ckpt.pt
wget http://files.ipd.uw.edu/pub/RFdiffusion/74f51cfb8b440f50d70878e05361d8f0/InpaintSeq_ckpt.pt
wget http://files.ipd.uw.edu/pub/RFdiffusion/76d00716416567174cdb7ca96e208296/InpaintSeq_Fold_ckpt.pt
wget http://files.ipd.uw.edu/pub/RFdiffusion/5532d2e1f3a4738decd58b19d633b3c3/ActiveSite_ckpt.pt
wget http://files.ipd.uw.edu/pub/RFdiffusion/12fc204edeae5b57713c5ad7dcb97d39/Base_epoch8_ckpt.pt

# 下载可选模型
wget http://files.ipd.uw.edu/pub/RFdiffusion/f572d396fae9206628714fb2ce00f72e/Complex_beta_ckpt.pt
wget http://files.ipd.uw.edu/pub/RFdiffusion/1befcb9b28e2f778f53d47f18b7597fa/RF_structure_prediction_weights.pt

# 返回项目根目录
cd ../../..
```

### 2. 下载 RAPiDock 模型

RAPiDock 提供了用于局部对接和全局对接的两个模型文件。

1.  **访问 RAPiDock 的 GitHub 页面**：[https://github.com/huifengzhao/RAPiDock](https://github.com/huifengzhao/RAPiDock)
2.  在页面中找到并下载以下两个文件：
    *   `rapidock_local.pt` (本项目主要使用此模型)
    *   `rapidock_global.pt`
3.  **创建目标目录并移动文件**。在您的 `Anti_Inflammatory_Peptide_Project` 根目录下，执行以下命令：

    ```bash
    # 创建 RAPiDock 存放模型的特定子目录
    mkdir -p ./tools/RAPiDock/train_models/CGTensorProductEquivariantModel
    
    # 假设您已将下载的文件放到了 ~/Downloads 目录
    # 将模型文件移动到刚刚创建的目录中
    mv ~/Downloads/rapidock_local.pt ./tools/RAPiDock/train_models/CGTensorProductEquivariantModel/
    mv ~/Downloads/rapidock_global.pt ./tools/RAPiDock/train_models/CGTensorProductEquivariantModel/
    ```
    
    请确保最终文件路径为 `tools/RAPiDock/train_models/CGTensorProductEquivariantModel/rapidock_local.pt`。

## 操作指南

请按顺序执行以下各个阶段的脚本。建议在每个阶段完成后检查 `results` 目录中的输出，确保一切正常。

### 阶段一：骨架生成
此阶段使用 RFdiffusion 生成肽骨架。
```bash
cd 01_backbone_generation/
bash run_rfdiffusion.sh
```

### 阶段二：序列设计
此阶段对生成的骨架进行质控、聚类，并使用 ProteinMPNN 设计序列。
```bash
# 注意：您需要将项目中的多个脚本逻辑整合到 run_qc_cluster_mpnn.sh 中
cd 02_sequence_design/
bash run_qc_cluster_mpnn.sh
```

### 阶段三：候选筛选
此阶段运行两轮筛选，分别产出 Top 500 和 Top 200 候选。
```bash
cd 03_candidate_filtering/
python run_phase1_filter.py
python run_phase2_filter.py
```

### 阶段四：结构验证
使用 AlphaFold2 (ColabFold) 预测候选肽的结构。
```bash
cd 04_structure_validation/
# 此脚本会准备输入并指导您如何运行 ColabFold
bash run_colabfold.sh
```

### 阶段五：分子对接
最后，使用 RAPiDock 对 Top 200 候选进行双靶点对接。
```bash
cd 05_docking_and_selection/

# 1. 准备对接口袋
python 1_prepare_pockets.py

# 2. 运行大规模对接战役
bash 2_run_docking_campaign.sh
```
对接完成后，最终的汇总报告和高分候选者将被保存在 `results` 目录中，并可在 `notebooks` 中进行进一步分析。
