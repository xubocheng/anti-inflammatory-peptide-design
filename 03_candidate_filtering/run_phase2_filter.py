#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase 2: 优化的双靶点抗炎肽筛选系统 - 保守筛选版本
================================================================
基于文献调研优化的双靶点评估，确保筛选出200个高质量序列用于分子对接

主要优化：
1. 降低结构质量要求，确保40%通过率（500→200）
2. 基于JNJ-77242113和FKC肽优化靶点特征评估
3. 增加交叉通路和柔性评分
4. 分层保守选择策略
5. 增加探索性候选类别

使用方法：
python phase2_optimized.py [--mode prepare|analyze|filter] [--final-n 200]
"""

import os
import json
import csv
import re
import shutil
import random
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional, Set
import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict, Counter
import argparse

# ================== 配置参数 ==================
@dataclass
class Phase2Config:
    """Phase 2配置参数 - 保守筛选版"""
    # 输入路径
    phase1_dir: str = "outputs/filtered_sequences"
    phase1_fasta: str = "phase1_top500_sequences.fasta"
    phase1_json: str = "phase1_top500_sequences.json"
    
    # 输出路径
    output_dir: str = "outputs/phase2_alphafold2"
    
    # AlphaFold2相关
    alphafold2_results_dir: str = "alphafold2_results"
    plddt_threshold: float = 30.0                    # 降低到30（原50）
    final_n: int = 200
    
    # 宽松的结构质量检查参数
    min_confidence_residues: float = 0.4             # 降低到40%（原60%）
    clash_tolerance: float = 3.0                     # 增加容忍度
    
    # 保守的双靶点筛选参数
    dual_target_potential_threshold: float = 0.25    # 降低到0.25（原0.5）
    exploratory_threshold: float = 0.15              # 新增探索性阈值
    
    # 优化的评分权重（基于文献调研）
    score_weights = {
        'anti_inflammatory_features': 0.40,          # 提高通用特征（原0.3）
        'il23r_features': 0.20,                     # 降低特异性（原0.25）
        'tnfr1_features': 0.20,                     # 降低特异性（原0.25）
        'cross_pathway_signals': 0.15,              # 新增交叉通路
        'flexibility_index': 0.05                   # 新增柔性评分
    }
    
    # 分层选择配额
    selection_quotas = {
        'dual_high': 0.15,                          # 高潜力双靶点15%
        'dual_medium': 0.20,                        # 中等双靶点20%
        'dual_exploratory': 0.15,                   # 探索性双靶点15%
        'single_excellent': 0.30,                   # 优秀单靶点30%
        'structure_priority': 0.20                  # 结构优先20%
    }
    
    # 靶点平衡
    target_balance: bool = True
    create_plots: bool = True
    
    def get_output_prefix(self) -> str:
        return f"conservative_top{self.final_n}_sequences_for_docking"

@dataclass 
class SequenceWithStructure:
    """包含优化评估的序列数据结构"""
    # Phase 1信息
    seq_id: str
    sequence: str
    target: str
    length: int
    composite_score: float
    mpnn_score: float
    confidence: float
    
    # AlphaFold2结构信息
    plddt_score: float = 0.0
    mean_plddt: float = 0.0
    confident_residues_ratio: float = 0.0
    structure_quality: str = "unknown"
    pdb_path: Optional[str] = None
    
    # 最终评分
    final_score: float = 0.0
    
    # 优化的双靶点潜力评估
    dual_target_potential: str = "unknown"          # high/medium/exploratory/single
    dual_target_score: float = 0.0
    il23r_feature_score: float = 0.0
    tnfr1_feature_score: float = 0.0
    anti_inflammatory_score: float = 0.0
    cross_pathway_score: float = 0.0                # 新增
    flexibility_score: float = 0.0                  # 新增
    
    # 详细特征
    conserved_motifs: List[str] = None
    dual_target_evidence: List[str] = None
    selection_category: str = "unknown"             # 选择类别标记
    
    def __post_init__(self):
        if self.conserved_motifs is None:
            self.conserved_motifs = []
        if self.dual_target_evidence is None:
            self.dual_target_evidence = []

# ================== 优化的双靶点抗炎肽特征评估器 ==================
class OptimizedDualTargetEvaluator:
    """基于文献调研优化的双靶点特征评估器"""
    
    def __init__(self, config: Phase2Config):
        self.config = config
        
        # 基于JNJ-77242113和2305肽优化的IL-23R特征
        self.il23r_preferred_aa = {
            # 基于JNJ-77242113的改进特征（口服可用性、高亲和力）
            'L': 1.2,  # 疏水性，膜透过性
            'R': 1.1,  # 正电荷，受体结合
            'K': 1.0,  # 正电荷，类似R
            'F': 0.9,  # 芳香相互作用
            'W': 0.9,  # 强芳香相互作用
            'Y': 0.8,  # 酪氨酸，氢键+芳香
            'S': 0.8,  # 丝氨酸，灵活氢键
            'T': 0.7,  # 苏氨酸，2305肽特征
            'I': 0.7,  # 疏水性
            'V': 0.6,  # 小疏水
            # 降低酸性氨基酸权重（与2305不同）
            'E': 0.5,  # 降低（原1.1）
            'Q': 0.5,  # 降低（原1.0）
            'N': 0.4,  # 极性但非关键
            'A': 0.3,  # 小侧链
            'G': 0.2,  # 柔性但非关键
        }
        
        # 基于FKC肽(FKCRRWQWRMKK)优化的TNFR1特征（变构机制）
        self.tnfr1_preferred_aa = {
            'R': 1.3,  # FKC肽中最关键（两个R）
            'W': 1.2,  # 芳香相互作用，变构关键（两个W）
            'K': 1.1,  # 正电荷，FKC末端关键（两个K）
            'F': 1.0,  # FKC肽起始，疏水锚定
            'C': 0.9,  # 可能的二硫键或金属配位
            'M': 0.8,  # FKC肽中的疏水残基
            'Q': 0.7,  # FKC肽中的极性残基
            'L': 0.6,  # 疏水相互作用
            'I': 0.6,  # 疏水相互作用
            'Y': 0.5,  # 芳香但非FKC核心
            'H': 0.4,  # 可电离
            'V': 0.3,  # 小疏水
        }
        
        # 优化的抗炎肽通用模体（基于文献和KCF18等多靶点肽）
        self.anti_inflammatory_motifs = {
            # 经典抗炎模体
            'SLS': 1.0, 'LKL': 1.0, 'LRL': 1.0,
            # FKC肽衍生模体
            'RWR': 0.95, 'WQW': 0.9, 'RRW': 0.9, 'WRK': 0.85,
            # KCF18类多靶点模体
            'KCF': 0.8, 'FCR': 0.8, 'CRR': 0.8,
            # 其他重要模体
            'YSL': 0.7, 'KLK': 0.7, 'RLR': 0.7,
            'TEE': 0.6, 'QQL': 0.6,  # 2305肽残留特征
            # 柔性模体
            'GRG': 0.5, 'GSG': 0.5, 'GAG': 0.5,
        }
        
        # 交叉通路信号特征（基于TNFR2+IL23R+双阳性T细胞发现）
        self.cross_pathway_signatures = {
            'tnf_il23_bridge_motifs': ['RW', 'WR', 'RK', 'KR', 'WK', 'KW'],
            'inflammatory_bridge_residues': ['R', 'K', 'W', 'F', 'Y'],
            'flexibility_residues': ['G', 'S', 'A', 'T', 'N', 'Q'],
        }
        
        # 柔性评估参数
        self.flexibility_params = {
            'high_flexibility': ['G', 'S', 'A'],     # 高柔性
            'medium_flexibility': ['T', 'N', 'Q', 'D', 'E'],  # 中等柔性
            'low_flexibility': ['P'],                 # 低柔性（负面）
            'rigid_aromatic': ['F', 'W', 'Y', 'H'],  # 刚性芳香
        }
    
    def evaluate_dual_target_potential(self, sequence: str) -> Tuple[float, str, Dict]:
        """优化的双靶点潜力评估"""
        length = len(sequence)
        evaluation_data = {}
        
        # 1. IL-23R特征评分（权重降低，特征更新）
        il23r_score = self._calculate_optimized_il23r_features(sequence)
        evaluation_data['il23r_features'] = il23r_score
        
        # 2. TNFR1特征评分（基于变构机制）
        tnfr1_score = self._calculate_allosteric_tnfr1_features(sequence)
        evaluation_data['tnfr1_features'] = tnfr1_score
        
        # 3. 抗炎肽通用特征评分（权重提高）
        anti_inflam_score = self._calculate_enhanced_anti_inflammatory_features(sequence)
        evaluation_data['anti_inflammatory'] = anti_inflam_score
        
        # 4. 新增：交叉通路信号评分
        cross_pathway_score = self._calculate_cross_pathway_signals(sequence)
        evaluation_data['cross_pathway'] = cross_pathway_score
        
        # 5. 新增：柔性评分
        flexibility_score = self._calculate_flexibility_index(sequence)
        evaluation_data['flexibility'] = flexibility_score
        
        # 6. 保守模体识别
        motifs_found, motif_score = self._identify_conserved_motifs(sequence)
        evaluation_data['motifs'] = {'found': motifs_found, 'score': motif_score}
        
        # 优化的综合评分计算
        weights = self.config.score_weights
        dual_score = (
            anti_inflam_score * weights['anti_inflammatory_features'] +
            il23r_score * weights['il23r_features'] +
            tnfr1_score * weights['tnfr1_features'] +
            cross_pathway_score * weights['cross_pathway_signals'] +
            flexibility_score * weights['flexibility_index']
        ) * (1 + motif_score * 0.1)  # 模体奖励
        
        # 宽松的双靶点潜力等级判定
        if dual_score >= 0.65:
            potential_level = "high"
        elif dual_score >= 0.45:
            potential_level = "medium"  
        elif dual_score >= self.config.exploratory_threshold:
            potential_level = "exploratory"  # 新增探索性类别
        else:
            potential_level = "single"
        
        return dual_score, potential_level, evaluation_data
    
    def _calculate_optimized_il23r_features(self, sequence: str) -> float:
        """基于JNJ-77242113优化的IL-23R特征评分"""
        length = len(sequence)
        score = 0.0
        
        # 1. 优化的氨基酸偏好评分
        aa_score = sum(self.il23r_preferred_aa.get(aa, 0) for aa in sequence) / length
        score += aa_score * 0.4
        
        # 2. 口服可用性相关特征（基于JNJ-77242113）
        # 适中疏水性（非过度极性）
        hydrophobic_aas = {'L', 'I', 'V', 'F', 'W', 'Y', 'M', 'A'}
        hydrophobic_ratio = sum(1 for aa in sequence if aa in hydrophobic_aas) / length
        if 0.4 <= hydrophobic_ratio <= 0.7:  # 适中疏水性
            score += 0.25
        
        # 3. 正电荷含量（JNJ-77242113高亲和力特征）
        positive_ratio = sum(1 for aa in sequence if aa in 'RK') / length
        if 0.2 <= positive_ratio <= 0.5:
            score += 0.2
        
        # 4. 芳香氨基酸（结合界面重要）
        aromatic_ratio = sum(1 for aa in sequence if aa in 'FWY') / length
        if aromatic_ratio >= 0.15:
            score += 0.15
        
        return min(1.0, score)
    
    def _calculate_allosteric_tnfr1_features(self, sequence: str) -> float:
        """基于FKC肽变构机制的TNFR1特征评分"""
        length = len(sequence)
        score = 0.0
        
        # 1. FKC肽特异性氨基酸评分
        aa_score = sum(self.tnfr1_preferred_aa.get(aa, 0) for aa in sequence) / length
        score += aa_score * 0.5
        
        # 2. 变构关键残基组合（R-W配对）
        r_count = sequence.count('R')
        w_count = sequence.count('W')
        k_count = sequence.count('K')
        
        # FKC肽模式：多个R、W、K
        if r_count >= 2 and w_count >= 1:  # 至少2R+1W
            score += 0.2
        if k_count >= 2:  # 至少2K
            score += 0.15
        
        # 3. CRD结合相关特征（变构位点）
        # 富正电荷区域
        positive_ratio = (r_count + k_count) / length
        if positive_ratio >= 0.3:
            score += 0.15
        
        # 4. 芳香-正电荷交替模式（变构动力学）
        pattern_score = self._calculate_aromatic_positive_pattern(sequence)
        score += pattern_score * 0.1
        
        return min(1.0, score)
    
    def _calculate_enhanced_anti_inflammatory_features(self, sequence: str) -> float:
        """增强的抗炎肽通用特征评分"""
        length = len(sequence)
        score = 0.0
        
        # 1. 长度适宜性（基于成功案例）
        if 8 <= length <= 15:          # JNJ-77242113, FKC肽范围
            score += 0.35
        elif 6 <= length <= 20:        # 扩展可接受范围
            score += 0.25
        else:
            score += 0.1
        
        # 2. 多靶点肽电荷平衡（基于KCF18等）
        positive_count = sum(1 for aa in sequence if aa in 'RK')
        negative_count = sum(1 for aa in sequence if aa in 'ED')
        net_charge = abs(positive_count - negative_count)
        charge_balance_score = max(0, 1 - net_charge / length)
        score += charge_balance_score * 0.25
        
        # 3. 疏水-亲水平衡
        hydrophobic_count = sum(1 for aa in sequence if aa in 'AILMFWYV')
        hydrophilic_count = sum(1 for aa in sequence if aa in 'NQSTHKRED')
        if hydrophobic_count > 0 and hydrophilic_count > 0:
            balance_ratio = min(hydrophobic_count, hydrophilic_count) / length
            score += balance_ratio * 0.2
        
        # 4. 序列复杂度（避免重复）
        aa_diversity = len(set(sequence)) / length
        if aa_diversity >= 0.6:
            score += 0.2
        
        return min(1.0, score)
    
    def _calculate_cross_pathway_signals(self, sequence: str) -> float:
        """计算交叉通路信号评分"""
        score = 0.0
        
        # 1. TNF-IL23桥接模体
        bridge_motifs = self.cross_pathway_signatures['tnf_il23_bridge_motifs']
        bridge_count = sum(1 for motif in bridge_motifs if motif in sequence)
        if bridge_count >= 2:
            score += 0.4
        elif bridge_count >= 1:
            score += 0.2
        
        # 2. 炎症桥接残基密度
        bridge_residues = self.cross_pathway_signatures['inflammatory_bridge_residues']
        bridge_density = sum(1 for aa in sequence if aa in bridge_residues) / len(sequence)
        if bridge_density >= 0.5:
            score += 0.3
        elif bridge_density >= 0.3:
            score += 0.2
        
        # 3. 柔性桥接残基
        flex_residues = self.cross_pathway_signatures['flexibility_residues']
        flex_density = sum(1 for aa in sequence if aa in flex_residues) / len(sequence)
        if 0.2 <= flex_density <= 0.5:  # 适中柔性
            score += 0.3
        
        return min(1.0, score)
    
    def _calculate_flexibility_index(self, sequence: str) -> float:
        """计算序列柔性指数"""
        length = len(sequence)
        flex_score = 0.0
        
        # 柔性残基计分
        high_flex = sum(1 for aa in sequence if aa in self.flexibility_params['high_flexibility'])
        medium_flex = sum(1 for aa in sequence if aa in self.flexibility_params['medium_flexibility'])
        low_flex = sum(1 for aa in sequence if aa in self.flexibility_params['low_flexibility'])
        
        # 计算柔性比例
        total_flex = (high_flex * 1.0 + medium_flex * 0.6 - low_flex * 0.5)
        flex_ratio = total_flex / length
        
        # 适中柔性最佳（变构调节需要）
        if 0.3 <= flex_ratio <= 0.7:
            flex_score = 1.0
        elif 0.2 <= flex_ratio < 0.3 or 0.7 < flex_ratio <= 0.8:
            flex_score = 0.7
        else:
            flex_score = 0.3
        
        return flex_score
    
    def _calculate_aromatic_positive_pattern(self, sequence: str) -> float:
        """计算芳香-正电荷交替模式评分（变构动力学相关）"""
        if len(sequence) < 3:
            return 0.0
        
        aromatic = {'F', 'W', 'Y'}
        positive = {'R', 'K'}
        pattern_score = 0.0
        
        for i in range(len(sequence) - 1):
            if ((sequence[i] in aromatic and sequence[i+1] in positive) or
                (sequence[i] in positive and sequence[i+1] in aromatic)):
                pattern_score += 1.0
        
        return min(1.0, pattern_score / max(1, len(sequence) - 1))
    
    def _identify_conserved_motifs(self, sequence: str) -> Tuple[List[str], float]:
        """识别保守抗炎模体"""
        found_motifs = []
        motif_score = 0.0
        
        for motif, weight in self.anti_inflammatory_motifs.items():
            if motif in sequence:
                found_motifs.append(motif)
                motif_score += weight
        
        # 归一化
        motif_score = min(1.0, motif_score / 3.0)
        return found_motifs, motif_score
    
    def generate_dual_target_evidence(self, seq_data: SequenceWithStructure, 
                                    evaluation_data: Dict) -> List[str]:
        """生成双靶点证据列表"""
        evidence = []
        
        # 基于优化的评分生成证据
        if evaluation_data['il23r_features'] >= 0.5:
            evidence.append("optimized_il23r_features")
        if evaluation_data['tnfr1_features'] >= 0.5:
            evidence.append("allosteric_tnfr1_features")
        if evaluation_data['anti_inflammatory'] >= 0.6:
            evidence.append("strong_anti_inflammatory_potential")
        if evaluation_data['cross_pathway'] >= 0.4:
            evidence.append("cross_pathway_signaling")
        if evaluation_data['flexibility'] >= 0.6:
            evidence.append("optimal_flexibility")
        if evaluation_data['motifs']['score'] >= 0.3:
            evidence.append("conserved_anti_inflammatory_motifs")
        
        # 基于序列特征
        if 8 <= seq_data.length <= 15:
            evidence.append("optimal_multi_target_length")
        
        # 基于结构质量
        if seq_data.mean_plddt >= 50:
            evidence.append("good_structural_confidence")
        elif seq_data.mean_plddt >= 30:
            evidence.append("acceptable_structural_confidence")
        
        return evidence

# ================== AlphaFold2结果解析器（保持不变）==================
class AlphaFold2Parser:
    """AlphaFold2/ColabFold结果解析器"""
    
    def __init__(self, config: Phase2Config):
        self.config = config
        
    def parse_colabfold_results(self, results_dir: Path) -> Dict[str, Dict]:
        """解析ColabFold输出结果"""
        print("📁 解析AlphaFold2/ColabFold结果...")
        
        results = {}
        results_path = Path(results_dir)
        
        if not results_path.exists():
            print(f"❌ 结果目录不存在: {results_dir}")
            return results
        
        pdb_files = list(results_path.glob("*.pdb"))
        print(f"🔍 发现 {len(pdb_files)} 个PDB文件")
        
        for pdb_file in tqdm(pdb_files, desc="解析PDB文件"):
            seq_id = self._extract_sequence_id(pdb_file.name)
            plddt_scores = self._parse_plddt_from_pdb(pdb_file)
            
            results[seq_id] = {
                'pdb_path': str(pdb_file),
                'plddt_scores': plddt_scores,
                'mean_plddt': np.mean(plddt_scores) if plddt_scores else 0.0,
                'confident_residues_ratio': self._calculate_confident_ratio(plddt_scores),
                'structure_quality': self._assess_structure_quality(plddt_scores),
            }
        
        print(f"✅ 成功解析 {len(results)} 个结构预测结果")
        return results
    
    def _extract_sequence_id(self, filename: str) -> str:
        """从文件名提取序列ID"""
        numeric_match = re.match(r'^(\d+)_', filename)
        if numeric_match:
            return numeric_match.group(1)
        
        rank_match = re.match(r'(Rank_\d+)', filename)
        if rank_match:
            return rank_match.group(1)
        
        base_name = Path(filename).stem
        base_name = re.sub(r'_unrelaxed.*$', '', base_name)
        base_name = re.sub(r'_relaxed.*$', '', base_name)
        return base_name
    
    def _parse_plddt_from_pdb(self, pdb_file: Path) -> List[float]:
        """从PDB文件解析pLDDT分数"""
        plddt_scores = []
        try:
            with open(pdb_file, 'r') as f:
                for line in f:
                    if line.startswith('ATOM') and line[12:16].strip() == 'CA':
                        try:
                            bfactor = float(line[60:66].strip())
                            plddt_scores.append(bfactor)
                        except (ValueError, IndexError):
                            continue
        except Exception as e:
            print(f"⚠️  解析PDB文件 {pdb_file} 时出错: {e}")
        return plddt_scores
    
    def _calculate_confident_ratio(self, plddt_scores: List[float]) -> float:
        """计算高置信度残基比例"""
        if not plddt_scores:
            return 0.0
        confident_count = sum(1 for score in plddt_scores if score >= self.config.plddt_threshold)
        return confident_count / len(plddt_scores)
    
    def _assess_structure_quality(self, plddt_scores: List[float]) -> str:
        """宽松的结构质量评估"""
        if not plddt_scores:
            return "failed"
        
        mean_plddt = np.mean(plddt_scores)
        confident_ratio = self._calculate_confident_ratio(plddt_scores)
        
        # 更宽松的质量标准
        if mean_plddt >= 60 and confident_ratio >= 0.7:
            return "high"
        elif mean_plddt >= 45 and confident_ratio >= 0.5:
            return "medium"
        elif mean_plddt >= 30 and confident_ratio >= 0.3:
            return "acceptable"  # 新增可接受类别
        elif mean_plddt >= 20:
            return "low"
        else:
            return "poor"

# ================== 序列结构整合器（保持不变）==================
class SequenceStructureIntegrator:
    """整合Phase 1序列数据和AlphaFold2结构数据"""
    
    def __init__(self, config: Phase2Config):
        self.config = config
        
    def load_phase1_data(self) -> Dict[str, Dict]:
        """加载Phase 1的序列数据"""
        print("📂 加载Phase 1序列数据...")
        
        phase1_json = Path(self.config.phase1_dir) / self.config.phase1_json
        
        if not phase1_json.exists():
            raise FileNotFoundError(f"Phase 1数据文件不存在: {phase1_json}")
        
        with open(phase1_json, 'r', encoding='utf-8') as f:
            phase1_data = json.load(f)
        
        sequences = {}
        for idx, seq_data in enumerate(phase1_data):
            sequences[str(idx)] = seq_data
        
        print(f"✅ 加载 {len(sequences)} 个Phase 1序列")
        return sequences
    
    def integrate_data(self, phase1_data: Dict, af2_results: Dict) -> List[SequenceWithStructure]:
        """整合序列数据和结构数据"""
        print("🔗 整合序列与结构数据...")
        
        integrated_sequences = []
        matched_count = 0
        
        for af2_id, seq_data in tqdm(phase1_data.items(), desc="整合数据"):
            af2_result = af2_results.get(af2_id, {})
            
            if af2_result:
                matched_count += 1
            
            seq_with_struct = SequenceWithStructure(
                seq_id=seq_data['seq_id'],
                sequence=seq_data['sequence'],
                target=seq_data['target'],
                length=seq_data['length'],
                composite_score=seq_data['composite_score'],
                mpnn_score=seq_data['mpnn_score'],
                confidence=seq_data['confidence'],
                
                plddt_score=af2_result.get('mean_plddt', 0.0),
                mean_plddt=af2_result.get('mean_plddt', 0.0),
                confident_residues_ratio=af2_result.get('confident_residues_ratio', 0.0),
                structure_quality=af2_result.get('structure_quality', 'unknown'),
                pdb_path=af2_result.get('pdb_path', None)
            )
            
            integrated_sequences.append(seq_with_struct)
        
        print(f"✅ 整合完成: {len(integrated_sequences)} 个序列")
        print(f"🎯 成功匹配结构: {matched_count} 个")
        return integrated_sequences

# ================== 保守筛选器 ==================
class ConservativePhase2Filter:
    """保守的Phase 2筛选器 - 确保200个输出"""
    
    def __init__(self, config: Phase2Config):
        self.config = config
        self.dual_evaluator = OptimizedDualTargetEvaluator(config)
        
    def evaluate_dual_target_potential(self, sequences: List[SequenceWithStructure]) -> List[SequenceWithStructure]:
        """评估所有序列的双靶点潜力"""
        print("🎯 评估优化的双靶点抗炎肽潜力...")
        
        for seq in tqdm(sequences, desc="双靶点潜力评估"):
            # 优化的双靶点潜力评估
            dual_score, potential_level, eval_data = self.dual_evaluator.evaluate_dual_target_potential(seq.sequence)
            
            # 更新序列数据
            seq.dual_target_score = dual_score
            seq.dual_target_potential = potential_level
            seq.il23r_feature_score = eval_data['il23r_features']
            seq.tnfr1_feature_score = eval_data['tnfr1_features']
            seq.anti_inflammatory_score = eval_data['anti_inflammatory']
            seq.cross_pathway_score = eval_data['cross_pathway']
            seq.flexibility_score = eval_data['flexibility']
            seq.conserved_motifs = eval_data['motifs']['found']
            
            # 生成双靶点证据
            seq.dual_target_evidence = self.dual_evaluator.generate_dual_target_evidence(seq, eval_data)
        
        # 统计双靶点潜力分布
        potential_stats = Counter(seq.dual_target_potential for seq in sequences)
        print(f"📊 双靶点潜力分布: {dict(potential_stats)}")
        
        return sequences
    
    def calculate_final_scores(self, sequences: List[SequenceWithStructure]) -> List[SequenceWithStructure]:
        """计算最终综合评分"""
        print("🎯 计算最终综合评分...")
        
        # 平衡的权重配置
        weights = {
            'phase1_score': 0.25,          # Phase 1评分
            'plddt_score': 0.25,           # 结构质量
            'dual_target_score': 0.30,     # 双靶点潜力（提高）
            'structure_quality': 0.20      # 结构质量奖励
        }
        
        # 归一化pLDDT分数
        plddt_scores = [seq.mean_plddt for seq in sequences if seq.mean_plddt > 0]
        if plddt_scores:
            min_plddt, max_plddt = min(plddt_scores), max(plddt_scores)
            plddt_range = max_plddt - min_plddt if max_plddt != min_plddt else 1.0
        else:
            min_plddt, max_plddt, plddt_range = 0, 100, 100
        
        for seq in tqdm(sequences, desc="计算最终评分"):
            # 各分量归一化
            normalized_phase1 = seq.composite_score
            normalized_plddt = (seq.mean_plddt - min_plddt) / plddt_range if seq.mean_plddt > 0 else 0
            normalized_dual = seq.dual_target_score
            quality_bonus = self._get_quality_score(seq.structure_quality)
            
            # 计算最终评分
            seq.final_score = (
                normalized_phase1 * weights['phase1_score'] +
                normalized_plddt * weights['plddt_score'] +
                normalized_dual * weights['dual_target_score'] +
                quality_bonus * weights['structure_quality']
            )
            
            # 宽松的双靶点潜力奖励
            potential_bonus = {
                'high': 0.10, 'medium': 0.08, 'exploratory': 0.05, 'single': 0.0
            }.get(seq.dual_target_potential, 0.0)
            seq.final_score += potential_bonus
        
        return sequences
    
    def _get_quality_score(self, quality: str) -> float:
        """结构质量评分映射（更宽松）"""
        quality_map = {
            'high': 1.0, 'medium': 0.8, 'acceptable': 0.6, 
            'low': 0.4, 'poor': 0.2, 'failed': 0.0, 'unknown': 0.3
        }
        return quality_map.get(quality, 0.3)
    
    def filter_by_structure_quality(self, sequences: List[SequenceWithStructure]) -> List[SequenceWithStructure]:
        """非常宽松的结构质量筛选"""
        print("🔍 宽松结构质量筛选...")
        
        good_sequences = []
        basic_filter_stats = {
            'plddt_ok': 0, 'confidence_ok': 0, 'quality_ok': 0,
            'any_condition': 0, 'structure_exists': 0
        }
        
        for seq in sequences:
            # 非常宽松的条件
            plddt_ok = seq.mean_plddt >= self.config.plddt_threshold  # 30
            confidence_ok = seq.confident_residues_ratio >= self.config.min_confidence_residues  # 0.4
            quality_ok = seq.structure_quality not in ['failed']
            structure_exists = seq.pdb_path is not None
            
            # 统计
            if plddt_ok: basic_filter_stats['plddt_ok'] += 1
            if confidence_ok: basic_filter_stats['confidence_ok'] += 1
            if quality_ok: basic_filter_stats['quality_ok'] += 1
            if structure_exists: basic_filter_stats['structure_exists'] += 1
            
            # 任一条件满足即保留（极度宽松）
            if plddt_ok or confidence_ok or quality_ok or structure_exists:
                good_sequences.append(seq)
                basic_filter_stats['any_condition'] += 1
        
        print(f"📊 基础筛选统计:")
        for key, count in basic_filter_stats.items():
            print(f"   • {key}: {count}/{len(sequences)} ({count/len(sequences)*100:.1f}%)")
        
        print(f"✅ 宽松结构筛选: {len(sequences)} → {len(good_sequences)}")
        return good_sequences
    
    def conservative_final_selection(self, sequences: List[SequenceWithStructure]) -> List[SequenceWithStructure]:
        """保守的最终筛选 - 确保200个输出"""
        print(f"🏆 保守最终筛选，目标: {self.config.final_n} 个序列...")
        
        if not sequences:
            print("⚠️  没有序列可供筛选!")
            return []
        
        # 按最终评分排序
        sequences.sort(key=lambda x: x.final_score, reverse=True)
        
        # 分层选择策略
        selected = self._layered_conservative_selection(sequences)
        
        # 如果仍不足，随机补充
        if len(selected) < self.config.final_n:
            remaining = [s for s in sequences if s not in selected]
            needed = self.config.final_n - len(selected)
            if remaining:
                # 按评分选择剩余最好的
                remaining.sort(key=lambda x: x.final_score, reverse=True)
                selected.extend(remaining[:needed])
                print(f"📈 评分补充: {min(needed, len(remaining))} 个序列")
        
        # 最终按最终评分排序
        selected.sort(key=lambda x: x.final_score, reverse=True)
        final_selected = selected[:self.config.final_n]
        
        print(f"✅ 保守筛选完成: {len(sequences)} → {len(final_selected)}")
        return final_selected
    
    def _layered_conservative_selection(self, sequences: List[SequenceWithStructure]) -> List[SequenceWithStructure]:
        """分层保守选择"""
        selected = []
        quotas = self.config.selection_quotas
        total_quota = self.config.final_n
        
        # 按双靶点潜力和质量分类
        categories = {
            'dual_high': [s for s in sequences if s.dual_target_potential == 'high'],
            'dual_medium': [s for s in sequences if s.dual_target_potential == 'medium'],
            'dual_exploratory': [s for s in sequences if s.dual_target_potential == 'exploratory'],
            'single_excellent': [s for s in sequences if s.dual_target_potential == 'single' and s.final_score >= 0.6],
            'structure_priority': [s for s in sequences if s.mean_plddt >= 60]  # 高结构质量
        }
        
        print(f"📊 分层候选分布:")
        for cat, seqs in categories.items():
            print(f"   • {cat}: {len(seqs)} 个序列")
        
        # 分配配额
        for category, quota_ratio in quotas.items():
            quota = int(total_quota * quota_ratio)
            candidates = categories.get(category, [])
            
            # 排除已选择的
            candidates = [s for s in candidates if s not in selected]
            candidates.sort(key=lambda x: x.final_score, reverse=True)
            
            # 选择该类别的序列
            category_selected = candidates[:quota]
            selected.extend(category_selected)
            
            # 标记选择类别
            for seq in category_selected:
                seq.selection_category = category
            
            print(f"   • {category}: 选择 {len(category_selected)}/{quota} 个序列")
        
        return selected

# ================== 结果分析与可视化 ==================
class ResultAnalyzer:
    """结果分析与可视化"""
    
    def __init__(self, config: Phase2Config):
        self.config = config
        
    def generate_analysis_report(self, sequences: List[SequenceWithStructure], output_dir: Path):
        """生成分析报告"""
        print("📊 生成Phase 2保守筛选分析报告...")
        
        if not sequences:
            print("⚠️  没有序列用于分析")
            return
        
        stats = self._calculate_statistics(sequences)
        
        if self.config.create_plots:
            try:
                self._create_visualizations(sequences, output_dir, stats)
            except Exception as e:
                print(f"⚠️  可视化创建失败: {e}")
        
        self._save_analysis_report(stats, sequences, output_dir)
        print("✅ 分析报告生成完成")
    
    def _calculate_statistics(self, sequences: List[SequenceWithStructure]) -> Dict:
        """计算统计信息"""
        stats = {}
        
        # 基本统计
        stats['total_sequences'] = len(sequences)
        valid_final_scores = [seq.final_score for seq in sequences if not np.isnan(seq.final_score)]
        valid_plddt = [seq.mean_plddt for seq in sequences if seq.mean_plddt > 0]
        
        stats['avg_final_score'] = np.mean(valid_final_scores) if valid_final_scores else 0
        stats['avg_plddt'] = np.mean(valid_plddt) if valid_plddt else 0
        
        # 双靶点统计
        dual_potential_counts = Counter(seq.dual_target_potential for seq in sequences)
        stats['dual_target_potential_distribution'] = dict(dual_potential_counts)
        
        dual_candidates = [seq for seq in sequences if seq.dual_target_potential in ['high', 'medium', 'exploratory']]
        stats['dual_target_candidates'] = len(dual_candidates)
        stats['dual_target_ratio'] = len(dual_candidates) / len(sequences) if sequences else 0
        
        # 选择类别统计
        selection_counts = Counter(seq.selection_category for seq in sequences)
        stats['selection_category_distribution'] = dict(selection_counts)
        
        # 靶点分布
        target_counts = Counter(seq.target for seq in sequences)
        stats['target_distribution'] = dict(target_counts)
        
        # 结构质量统计
        quality_counts = Counter(seq.structure_quality for seq in sequences)
        stats['structure_quality_distribution'] = dict(quality_counts)
        
        # 保守模体统计
        all_motifs = [motif for seq in sequences for motif in seq.conserved_motifs]
        stats['conserved_motifs_frequency'] = dict(Counter(all_motifs))
        
        return stats
    
    def _create_visualizations(self, sequences: List[SequenceWithStructure], output_dir: Path, stats: Dict):
        """创建可视化图表"""
        fig, axes = plt.subplots(3, 3, figsize=(20, 16))
        fig.suptitle(f'Phase 2: 保守双靶点筛选分析 (目标输出: {self.config.final_n})', fontsize=16)
        
        # 1. 双靶点潜力分布
        potential_data = list(stats['dual_target_potential_distribution'].items())
        if potential_data:
            labels, counts = zip(*potential_data)
            colors = ['red', 'orange', 'yellow', 'lightblue'][:len(labels)]
            axes[0,0].pie(counts, labels=labels, autopct='%1.1f%%', colors=colors, startangle=90)
            axes[0,0].set_title('双靶点潜力分布')
        
        # 2. 选择类别分布
        category_data = list(stats.get('selection_category_distribution', {}).items())
        if category_data:
            labels, counts = zip(*category_data)
            axes[0,1].bar(range(len(labels)), counts, color='skyblue')
            axes[0,1].set_xticks(range(len(labels)))
            axes[0,1].set_xticklabels(labels, rotation=45)
            axes[0,1].set_title('选择类别分布')
        
        # 3. 最终评分分布
        final_scores = [seq.final_score for seq in sequences if not np.isnan(seq.final_score)]
        if final_scores:
            axes[0,2].hist(final_scores, bins=20, alpha=0.7, color='lightgreen', edgecolor='black')
            axes[0,2].set_title('最终评分分布')
            axes[0,2].set_xlabel('最终评分')
        
        # 4. 双靶点评分vs结构质量
        dual_scores = [seq.dual_target_score for seq in sequences]
        plddt_scores = [seq.mean_plddt for seq in sequences]
        if dual_scores and plddt_scores and len(dual_scores) == len(plddt_scores):
            scatter = axes[1,0].scatter(dual_scores, plddt_scores, 
                                      c=[{'high':3, 'medium':2, 'exploratory':1, 'single':0}.get(seq.dual_target_potential, 0) for seq in sequences],
                                      cmap='viridis', alpha=0.6)
            axes[1,0].set_xlabel('双靶点评分')
            axes[1,0].set_ylabel('Mean pLDDT')
            axes[1,0].set_title('双靶点评分 vs 结构质量')
            plt.colorbar(scatter, ax=axes[1,0])
        
        # 5. 各维度评分箱线图
        score_data = {
            'IL23R': [seq.il23r_feature_score for seq in sequences],
            'TNFR1': [seq.tnfr1_feature_score for seq in sequences],
            'Anti-Inflam': [seq.anti_inflammatory_score for seq in sequences],
            'Cross-Path': [seq.cross_pathway_score for seq in sequences],
            'Flexibility': [seq.flexibility_score for seq in sequences]
        }
        
        if all(score_data.values()):
            axes[1,1].boxplot(score_data.values(), labels=score_data.keys())
            axes[1,1].set_title('各维度评分分布')
            axes[1,1].tick_params(axis='x', rotation=45)
        
        # 6. 序列长度分布
        lengths = [seq.length for seq in sequences]
        if lengths:
            axes[1,2].hist(lengths, bins=15, alpha=0.7, color='coral', edgecolor='black')
            axes[1,2].set_title('序列长度分布')
            axes[1,2].set_xlabel('序列长度')
        
        # 7. 结构质量分布
        quality_data = list(stats['structure_quality_distribution'].items())
        if quality_data:
            qualities, q_counts = zip(*quality_data)
            colors = ['green', 'yellow', 'orange', 'red', 'gray', 'black'][:len(qualities)]
            axes[2,0].bar(qualities, q_counts, color=colors)
            axes[2,0].set_title('结构质量分布')
            axes[2,0].tick_params(axis='x', rotation=45)
        
        # 8. 保守模体TOP10
        motif_data = list(stats.get('conserved_motifs_frequency', {}).items())
        if motif_data:
            motif_data.sort(key=lambda x: x[1], reverse=True)
            motif_data = motif_data[:10]
            if motif_data:
                motifs, counts = zip(*motif_data)
                axes[2,1].bar(range(len(motifs)), counts, color='gold')
                axes[2,1].set_xticks(range(len(motifs)))
                axes[2,1].set_xticklabels(motifs, rotation=45)
                axes[2,1].set_title('Top 10保守模体')
        
        # 9. 靶点分布
        target_data = list(stats['target_distribution'].items())
        if target_data:
            labels, counts = zip(*target_data)
            axes[2,2].pie(counts, labels=labels, autopct='%1.1f%%', startangle=90)
            axes[2,2].set_title('原始靶点分布')
        
        plt.tight_layout()
        plt.savefig(output_dir / 'phase2_conservative_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _save_analysis_report(self, stats: Dict, sequences: List[SequenceWithStructure], output_dir: Path):
        """保存分析报告"""
        report_file = output_dir / 'phase2_conservative_analysis_report.json'
        
        # 添加Top 10序列信息
        stats['top_10_sequences'] = []
        for seq in sequences[:10]:
            seq_info = {
                'seq_id': seq.seq_id,
                'sequence': seq.sequence,
                'target': seq.target,
                'length': seq.length,
                'final_score': round(seq.final_score, 4) if not np.isnan(seq.final_score) else 0,
                'dual_target_potential': seq.dual_target_potential,
                'dual_target_score': round(seq.dual_target_score, 4),
                'selection_category': seq.selection_category,
                'conserved_motifs': seq.conserved_motifs,
                'dual_target_evidence': seq.dual_target_evidence
            }
            stats['top_10_sequences'].append(seq_info)
        
        # 数据类型转换
        for key, value in stats.items():
            if isinstance(value, np.floating):
                stats[key] = float(value)
            elif isinstance(value, np.integer):
                stats[key] = int(value)
        
        try:
            with open(report_file, 'w', encoding='utf-8') as f:
                json.dump(stats, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"⚠️  保存分析报告出错: {e}")

# ================== 输出管理器 ==================
class Phase2OutputManager:
    """Phase 2输出管理器"""
    
    def __init__(self, config: Phase2Config):
        self.config = config
        
    def save_final_results(self, sequences: List[SequenceWithStructure], output_dir: Path):
        """保存最终结果"""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"💾 保存Phase 2最终{len(sequences)}个序列结果...")
        
        if not sequences:
            print("⚠️  没有序列可保存")
            return
        
        prefix = self.config.get_output_prefix()
        
        self._save_csv(sequences, output_dir / f'{prefix}.csv')
        self._save_fasta(sequences, output_dir / f'{prefix}.fasta')
        self._save_json(sequences, output_dir / f'{prefix}.json')
        self._save_docking_preparation(sequences, output_dir)
        self._copy_structure_files(sequences, output_dir)
        
        print("✅ Phase 2结果保存完成")
    
    def _save_csv(self, sequences: List[SequenceWithStructure], filepath: Path):
        """保存CSV格式"""
        try:
            with open(filepath, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                
                writer.writerow([
                    'Rank', 'Seq_ID', 'Sequence', 'Length', 'Original_Target',
                    'Final_Score', 'Phase1_Score', 'Mean_pLDDT', 'Structure_Quality',
                    'Dual_Target_Potential', 'Dual_Target_Score', 'Selection_Category',
                    'IL23R_Score', 'TNFR1_Score', 'Anti_Inflam_Score', 
                    'Cross_Pathway_Score', 'Flexibility_Score',
                    'Conserved_Motifs', 'Evidence', 'PDB_Path'
                ])
                
                for i, seq in enumerate(sequences, 1):
                    writer.writerow([
                        i, seq.seq_id, seq.sequence, seq.length, seq.target,
                        f'{seq.final_score:.4f}' if not np.isnan(seq.final_score) else '0.0000',
                        f'{seq.composite_score:.4f}', f'{seq.mean_plddt:.2f}', seq.structure_quality,
                        seq.dual_target_potential, f'{seq.dual_target_score:.4f}', seq.selection_category,
                        f'{seq.il23r_feature_score:.4f}', f'{seq.tnfr1_feature_score:.4f}',
                        f'{seq.anti_inflammatory_score:.4f}', f'{seq.cross_pathway_score:.4f}',
                        f'{seq.flexibility_score:.4f}',
                        ';'.join(seq.conserved_motifs), ';'.join(seq.dual_target_evidence),
                        seq.pdb_path or 'N/A'
                    ])
        except Exception as e:
            print(f"⚠️  保存CSV文件出错: {e}")
    
    def _save_fasta(self, sequences: List[SequenceWithStructure], filepath: Path):
        """保存FASTA格式"""
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                for i, seq in enumerate(sequences, 1):
                    final_score = seq.final_score if not np.isnan(seq.final_score) else 0.0
                    dual_marker = f"|{seq.dual_target_potential.upper()}" if seq.dual_target_potential != 'single' else ""
                    category_marker = f"|{seq.selection_category}" if seq.selection_category != 'unknown' else ""
                    
                    header = (f">Rank_{i:03d}|{seq.seq_id}|{seq.target}|"
                             f"Score_{final_score:.3f}|pLDDT_{seq.mean_plddt:.1f}{dual_marker}{category_marker}")
                    f.write(f"{header}\n{seq.sequence}\n")
        except Exception as e:
            print(f"⚠️  保存FASTA文件出错: {e}")
    
    def _save_json(self, sequences: List[SequenceWithStructure], filepath: Path):
        """保存JSON格式"""
        try:
            data = []
            for seq in sequences:
                seq_dict = asdict(seq)
                for key, value in seq_dict.items():
                    if isinstance(value, float) and np.isnan(value):
                        seq_dict[key] = 0.0
                data.append(seq_dict)
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"⚠️  保存JSON文件出错: {e}")
    
    def _save_docking_preparation(self, sequences: List[SequenceWithStructure], output_dir: Path):
        """保存分子对接准备文件"""
        docking_dir = output_dir / 'phase3_docking_input'
        docking_dir.mkdir(exist_ok=True)
        
        # 按双靶点潜力分类
        categories = {
            'dual_high_priority': [s for s in sequences if s.dual_target_potential == 'high'],
            'dual_medium_priority': [s for s in sequences if s.dual_target_potential == 'medium'],
            'dual_exploratory': [s for s in sequences if s.dual_target_potential == 'exploratory'],
            'single_target_excellent': [s for s in sequences if s.dual_target_potential == 'single'],
            'all_sequences': sequences  # 全部序列
        }
        
        # 保存分类文件
        for category, seqs in categories.items():
            if seqs:
                fasta_file = docking_dir / f'{category}.fasta'
                with open(fasta_file, 'w') as f:
                    for seq in seqs:
                        header = f">{seq.seq_id}|{seq.dual_target_potential}|pLDDT_{seq.mean_plddt:.1f}"
                        f.write(f"{header}\n{seq.sequence}\n")
                
                # 为每个类别创建详细信息文件
                info_file = docking_dir / f'{category}_details.csv'
                with open(info_file, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow(['Seq_ID', 'Sequence', 'Target', 'Dual_Potential', 
                                   'Final_Score', 'pLDDT', 'PDB_Path', 'Recommended_Docking'])
                    
                    for seq in seqs:
                        # 推荐对接策略
                        if seq.dual_target_potential in ['high', 'medium']:
                            recommended = 'IL23R+TNFR1 (dual)'
                        elif seq.dual_target_potential == 'exploratory':
                            recommended = 'IL23R+TNFR1 (exploratory)'
                        else:
                            recommended = f'{seq.target} (single)'
                        
                        writer.writerow([
                            seq.seq_id, seq.sequence, seq.target, seq.dual_target_potential,
                            f'{seq.final_score:.4f}', f'{seq.mean_plddt:.2f}', 
                            seq.pdb_path or 'N/A', recommended
                        ])
        
        # 创建分子对接指南
        guide_file = docking_dir / 'Phase3_Docking_Strategy.md'
        dual_high = len([s for s in sequences if s.dual_target_potential == 'high'])
        dual_medium = len([s for s in sequences if s.dual_target_potential == 'medium'])
        dual_exploratory = len([s for s in sequences if s.dual_target_potential == 'exploratory'])
        single_excellent = len([s for s in sequences if s.dual_target_potential == 'single'])
        
        with open(guide_file, 'w', encoding='utf-8') as f:
            f.write(f"""# Phase 3: 分子对接策略指南

## 筛选结果概览
总序列数: {len(sequences)}
- 高潜力双靶点: {dual_high} 个 ({dual_high/len(sequences)*100:.1f}%)
- 中等潜力双靶点: {dual_medium} 个 ({dual_medium/len(sequences)*100:.1f}%)
- 探索性双靶点: {dual_exploratory} 个 ({dual_exploratory/len(sequences)*100:.1f}%)
- 优秀单靶点: {single_excellent} 个 ({single_excellent/len(sequences)*100:.1f}%)

## 对接优先级策略

### 1. 高优先级双靶点验证 ({dual_high}个)
- 文件: `dual_high_priority.fasta`
- 对接方案: 同时对接IL-23R(PDB: 5MZV)和TNFR1
- 预期结果: 对两个靶点都有良好结合亲和力
- 成功标准: 结合能 < -8.0 kcal/mol (both targets)

### 2. 中等优先级验证 ({dual_medium}个)
- 文件: `dual_medium_priority.fasta`  
- 对接方案: 交叉对接验证
- 预期结果: 至少一个靶点强结合，另一个中等结合
- 成功标准: 一个 < -8.0, 另一个 < -6.0 kcal/mol

### 3. 探索性候选 ({dual_exploratory}个)
- 文件: `dual_exploratory.fasta`
- 对接方案: 批量筛选，重点关注意外发现
- 预期结果: 可能的双靶点惊喜
- 成功标准: 任何形式的有效双靶点结合

### 4. 单靶点对照组 ({single_excellent}个)
- 文件: `single_target_excellent.fasta`
- 对接方案: 各自原始靶点高精度对接
- 预期结果: 高亲和力单靶点结合
- 成功标准: 结合能 < -9.0 kcal/mol

## 计算资源分配建议
- GPU时间: 高优先级40%, 中等30%, 探索性20%, 单靶点10%
- 预计总时间: 5-7天 (4xRTX4090)
- 并行策略: 按类别并行处理

## 成功筛选目标
从{len(sequences)}个候选中筛选出:
- 20-30个验证的双靶点肽
- 20-30个高亲和力单靶点肽
- 总计50个进入分子动力学模拟

## 关键受体结构
- IL-23R: PDB 5MZV (IL-23与IL-23R复合体)
- TNFR1: 推荐使用TNFR1 CRDs结构
- 对接软件: 建议AutoDock Vina + Glide组合验证

## 质量控制
- 所有结合能 < -5.0 kcal/mol的候选都应保留
- 特别关注结构互补性和氢键网络
- 记录所有意外的高亲和力结合

---
文件生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
""")
        
        print(f"🎯 分子对接准备文件已保存到: {docking_dir}")
    
    def _copy_structure_files(self, sequences: List[SequenceWithStructure], output_dir: Path):
        """复制结构文件到对接目录"""
        struct_dir = output_dir / 'phase3_docking_input' / 'structures'
        struct_dir.mkdir(parents=True, exist_ok=True)
        
        print("📂 复制结构文件到对接目录...")
        
        copied = 0
        for seq in tqdm(sequences, desc="复制结构文件"):
            if seq.pdb_path and Path(seq.pdb_path).exists():
                src_path = Path(seq.pdb_path)
                dst_name = f"{seq.seq_id}_{seq.dual_target_potential}_pLDDT{seq.mean_plddt:.0f}.pdb"
                dst_path = struct_dir / dst_name
                
                try:
                    shutil.copy2(src_path, dst_path)
                    copied += 1
                except Exception as e:
                    print(f"⚠️  复制 {src_path} 失败: {e}")
        
        print(f"✅ 成功复制 {copied} 个结构文件")

# ================== 命令行工具（保持不变）==================
def create_colabfold_script(sequences_file: Path, output_dir: Path):
    """创建ColabFold运行脚本"""
    cache_dir = sequences_file.parent / "colabfold_cache"
    
    script_content = f"""#!/bin/bash
# ColabFold运行脚本 - 保守版本
echo "🧬 开始ColabFold结构预测..."

mkdir -p {output_dir}
mkdir -p {cache_dir}

colabfold_batch {sequences_file} {output_dir} \\
    --data {cache_dir} \\
    --num-models 1 \\
    --num-recycle 3 \\
    --model-type alphafold2_ptm \\
    --stop-at-score 30

echo "✅ ColabFold预测完成!"
echo "⏭️ 下一步运行: python phase2_optimized.py --mode filter"
"""
    
    script_file = sequences_file.parent / 'run_colabfold_conservative.sh'
    with open(script_file, 'w') as f:
        f.write(script_content)
    script_file.chmod(0o755)
    
    print(f"📜 ColabFold脚本已创建: {script_file}")

# ================== 主程序 ==================
def main():
    """主程序"""
    parser = argparse.ArgumentParser(description='Phase 2: 保守双靶点抗炎肽筛选系统')
    parser.add_argument('--mode', choices=['prepare', 'analyze', 'filter'], default='prepare')
    parser.add_argument('--final-n', type=int, default=200)
    parser.add_argument('--plddt-threshold', type=float, default=30.0)
    parser.add_argument('--results-dir', type=str, default='alphafold2_results')
    parser.add_argument('--debug', action='store_true')
    
    args = parser.parse_args()
    
    print("🧬 Phase 2: 保守双靶点抗炎肽筛选系统启动")
    print("=" * 60)
    print("目标: 从500个候选中筛选200个高质量序列用于分子对接")
    
    config = Phase2Config()
    config.plddt_threshold = args.plddt_threshold
    config.alphafold2_results_dir = args.results_dir
    config.final_n = args.final_n
    
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        if args.mode == 'prepare':
            print("\n📋 模式: 准备AlphaFold2输入")
            
            phase1_fasta = Path(config.phase1_dir) / config.phase1_fasta
            if not phase1_fasta.exists():
                print(f"❌ Phase 1 FASTA文件不存在: {phase1_fasta}")
                return
            
            af2_input_dir = output_dir / 'alphafold2_input'
            af2_input_dir.mkdir(exist_ok=True)
            
            input_fasta = af2_input_dir / 'sequences_for_alphafold2.fasta'
            shutil.copy2(phase1_fasta, input_fasta)
            
            create_colabfold_script(input_fasta, af2_input_dir / 'results')
            
            print(f"✅ AlphaFold2输入已准备完成")
            print(f"🚀 运行ColabFold: bash {af2_input_dir}/run_colabfold_conservative.sh")
            
        elif args.mode == 'analyze':
            print("\n📊 模式: 分析AlphaFold2结果")
            
            af2_parser = AlphaFold2Parser(config)
            results_dir = Path(config.alphafold2_results_dir)
            af2_results = af2_parser.parse_colabfold_results(results_dir)
            
            if not af2_results:
                print(f"❌ 未找到AlphaFold2结果: {results_dir}")
                return
            
            integrator = SequenceStructureIntegrator(config)
            phase1_data = integrator.load_phase1_data()
            sequences = integrator.integrate_data(phase1_data, af2_results)
            
            analyzer = ResultAnalyzer(config)
            analyzer.generate_analysis_report(sequences, output_dir)
            
            print(f"✅ 分析完成，共处理 {len(sequences)} 个序列")
            
        elif args.mode == 'filter':
            print("\n🎯 模式: 保守筛选流程")
            
            # 1. 解析AF2结果
            print("\n📊 步骤 1: 解析AlphaFold2结果")
            af2_parser = AlphaFold2Parser(config)
            results_dir = Path(config.alphafold2_results_dir)
            af2_results = af2_parser.parse_colabfold_results(results_dir)
            
            if not af2_results:
                print(f"❌ 未找到AlphaFold2结果: {results_dir}")
                return
            
            # 2. 整合数据
            print("\n🔗 步骤 2: 整合序列与结构数据")
            integrator = SequenceStructureIntegrator(config)
            phase1_data = integrator.load_phase1_data()
            sequences = integrator.integrate_data(phase1_data, af2_results)
            
            # 3. 保守筛选
            print("\n🎯 步骤 3: 保守双靶点筛选")
            filter_engine = ConservativePhase2Filter(config)
            
            sequences = filter_engine.evaluate_dual_target_potential(sequences)
            sequences = filter_engine.calculate_final_scores(sequences)
            sequences = filter_engine.filter_by_structure_quality(sequences)
            final_sequences = filter_engine.conservative_final_selection(sequences)
            
            # 4. 分析与可视化
            print("\n📊 步骤 4: 生成分析报告")
            analyzer = ResultAnalyzer(config)
            analyzer.generate_analysis_report(final_sequences, output_dir)
            
            # 5. 保存结果
            print("\n💾 步骤 5: 保存最终结果")
            output_manager = Phase2OutputManager(config)
            output_manager.save_final_results(final_sequences, output_dir)
            
            # 6. 总结报告
            print("\n" + "=" * 60)
            print(f"🎉 Phase 2 保守筛选完成！")
            print(f"📁 结果保存在: {output_dir}")
            
            if final_sequences:
                # 筛选统计
                print(f"\n📊 筛选结果统计:")
                print(f"   • 输入序列: {len(sequences)}")
                print(f"   • 输出序列: {len(final_sequences)}")
                print(f"   • 通过率: {len(final_sequences)/len(sequences)*100:.1f}%")
                
                # 双靶点统计
                potential_stats = Counter(seq.dual_target_potential for seq in final_sequences)
                print(f"\n🎯 双靶点潜力分布:")
                for potential, count in potential_stats.items():
                    print(f"   • {potential}: {count} ({count/len(final_sequences)*100:.1f}%)")
                
                # 选择类别统计
                category_stats = Counter(seq.selection_category for seq in final_sequences)
                print(f"\n📋 选择类别分布:")
                for category, count in category_stats.items():
                    print(f"   • {category}: {count}")
                
                # 质量统计
                valid_plddt = [seq.mean_plddt for seq in final_sequences if seq.mean_plddt > 0]
                avg_plddt = np.mean(valid_plddt) if valid_plddt else 0
                high_quality = len([s for s in final_sequences if s.mean_plddt >= 50])
                
                print(f"\n🏆 结构质量统计:")
                print(f"   • 平均pLDDT: {avg_plddt:.2f}")
                print(f"   • 高质量结构(pLDDT≥50): {high_quality} ({high_quality/len(final_sequences)*100:.1f}%)")
                
                quality_stats = Counter(seq.structure_quality for seq in final_sequences)
                print(f"   • 质量分布: {dict(quality_stats)}")
                
                # Top双靶点候选
                dual_candidates = [seq for seq in final_sequences if seq.dual_target_potential in ['high', 'medium', 'exploratory']]
                print(f"\n🔍 Top 5双靶点候选:")
                for i, seq in enumerate(dual_candidates[:5], 1):
                    print(f"   {i}. {seq.seq_id} ({seq.dual_target_potential}) - {seq.sequence}")
                    print(f"      评分: {seq.final_score:.3f}, pLDDT: {seq.mean_plddt:.1f}")
                    print(f"      模体: {', '.join(seq.conserved_motifs[:3]) if seq.conserved_motifs else '无'}")
                
                print(f"\n🚀 Phase 3分子对接已准备就绪！")
                print(f"   📂 对接文件: {output_dir}/phase3_docking_input/")
                print(f"   📋 对接策略: {output_dir}/phase3_docking_input/Phase3_Docking_Strategy.md")
                print(f"   📄 结果文件: {output_dir}/{config.get_output_prefix()}.*")
                
                print(f"\n📝 建议的下一步:")
                print(f"   • 优先对接高潜力双靶点候选({len([s for s in final_sequences if s.dual_target_potential == 'high'])}个)")
                print(f"   • 交叉验证中等潜力候选({len([s for s in final_sequences if s.dual_target_potential == 'medium'])}个)")
                print(f"   • 保留单靶点候选作为质量对照({len([s for s in final_sequences if s.dual_target_potential == 'single'])}个)")
                print(f"   • 目标：筛选出50个候选进入分子动力学模拟")
            else:
                print("⚠️  没有序列通过筛选，请检查筛选参数")
            
    except Exception as e:
        print(f"❌ 程序执行出错: {e}")
        if args.debug:
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()