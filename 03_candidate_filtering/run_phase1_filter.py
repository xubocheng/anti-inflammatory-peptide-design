#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ProteinMPNN序列筛选与排序系统
目标：从多个ProteinMPNN输出中筛选Top 100高质量抗炎肽候选序列

作者：AI辅助蛋白质设计流程
用途：M3阶段 - 序列亲和力优化前的筛选工作
"""

import os
import re
import json
import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

# 尝试导入可选的可视化库
try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("⚠️  matplotlib未安装，将跳过可视化功能")

def minmax_scale(data):
    """简单的MinMax归一化函数，替代sklearn"""
    data = np.array(data)
    if len(data) <= 1:
        return np.ones_like(data) * 0.5
    min_val = np.min(data)
    max_val = np.max(data)
    if max_val == min_val:
        return np.ones_like(data) * 0.5
    return (data - min_val) / (max_val - min_val)

class ProteinMPNNSequenceFilter:
    """ProteinMPNN序列筛选与排序主类"""
    
    def __init__(self, output_dir: str = "results"):
        """初始化筛选器"""
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # ProteinMPNN输出目录配置
        self.source_dirs = {
            "outputs/proteinmpnn/": "基础版本",
            "outputs/proteinmpnn_constrained/": "约束版本", 
            "outputs/proteinmpnn_soluble/": "可溶性版本",
            "outputs/proteinmpnn_anti_inflammatory/": "抗炎特异性版本",
            "outputs/proteinmpnn_short_peptides/": "短肽版本"
        }
        
        # 评分权重配置
        self.weights = {
            'mpnn_score': 0.40,
            'aip_features': 0.35, 
            'sequence_quality': 0.15,
            'target_balance': 0.10
        }
        
        # 抗炎肽氨基酸偏好（基于文献）
        self.aa_preferences = {
            'L': 1.2, 'R': 1.1, 'S': 1.0, 'Y': 1.0, 'K': 1.0,
            'F': 0.9, 'W': 0.8, 'I': 0.7, 'T': 0.7, 'N': 0.6,
            'E': 0.6, 'Q': 0.5, 'H': 0.4, 'A': 0.3, 'V': 0.2,
            'D': 0.0, 'G': 0.0, 'P': -0.6, 'M': -0.8, 'C': -1.2
        }
        
        # 抗炎肽关键序列模体
        self.key_motifs = ['SLS', 'LKL', 'LRL', 'LSL', 'RLR', 'YLY']
        
        # 氨基酸分类
        self.hydrophobic_aa = set('AILMFPWV')
        self.positive_aa = set('RK')
        self.polar_aa = set('STYNQH')
        
        # 存储解析的序列数据
        self.sequences_data = []
        self.processed_data = None
        
    def parse_proteinmpnn_outputs(self) -> List[Dict]:
        """解析所有ProteinMPNN输出文件"""
        print("🔍 开始解析ProteinMPNN输出文件...")
        
        all_sequences = []
        seq_counter = 0
        
        for source_dir, description in self.source_dirs.items():
            source_path = Path(source_dir)
            
            if not source_path.exists():
                print(f"⚠️  {source_dir} 不存在，跳过")
                continue
                
            print(f"📂 处理 {description}: {source_dir}")
            
            # 查找FASTA文件
            fasta_files = list(source_path.rglob("*.fasta")) + list(source_path.rglob("*.fa"))
            
            for fasta_file in fasta_files:
                sequences = self._parse_fasta_file(fasta_file, source_dir, description)
                all_sequences.extend(sequences)
                seq_counter += len(sequences)
                
        print(f"✅ 总共解析了 {seq_counter} 条序列")
        self.sequences_data = all_sequences
        return all_sequences
    
    def _parse_fasta_file(self, fasta_file: Path, source_dir: str, source_desc: str) -> List[Dict]:
        """解析单个FASTA文件"""
        sequences = []
        
        try:
            with open(fasta_file, 'r') as f:
                current_seq = ""
                current_header = ""
                
                for line in f:
                    line = line.strip()
                    if line.startswith('>'):
                        # 处理前一条序列
                        if current_seq and current_header:
                            seq_data = self._extract_sequence_info(
                                current_header, current_seq, source_dir, source_desc, fasta_file
                            )
                            if seq_data:
                                sequences.append(seq_data)
                        
                        current_header = line
                        current_seq = ""
                    else:
                        current_seq += line
                
                # 处理最后一条序列
                if current_seq and current_header:
                    seq_data = self._extract_sequence_info(
                        current_header, current_seq, source_dir, source_desc, fasta_file
                    )
                    if seq_data:
                        sequences.append(seq_data)
                        
        except Exception as e:
            print(f"❌ 解析文件 {fasta_file} 时出错: {e}")
            
        return sequences
    
    def _extract_sequence_info(self, header: str, sequence: str, source_dir: str, 
                             source_desc: str, file_path: Path) -> Dict:
        """从FASTA头部提取序列信息"""
        # 基本信息
        seq_info = {
            'seq_id': f"{file_path.stem}_{len(self.sequences_data)}",
            'sequence': sequence,
            'source': source_desc,
            'source_path': str(source_dir),
            'file_path': str(file_path),
            'length': len(sequence),
            'header': header
        }
        
        # 从文件路径推断靶点类型
        path_str = str(file_path).lower()
        if 'il23r' in path_str or 'il-23r' in path_str:
            seq_info['target'] = 'IL23R'
        elif 'tnfr' in path_str or 'tnf' in path_str:
            seq_info['target'] = 'TNFR1'
        else:
            seq_info['target'] = 'Unknown'
        
        # 从header中提取ProteinMPNN评分信息
        try:
            # 常见的ProteinMPNN header格式解析
            if 'score=' in header:
                score_match = re.search(r'score=([-\d.]+)', header)
                if score_match:
                    seq_info['mpnn_score'] = float(score_match.group(1))
            
            if 'global_score=' in header:
                score_match = re.search(r'global_score=([-\d.]+)', header)
                if score_match:
                    seq_info['mpnn_score'] = float(score_match.group(1))
            
            if 'T=' in header:
                temp_match = re.search(r'T=([\d.]+)', header)
                if temp_match:
                    seq_info['temperature'] = float(temp_match.group(1))
                    
        except:
            pass
        
        # 设置默认值
        seq_info.setdefault('mpnn_score', 0.0)
        seq_info.setdefault('temperature', 0.1)
        seq_info.setdefault('confidence', 1.0)
        
        return seq_info
    
    def calculate_aip_features_score(self, sequence: str) -> Dict[str, float]:
        """计算抗炎肽特征评分"""
        seq_len = len(sequence)
        if seq_len == 0:
            return {'aip_score': 0.0, 'details': {}}
        
        # 1. 氨基酸偏好评分
        aa_preference_score = sum(self.aa_preferences.get(aa, 0) for aa in sequence) / seq_len
        
        # 2. 疏水氨基酸比例 (目标: ≥1个疏水AA，理想50-70%)
        hydrophobic_count = sum(1 for aa in sequence if aa in self.hydrophobic_aa)
        hydrophobic_ratio = hydrophobic_count / seq_len
        hydrophobic_score = min(hydrophobic_ratio / 0.6, 1.0)  # 60%为最佳
        
        # 3. 正电荷氨基酸比例 (目标: 25-50%)
        positive_count = sum(1 for aa in sequence if aa in self.positive_aa)
        positive_ratio = positive_count / seq_len
        if 0.25 <= positive_ratio <= 0.50:
            positive_score = 1.0
        else:
            positive_score = max(0, 1 - abs(positive_ratio - 0.375) / 0.375)
        
        # 4. 极性氨基酸比例 (目标: 25-75%)
        polar_count = sum(1 for aa in sequence if aa in self.polar_aa)
        polar_ratio = polar_count / seq_len
        if 0.25 <= polar_ratio <= 0.75:
            polar_score = 1.0
        else:
            polar_score = max(0, 1 - abs(polar_ratio - 0.5) / 0.5)
        
        # 5. 关键模体检测
        motif_count = sum(1 for motif in self.key_motifs if motif in sequence)
        motif_score = min(motif_count / 2.0, 1.0)  # 2个模体为满分
        
        # 6. 序列长度偏好 (9-25 AA，短肽优先)
        if 9 <= seq_len <= 15:
            length_score = 1.0  # 短肽优先
        elif 16 <= seq_len <= 25:
            length_score = 0.8  # 中肽次优
        else:
            length_score = max(0, 0.5 - abs(seq_len - 17) / 34)
        
        # 综合AIP特征评分
        aip_score = (
            aa_preference_score * 0.3 +
            hydrophobic_score * 0.2 +
            positive_score * 0.2 +
            polar_score * 0.15 +
            motif_score * 0.1 +
            length_score * 0.05
        )
        
        details = {
            'aa_preference': aa_preference_score,
            'hydrophobic_ratio': hydrophobic_ratio,
            'positive_ratio': positive_ratio,
            'polar_ratio': polar_ratio,
            'motif_count': motif_count,
            'length_score': length_score
        }
        
        return {'aip_score': aip_score, 'details': details}
    
    def calculate_sequence_quality_score(self, sequence: str) -> Dict[str, float]:
        """计算序列质量评分"""
        seq_len = len(sequence)
        if seq_len == 0:
            return {'quality_score': 0.0, 'details': {}}
        
        # 1. 序列复杂度评分
        aa_counts = Counter(sequence)
        entropy = -sum((count/seq_len) * np.log2(count/seq_len) 
                      for count in aa_counts.values() if count > 0)
        max_entropy = np.log2(min(20, seq_len))  # 理论最大熵
        complexity_score = entropy / max_entropy if max_entropy > 0 else 0
        
        # 2. 重复序列检测
        max_repeat = 1
        for i in range(seq_len - 1):
            current_repeat = 1
            for j in range(i + 1, seq_len):
                if sequence[j] == sequence[i]:
                    current_repeat += 1
                else:
                    break
            max_repeat = max(max_repeat, current_repeat)
        
        repeat_score = max(0, 1 - (max_repeat - 2) / seq_len)
        
        # 3. 问题氨基酸比例
        problem_aa = set('PMC')  # 脯氨酸、甲硫氨酸、半胱氨酸
        problem_ratio = sum(1 for aa in sequence if aa in problem_aa) / seq_len
        problem_score = max(0, 1 - problem_ratio / 0.2)  # 20%以上问题AA扣分
        
        # 4. 可溶性预测 (简化版本)
        # 基于带电氨基酸和极性氨基酸比例
        charged_aa = set('DEKR')
        charged_ratio = sum(1 for aa in sequence if aa in charged_aa) / seq_len
        polar_ratio = sum(1 for aa in sequence if aa in self.polar_aa) / seq_len
        solubility_score = min((charged_ratio + polar_ratio) / 0.6, 1.0)
        
        # 综合质量评分
        quality_score = (
            complexity_score * 0.3 +
            repeat_score * 0.3 +
            problem_score * 0.2 +
            solubility_score * 0.2
        )
        
        details = {
            'complexity': complexity_score,
            'repeat_penalty': 1 - repeat_score,
            'problem_aa_ratio': problem_ratio,
            'solubility': solubility_score
        }
        
        return {'quality_score': quality_score, 'details': details}
    
    def calculate_comprehensive_scores(self) -> pd.DataFrame:
        """计算所有序列的综合评分"""
        print("📊 开始计算综合评分...")
        
        processed_sequences = []
        
        for seq_data in self.sequences_data:
            sequence = seq_data['sequence']
            
            # 计算各项评分
            aip_result = self.calculate_aip_features_score(sequence)
            quality_result = self.calculate_sequence_quality_score(sequence)
            
            # 整合评分数据
            processed_seq = seq_data.copy()
            processed_seq.update({
                'aip_score': aip_result['aip_score'],
                'quality_score': quality_result['quality_score'],
                'aip_details': aip_result['details'],
                'quality_details': quality_result['details']
            })
            
            processed_sequences.append(processed_seq)
        
        # 转换为DataFrame
        df = pd.DataFrame(processed_sequences)
        
        # 归一化ProteinMPNN评分 (负对数概率，越小越好)
        if 'mpnn_score' in df.columns and len(df) > 1:
            # 对于负对数概率，我们需要反转：越小的分数越好
            mpnn_scores = df['mpnn_score'].values
            # 使用负值使得越小的原始分数得到越高的归一化分数
            df['mpnn_score_normalized'] = minmax_scale(-mpnn_scores)
        else:
            df['mpnn_score_normalized'] = 0.5
        
        # 归一化其他评分
        for col in ['aip_score', 'quality_score']:
            if col in df.columns and len(df) > 1:
                df[f'{col}_normalized'] = minmax_scale(df[col].values)
            else:
                df[f'{col}_normalized'] = 0.5
        
        # 计算靶点平衡评分
        target_counts = df['target'].value_counts()
        total_seqs = len(df)
        
        def target_balance_score(target):
            if target == 'Unknown':
                return 0.3
            target_ratio = target_counts.get(target, 0) / total_seqs
            # 理想比例是50%-50%，越接近越好
            return max(0, 1 - abs(target_ratio - 0.5) / 0.5)
        
        df['target_balance_score'] = df['target'].apply(target_balance_score)
        
        # 计算综合评分
        df['composite_score'] = (
            df['mpnn_score_normalized'] * self.weights['mpnn_score'] +
            df['aip_score_normalized'] * self.weights['aip_features'] +
            df['quality_score_normalized'] * self.weights['sequence_quality'] +
            df['target_balance_score'] * self.weights['target_balance']
        )
        
        # 按综合评分排序
        df = df.sort_values('composite_score', ascending=False).reset_index(drop=True)
        
        self.processed_data = df
        print(f"✅ 完成 {len(df)} 条序列的综合评分")
        
        return df
    
    def remove_redundancy(self, df: pd.DataFrame, similarity_threshold: float = 0.8) -> pd.DataFrame:
        """去除冗余序列"""
        print(f"🔄 开始去冗余处理 (相似度阈值: {similarity_threshold})...")
        
        def sequence_similarity(seq1: str, seq2: str) -> float:
            """计算序列相似度"""
            if len(seq1) == 0 or len(seq2) == 0:
                return 0.0
            
            matches = sum(1 for a, b in zip(seq1, seq2) if a == b)
            return matches / max(len(seq1), len(seq2))
        
        # 按评分排序，保留高分序列
        df_sorted = df.sort_values('composite_score', ascending=False).copy()
        
        keep_indices = []
        removed_count = 0
        
        for i, row in df_sorted.iterrows():
            current_seq = row['sequence']
            is_redundant = False
            
            # 与已保留的序列比较
            for keep_idx in keep_indices:
                keep_seq = df_sorted.loc[keep_idx, 'sequence']
                similarity = sequence_similarity(current_seq, keep_seq)
                
                if similarity >= similarity_threshold:
                    is_redundant = True
                    removed_count += 1
                    break
            
            if not is_redundant:
                keep_indices.append(i)
        
        result_df = df_sorted.loc[keep_indices].reset_index(drop=True)
        
        print(f"✅ 去冗余完成: 保留 {len(result_df)} 条序列，移除 {removed_count} 条冗余序列")
        
        return result_df
    
    def ensure_diversity(self, df: pd.DataFrame, target_count: int = 100) -> pd.DataFrame:
        """确保序列多样性"""
        print(f"🎯 确保序列多样性，目标数量: {target_count}")
        
        if len(df) <= target_count:
            print(f"⚠️  当前序列数 ({len(df)}) 少于目标数量，返回所有序列")
            return df
        
        selected_sequences = []
        
        # 1. 确保靶点平衡 (50%-50%)
        il23r_seqs = df[df['target'] == 'IL23R'].copy()
        tnfr1_seqs = df[df['target'] == 'TNFR1'].copy()
        
        target_per_type = target_count // 2
        
        # 从每个靶点类型选择最高分的序列
        if len(il23r_seqs) > 0:
            selected_il23r = il23r_seqs.head(min(target_per_type, len(il23r_seqs)))
            selected_sequences.append(selected_il23r)
            
        if len(tnfr1_seqs) > 0:
            selected_tnfr1 = tnfr1_seqs.head(min(target_per_type, len(tnfr1_seqs)))
            selected_sequences.append(selected_tnfr1)
        
        # 2. 如果某个靶点不足，从另一个靶点补充
        current_count = sum(len(df) for df in selected_sequences)
        if current_count < target_count:
            remaining = target_count - current_count
            other_seqs = df[~df.index.isin(pd.concat(selected_sequences, ignore_index=True).index)]
            if len(other_seqs) > 0:
                additional = other_seqs.head(remaining)
                selected_sequences.append(additional)
        
        # 合并结果
        if selected_sequences:
            result_df = pd.concat(selected_sequences, ignore_index=True)
            result_df = result_df.sort_values('composite_score', ascending=False).reset_index(drop=True)
        else:
            result_df = df.head(target_count).copy()
        
        print(f"✅ 多样性确保完成: 选择了 {len(result_df)} 条序列")
        
        # 打印靶点分布
        target_dist = result_df['target'].value_counts()
        print("📊 最终靶点分布:")
        for target, count in target_dist.items():
            print(f"   {target}: {count} ({count/len(result_df)*100:.1f}%)")
        
        return result_df
    
    def generate_quality_report(self, df: pd.DataFrame) -> Dict:
        """生成质量分析报告"""
        print("📋 生成质量分析报告...")
        
        report = {
            'summary': {
                'total_sequences': len(self.sequences_data),
                'final_selected': len(df),
                'selection_rate': len(df) / len(self.sequences_data) * 100,
                'average_composite_score': df['composite_score'].mean(),
                'score_std': df['composite_score'].std()
            },
            'target_distribution': df['target'].value_counts().to_dict(),
            'length_distribution': {
                'min': int(df['length'].min()),
                'max': int(df['length'].max()),
                'mean': float(df['length'].mean()),
                'std': float(df['length'].std())
            },
            'source_distribution': df['source'].value_counts().to_dict(),
            'score_components': {
                'mpnn_score_avg': float(df['mpnn_score_normalized'].mean()),
                'aip_score_avg': float(df['aip_score_normalized'].mean()),
                'quality_score_avg': float(df['quality_score_normalized'].mean()),
                'target_balance_avg': float(df['target_balance_score'].mean())
            }
        }
        
        return report
    
    def create_visualizations(self, df: pd.DataFrame):
        """创建可视化图表"""
        if not HAS_MATPLOTLIB:
            print("⚠️  跳过可视化功能 (matplotlib未安装)")
            return
            
        print("📈 创建可视化图表...")
        
        try:
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            fig.suptitle('ProteinMPNN序列筛选分析报告', fontsize=16)
            
            # 1. 综合评分分布
            axes[0,0].hist(df['composite_score'], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
            axes[0,0].set_title('综合评分分布')
            axes[0,0].set_xlabel('综合评分')
            axes[0,0].set_ylabel('序列数量')
            axes[0,0].axvline(df['composite_score'].mean(), color='red', linestyle='--', label=f'均值: {df["composite_score"].mean():.3f}')
            axes[0,0].legend()
            
            # 2. 序列长度分布
            axes[0,1].hist(df['length'], bins=20, alpha=0.7, color='lightgreen', edgecolor='black')
            axes[0,1].set_title('序列长度分布')
            axes[0,1].set_xlabel('序列长度 (氨基酸数)')
            axes[0,1].set_ylabel('序列数量')
            
            # 3. 靶点分布
            target_counts = df['target'].value_counts()
            axes[0,2].pie(target_counts.values, labels=target_counts.index, autopct='%1.1f%%', startangle=90)
            axes[0,2].set_title('靶点分布')
            
            # 4. 评分组件对比
            score_components = ['mpnn_score_normalized', 'aip_score_normalized', 'quality_score_normalized', 'target_balance_score']
            component_means = [df[col].mean() for col in score_components]
            component_labels = ['ProteinMPNN', 'AIP特征', '序列质量', '靶点平衡']
            
            bars = axes[1,0].bar(component_labels, component_means, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
            axes[1,0].set_title('各评分组件平均值')
            axes[1,0].set_ylabel('归一化评分')
            axes[1,0].tick_params(axis='x', rotation=45)
            
            # 在柱子上添加数值标签
            for bar, mean in zip(bars, component_means):
                height = bar.get_height()
                axes[1,0].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                              f'{mean:.3f}', ha='center', va='bottom')
            
            # 5. 来源分布
            source_counts = df['source'].value_counts()
            axes[1,1].barh(range(len(source_counts)), source_counts.values, color='orange', alpha=0.7)
            axes[1,1].set_yticks(range(len(source_counts)))
            axes[1,1].set_yticklabels(source_counts.index)
            axes[1,1].set_title('序列来源分布')
            axes[1,1].set_xlabel('序列数量')
            
            # 6. Top 20序列的评分热图
            top20 = df.head(20)
            score_matrix = top20[['mpnn_score_normalized', 'aip_score_normalized', 'quality_score_normalized', 'target_balance_score']].values
            
            im = axes[1,2].imshow(score_matrix.T, cmap='YlOrRd', aspect='auto')
            axes[1,2].set_title('Top 20序列评分热图')
            axes[1,2].set_xlabel('序列排名')
            axes[1,2].set_ylabel('评分组件')
            axes[1,2].set_yticks(range(4))
            axes[1,2].set_yticklabels(['MPNN', 'AIP', '质量', '平衡'])
            
            # 添加颜色条
            plt.colorbar(im, ax=axes[1,2])
            
            plt.tight_layout()
            
            # 保存图表
            output_path = self.output_dir / "sequence_analysis_report.png"
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"✅ 可视化图表已保存: {output_path}")
            
        except Exception as e:
            print(f"⚠️  可视化创建失败: {e}")
            print("📊 将继续执行其他分析步骤...")
    
    def save_results(self, df: pd.DataFrame, report: Dict):
        """保存筛选结果"""
        print("💾 保存筛选结果...")
        
        # 1. 保存Top 100序列CSV
        csv_path = self.output_dir / "top100_sequences.csv"
        df.to_csv(csv_path, index=False, encoding='utf-8')
        print(f"✅ 序列数据已保存: {csv_path}")
        
        # 2. 保存FASTA格式
        fasta_path = self.output_dir / "top100_sequences.fasta"
        with open(fasta_path, 'w') as f:
            for idx, row in df.iterrows():
                header = f">{row['seq_id']}|score={row['composite_score']:.4f}|target={row['target']}|len={row['length']}|source={row['source']}"
                f.write(f"{header}\n{row['sequence']}\n")
        print(f"✅ FASTA文件已保存: {fasta_path}")
        
        # 3. 保存质量报告JSON
        report_path = self.output_dir / "quality_report.json"
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"✅ 质量报告已保存: {report_path}")
        
        # 4. 保存详细分析结果
        detailed_path = self.output_dir / "detailed_analysis.csv"
        
        # 展开详细信息
        detailed_df = df.copy()
        
        # 添加AIP特征详情
        if 'aip_details' in df.columns:
            aip_details_df = pd.json_normalize(df['aip_details'])
            aip_details_df.columns = [f'aip_{col}' for col in aip_details_df.columns]
            detailed_df = pd.concat([detailed_df, aip_details_df], axis=1)
        
        # 添加质量详情
        if 'quality_details' in df.columns:
            quality_details_df = pd.json_normalize(df['quality_details'])
            quality_details_df.columns = [f'quality_{col}' for col in quality_details_df.columns]
            detailed_df = pd.concat([detailed_df, quality_details_df], axis=1)
        
        detailed_df.to_csv(detailed_path, index=False, encoding='utf-8')
        print(f"✅ 详细分析已保存: {detailed_path}")
        
        # 5. 生成简要统计摘要
        summary_path = self.output_dir / "summary.txt"
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write("ProteinMPNN序列筛选结果摘要\n")
            f.write("=" * 40 + "\n\n")
            f.write(f"总处理序列数: {report['summary']['total_sequences']}\n")
            f.write(f"最终筛选序列数: {report['summary']['final_selected']}\n")
            f.write(f"筛选比例: {report['summary']['selection_rate']:.2f}%\n")
            f.write(f"平均综合评分: {report['summary']['average_composite_score']:.4f}\n\n")
            
            f.write("靶点分布:\n")
            for target, count in report['target_distribution'].items():
                f.write(f"  {target}: {count}\n")
            f.write(f"\n序列长度范围: {report['length_distribution']['min']}-{report['length_distribution']['max']} AA\n")
            f.write(f"平均长度: {report['length_distribution']['mean']:.1f} AA\n")
        
        print(f"✅ 摘要报告已保存: {summary_path}")
    
    def run_filtering_pipeline(self, target_count: int = 100, similarity_threshold: float = 0.8) -> pd.DataFrame:
        """运行完整的筛选流程"""
        print("🚀 开始ProteinMPNN序列筛选流程")
        print("=" * 50)
        
        # 步骤1: 解析所有输出
        if not self.sequences_data:
            self.parse_proteinmpnn_outputs()
        
        if len(self.sequences_data) == 0:
            raise ValueError("❌ 没有找到任何序列数据，请检查输入目录")
        
        # 步骤2: 计算综合评分
        df = self.calculate_comprehensive_scores()
        
        # 步骤3: 去冗余处理
        df_dedup = self.remove_redundancy(df, similarity_threshold)
        
        # 步骤4: 确保多样性
        final_df = self.ensure_diversity(df_dedup, target_count)
        
        # 步骤5: 生成分析报告
        report = self.generate_quality_report(final_df)
        
        # 步骤6: 创建可视化
        self.create_visualizations(final_df)
        
        # 步骤7: 保存结果
        self.save_results(final_df, report)
        
        print("\n" + "=" * 50)
        print("🎉 筛选流程完成!")
        print(f"📊 总结果: 从 {len(self.sequences_data)} 条序列中筛选出 {len(final_df)} 条高质量候选序列")
        print(f"📁 结果保存在: {self.output_dir}")
        print("=" * 50)
        
        return final_df

# 主程序执行
if __name__ == "__main__":
    # 创建筛选器实例
    filter_system = ProteinMPNNSequenceFilter(output_dir="sequence_filtering_results")
    
    # 运行筛选流程
    try:
        top_sequences = filter_system.run_filtering_pipeline(
            target_count=100,           # 目标序列数量
            similarity_threshold=0.8    # 去冗余相似度阈值
        )
        
        print("\n🔥 筛选成功! 主要输出文件:")
        print("   📄 top100_sequences.csv - Top 100序列详细数据")
        print("   🧬 top100_sequences.fasta - FASTA格式序列文件")
        print("   📊 quality_report.json - 质量分析报告")
        print("   📈 sequence_analysis_report.png - 可视化分析图表")
        
        # 显示前5个序列
        print("\n🏆 Top 5候选序列:")
        for idx, row in top_sequences.head(5).iterrows():
            print(f"{idx+1:2d}. {row['seq_id']:20s} | 评分: {row['composite_score']:.4f} | "
                  f"靶点: {row['target']:6s} | 长度: {row['length']:2d} | 序列: {row['sequence']}")
                  
    except Exception as e:
        print(f"❌ 筛选过程中出错: {e}")
        import traceback
        traceback.print_exc()
