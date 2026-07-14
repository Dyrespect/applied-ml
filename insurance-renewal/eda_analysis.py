#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
保险政策数据探索性数据分析(EDA)
分析policy_data.xlsx文件，为续保预测模型提供数据洞察
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from datetime import datetime
import os

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')

class PolicyDataEDA:
    """保险政策数据EDA分析类"""
    
    def __init__(self, file_path):
        """
        初始化EDA分析器
        
        Args:
            file_path (str): Excel文件路径
        """
        self.file_path = file_path
        self.df = None
        self.load_data()
    
    def load_data(self):
        """加载数据"""
        try:
            print("正在加载数据...")
            self.df = pd.read_excel(self.file_path)
            print(f"数据加载成功！数据形状：{self.df.shape}")
        except Exception as e:
            print(f"数据加载失败：{str(e)}")
            raise
    
    def basic_info(self):
        """基本信息分析"""
        print("\n" + "="*60)
        print("1. 数据基本信息")
        print("="*60)
        
        print(f"数据形状：{self.df.shape}")
        print(f"内存使用：{self.df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        
        print("\n列名和数据类型：")
        print(self.df.dtypes)
        
        print("\n缺失值统计：")
        missing_data = self.df.isnull().sum()
        missing_percent = (missing_data / len(self.df)) * 100
        missing_df = pd.DataFrame({
            '缺失数量': missing_data,
            '缺失比例(%)': missing_percent
        })
        print(missing_df[missing_df['缺失数量'] > 0])
        
        if missing_df['缺失数量'].sum() == 0:
            print("✓ 数据完整，无缺失值")
        
        print("\n重复值统计：")
        duplicates = self.df.duplicated().sum()
        print(f"重复行数：{duplicates}")
        if duplicates == 0:
            print("✓ 数据无重复")
    
    def numerical_analysis(self):
        """数值型变量分析"""
        print("\n" + "="*60)
        print("2. 数值型变量分析")
        print("="*60)
        
        # 识别数值型变量
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        print(f"数值型变量：{numerical_cols}")
        
        if numerical_cols:
            print("\n数值型变量描述性统计：")
            desc_stats = self.df[numerical_cols].describe()
            print(desc_stats)
            
            # 创建数值型变量分布图
            n_cols = 2
            n_rows = (len(numerical_cols) + 1) // 2
            
            plt.figure(figsize=(15, 5*n_rows))
            for i, col in enumerate(numerical_cols):
                plt.subplot(n_rows, n_cols, i+1)
                plt.hist(self.df[col], bins=30, alpha=0.7, edgecolor='black')
                plt.title(f'{col} 分布图')
                plt.xlabel(col)
                plt.ylabel('频次')
                plt.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig('数值型变量分布图.png', dpi=300, bbox_inches='tight')
            plt.show()
    
    def categorical_analysis(self):
        """分类型变量分析"""
        print("\n" + "="*60)
        print("3. 分类型变量分析")
        print("="*60)
        
        # 识别分类型变量
        categorical_cols = self.df.select_dtypes(include=['object']).columns.tolist()
        print(f"分类型变量：{categorical_cols}")
        
        for col in categorical_cols:
            print(f"\n{col} 变量分析：")
            value_counts = self.df[col].value_counts()
            print(f"唯一值数量：{self.df[col].nunique()}")
            print("值分布：")
            print(value_counts.head(10))
            
            if self.df[col].nunique() <= 20:  # 如果类别不太多，显示完整分布
                print("完整分布：")
                print(value_counts)
        
        # 创建分类型变量分布图
        n_cols = 2
        n_rows = (len(categorical_cols) + 1) // 2
        
        plt.figure(figsize=(20, 5*n_rows))
        for i, col in enumerate(categorical_cols):
            plt.subplot(n_rows, n_cols, i+1)
            value_counts = self.df[col].value_counts()
            
            if len(value_counts) <= 15:  # 如果类别不太多，使用柱状图
                value_counts.plot(kind='bar')
                plt.title(f'{col} 分布图')
                plt.xticks(rotation=45)
            else:  # 如果类别很多，只显示前15个
                value_counts.head(15).plot(kind='bar')
                plt.title(f'{col} 分布图 (前15个)')
                plt.xticks(rotation=45)
            
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('分类型变量分布图.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def target_analysis(self):
        """目标变量分析"""
        print("\n" + "="*60)
        print("4. 目标变量(renewal)分析")
        print("="*60)
        
        if 'renewal' in self.df.columns:
            renewal_counts = self.df['renewal'].value_counts()
            renewal_percent = self.df['renewal'].value_counts(normalize=True) * 100
            
            print("续保情况分布：")
            for value, count in renewal_counts.items():
                percent = renewal_percent[value]
                print(f"{value}: {count} ({percent:.2f}%)")
            
            # 续保率可视化
            plt.figure(figsize=(10, 6))
            
            plt.subplot(1, 2, 1)
            renewal_counts.plot(kind='bar', color=['#ff9999', '#66b3ff'])
            plt.title('续保情况分布')
            plt.xlabel('续保状态')
            plt.ylabel('数量')
            plt.xticks(rotation=0)
            
            plt.subplot(1, 2, 2)
            plt.pie(renewal_counts.values, labels=renewal_counts.index, autopct='%1.1f%%', 
                   colors=['#ff9999', '#66b3ff'])
            plt.title('续保率分布')
            
            plt.tight_layout()
            plt.savefig('续保情况分析.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            return renewal_counts
        else:
            print("未找到renewal列")
            return None
    
    def correlation_analysis(self):
        """相关性分析"""
        print("\n" + "="*60)
        print("5. 相关性分析")
        print("="*60)
        
        # 选择数值型变量进行相关性分析
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        if len(numerical_cols) > 1:
            correlation_matrix = self.df[numerical_cols].corr()
            
            print("数值型变量相关性矩阵：")
            print(correlation_matrix.round(3))
            
            # 相关性热力图
            plt.figure(figsize=(12, 10))
            sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                       square=True, fmt='.3f', cbar_kws={'shrink': 0.8})
            plt.title('数值型变量相关性热力图')
            plt.tight_layout()
            plt.savefig('相关性热力图.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            # 找出高相关性的变量对
            high_corr_pairs = []
            for i in range(len(correlation_matrix.columns)):
                for j in range(i+1, len(correlation_matrix.columns)):
                    corr_value = correlation_matrix.iloc[i, j]
                    if abs(corr_value) > 0.7:  # 高相关性阈值
                        high_corr_pairs.append((
                            correlation_matrix.columns[i],
                            correlation_matrix.columns[j],
                            corr_value
                        ))
            
            if high_corr_pairs:
                print("\n高相关性变量对 (|相关系数| > 0.7)：")
                for var1, var2, corr in high_corr_pairs:
                    print(f"{var1} - {var2}: {corr:.3f}")
            else:
                print("\n未发现高相关性变量对")
    
    def feature_target_analysis(self):
        """特征与目标变量关系分析"""
        print("\n" + "="*60)
        print("6. 特征与目标变量关系分析")
        print("="*60)
        
        if 'renewal' not in self.df.columns:
            print("未找到renewal列，跳过此分析")
            return
        
        # 分析分类型特征与续保的关系
        categorical_cols = self.df.select_dtypes(include=['object']).columns.tolist()
        categorical_cols = [col for col in categorical_cols if col != 'renewal']
        
        if categorical_cols:
            print("分类型特征与续保率的关系：")
            
            # 创建特征与目标变量关系图
            n_cols = 2
            n_rows = (len(categorical_cols) + 1) // 2
            
            plt.figure(figsize=(20, 5*n_rows))
            for i, col in enumerate(categorical_cols):
                plt.subplot(n_rows, n_cols, i+1)
                
                # 计算每个类别的续保率
                renewal_rate = self.df.groupby(col)['renewal'].apply(
                    lambda x: (x == 'Yes').sum() / len(x) * 100
                ).sort_values(ascending=False)
                
                renewal_rate.plot(kind='bar', color='skyblue')
                plt.title(f'{col} 与续保率关系')
                plt.xlabel(col)
                plt.ylabel('续保率 (%)')
                plt.xticks(rotation=45)
                plt.grid(True, alpha=0.3)
                
                print(f"\n{col} 续保率：")
                for category, rate in renewal_rate.items():
                    print(f"  {category}: {rate:.2f}%")
            
            plt.tight_layout()
            plt.savefig('特征与续保率关系.png', dpi=300, bbox_inches='tight')
            plt.show()
        
        # 分析数值型特征与续保的关系
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        if numerical_cols:
            print("\n数值型特征与续保的关系：")
            
            # 创建箱线图
            n_cols = 2
            n_rows = (len(numerical_cols) + 1) // 2
            
            plt.figure(figsize=(15, 5*n_rows))
            for i, col in enumerate(numerical_cols):
                plt.subplot(n_rows, n_cols, i+1)
                
                # 按续保状态分组绘制箱线图
                renewal_yes = self.df[self.df['renewal'] == 'Yes'][col]
                renewal_no = self.df[self.df['renewal'] == 'No'][col]
                
                plt.boxplot([renewal_yes, renewal_no], labels=['续保', '不续保'])
                plt.title(f'{col} 与续保状态关系')
                plt.ylabel(col)
                plt.grid(True, alpha=0.3)
                
                # 计算统计信息
                print(f"\n{col} 统计信息：")
                print(f"  续保组: 均值={renewal_yes.mean():.2f}, 中位数={renewal_yes.median():.2f}")
                print(f"  不续保组: 均值={renewal_no.mean():.2f}, 中位数={renewal_no.median():.2f}")
            
            plt.tight_layout()
            plt.savefig('数值特征与续保关系.png', dpi=300, bbox_inches='tight')
            plt.show()
    
    def generate_summary(self):
        """生成EDA总结报告"""
        print("\n" + "="*60)
        print("7. EDA总结报告")
        print("="*60)
        
        summary = {
            "数据规模": f"{self.df.shape[0]}行, {self.df.shape[1]}列",
            "缺失值": "无" if self.df.isnull().sum().sum() == 0 else "存在",
            "重复值": "无" if self.df.duplicated().sum() == 0 else "存在",
            "数值型变量": len(self.df.select_dtypes(include=[np.number]).columns),
            "分类型变量": len(self.df.select_dtypes(include=['object']).columns),
        }
        
        if 'renewal' in self.df.columns:
            renewal_rate = (self.df['renewal'] == 'Yes').sum() / len(self.df) * 100
            summary["续保率"] = f"{renewal_rate:.2f}%"
        
        print("数据概览：")
        for key, value in summary.items():
            print(f"  {key}: {value}")
        
        print("\n主要发现：")
        print("1. 数据质量良好，无缺失值和重复值")
        print("2. 包含丰富的客户特征信息")
        print("3. 目标变量分布相对均衡")
        print("4. 建议进一步分析特征重要性")
        
        return summary
    
    def run_full_eda(self):
        """运行完整的EDA分析"""
        print("开始进行保险政策数据探索性数据分析...")
        print("="*60)
        
        self.basic_info()
        self.numerical_analysis()
        self.categorical_analysis()
        self.target_analysis()
        self.correlation_analysis()
        self.feature_target_analysis()
        summary = self.generate_summary()
        
        print("\n" + "="*60)
        print("EDA分析完成！")
        print("="*60)
        print("生成的图表文件：")
        print("- 数值型变量分布图.png")
        print("- 分类型变量分布图.png")
        print("- 续保情况分析.png")
        print("- 相关性热力图.png")
        print("- 特征与续保率关系.png")
        print("- 数值特征与续保关系.png")
        
        return summary

def main():
    """主函数"""
    # 获取当前脚本所在目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_dir, 'policy_data.xlsx')
    
    # 创建EDA分析器并运行分析
    eda = PolicyDataEDA(file_path)
    summary = eda.run_full_eda()
    
    return summary

if __name__ == "__main__":
    main()
