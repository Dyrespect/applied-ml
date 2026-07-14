#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
保险续保预测逻辑回归模型
使用逻辑回归对renewal进行预测，并可视化系数
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings
import os
from datetime import datetime

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
warnings.filterwarnings('ignore')

class RenewalPredictionModel:
    """保险续保预测模型类"""
    
    def __init__(self, file_path):
        """
        初始化预测模型
        
        Args:
            file_path (str): Excel文件路径
        """
        self.file_path = file_path
        self.df = None
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = []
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
    
    def preprocess_data(self):
        """数据预处理和特征工程"""
        print("\n" + "="*60)
        print("数据预处理和特征工程")
        print("="*60)
        
        # 创建数据副本
        df_processed = self.df.copy()
        
        # 1. 处理日期特征
        print("处理日期特征...")
        df_processed['policy_start_date'] = pd.to_datetime(df_processed['policy_start_date'])
        df_processed['policy_end_date'] = pd.to_datetime(df_processed['policy_end_date'])
        
        # 计算保险期限（天数）
        df_processed['policy_duration_days'] = (
            df_processed['policy_end_date'] - df_processed['policy_start_date']
        ).dt.days
        
        # 计算保险期限（年）
        df_processed['policy_duration_years'] = df_processed['policy_duration_days'] / 365.25
        
        # 2. 处理分类变量编码
        print("处理分类变量编码...")
        categorical_columns = [
            'gender', 'birth_region', 'insurance_region', 'income_level',
            'education_level', 'occupation', 'marital_status', 'policy_type',
            'policy_term', 'claim_history'
        ]
        
        for col in categorical_columns:
            if col in df_processed.columns:
                le = LabelEncoder()
                df_processed[f'{col}_encoded'] = le.fit_transform(df_processed[col])
                self.label_encoders[col] = le
                print(f"  {col}: {len(le.classes_)} 个类别")
        
        # 3. 选择特征
        feature_columns = [
            'age', 'family_members', 'premium_amount', 'policy_duration_days',
            'policy_duration_years'
        ]
        
        # 添加编码后的分类特征
        for col in categorical_columns:
            if f'{col}_encoded' in df_processed.columns:
                feature_columns.append(f'{col}_encoded')
        
        # 4. 准备特征矩阵和目标变量
        self.X = df_processed[feature_columns].copy()
        self.y = df_processed['renewal'].copy()
        
        # 将目标变量转换为二进制 (Yes=1, No=0)
        self.y = (self.y == 'Yes').astype(int)
        
        self.feature_names = feature_columns
        
        print(f"特征数量: {len(feature_columns)}")
        print(f"特征列表: {feature_columns}")
        print(f"目标变量分布: {self.y.value_counts().to_dict()}")
        
        # 5. 数据分割
        print("\n数据分割...")
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42, stratify=self.y
        )
        
        # 6. 特征标准化
        print("特征标准化...")
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"训练集大小: {self.X_train_scaled.shape}")
        print(f"测试集大小: {self.X_test_scaled.shape}")
    
    def train_model(self):
        """训练逻辑回归模型"""
        print("\n" + "="*60)
        print("训练逻辑回归模型")
        print("="*60)
        
        # 使用网格搜索优化超参数
        print("进行超参数优化...")
        param_grid = {
            'C': [0.001, 0.01, 0.1, 1, 10, 100],
            'penalty': ['l1', 'l2'],
            'solver': ['liblinear', 'saga']
        }
        
        # 创建基础模型
        base_model = LogisticRegression(random_state=42, max_iter=1000)
        
        # 网格搜索
        grid_search = GridSearchCV(
            base_model, param_grid, cv=5, scoring='roc_auc', n_jobs=-1
        )
        
        grid_search.fit(self.X_train_scaled, self.y_train)
        
        # 获取最佳模型
        self.model = grid_search.best_estimator_
        
        print(f"最佳参数: {grid_search.best_params_}")
        print(f"最佳交叉验证分数: {grid_search.best_score_:.4f}")
        
        # 交叉验证评估
        cv_scores = cross_val_score(
            self.model, self.X_train_scaled, self.y_train, cv=5, scoring='roc_auc'
        )
        print(f"交叉验证AUC分数: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    def evaluate_model(self):
        """评估模型性能"""
        print("\n" + "="*60)
        print("模型性能评估")
        print("="*60)
        
        # 预测
        y_pred = self.model.predict(self.X_test_scaled)
        y_pred_proba = self.model.predict_proba(self.X_test_scaled)[:, 1]
        
        # 计算评估指标
        accuracy = accuracy_score(self.y_test, y_pred)
        precision = precision_score(self.y_test, y_pred)
        recall = recall_score(self.y_test, y_pred)
        f1 = f1_score(self.y_test, y_pred)
        auc = roc_auc_score(self.y_test, y_pred_proba)
        
        print(f"准确率 (Accuracy): {accuracy:.4f}")
        print(f"精确率 (Precision): {precision:.4f}")
        print(f"召回率 (Recall): {recall:.4f}")
        print(f"F1分数: {f1:.4f}")
        print(f"AUC分数: {auc:.4f}")
        
        # 分类报告
        print("\n分类报告:")
        print(classification_report(self.y_test, y_pred, target_names=['不续保', '续保']))
        
        # 混淆矩阵
        cm = confusion_matrix(self.y_test, y_pred)
        print("\n混淆矩阵:")
        print(cm)
        
        # 可视化评估结果
        self.plot_evaluation_results(y_pred, y_pred_proba)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': auc
        }
    
    def plot_evaluation_results(self, y_pred, y_pred_proba):
        """绘制评估结果图表"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 混淆矩阵热力图
        cm = confusion_matrix(self.y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0,0])
        axes[0,0].set_title('混淆矩阵')
        axes[0,0].set_xlabel('预测值')
        axes[0,0].set_ylabel('真实值')
        
        # 2. ROC曲线
        fpr, tpr, _ = roc_curve(self.y_test, y_pred_proba)
        auc = roc_auc_score(self.y_test, y_pred_proba)
        axes[0,1].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC曲线 (AUC = {auc:.3f})')
        axes[0,1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='随机分类器')
        axes[0,1].set_xlim([0.0, 1.0])
        axes[0,1].set_ylim([0.0, 1.05])
        axes[0,1].set_xlabel('假正率 (FPR)')
        axes[0,1].set_ylabel('真正率 (TPR)')
        axes[0,1].set_title('ROC曲线')
        axes[0,1].legend(loc="lower right")
        axes[0,1].grid(True, alpha=0.3)
        
        # 3. 预测概率分布
        axes[1,0].hist(y_pred_proba[self.y_test == 0], bins=20, alpha=0.7, label='不续保', color='red')
        axes[1,0].hist(y_pred_proba[self.y_test == 1], bins=20, alpha=0.7, label='续保', color='blue')
        axes[1,0].set_xlabel('预测概率')
        axes[1,0].set_ylabel('频次')
        axes[1,0].set_title('预测概率分布')
        axes[1,0].legend()
        axes[1,0].grid(True, alpha=0.3)
        
        # 4. 特征重要性（系数绝对值）
        coefficients = np.abs(self.model.coef_[0])
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': coefficients
        }).sort_values('importance', ascending=True)
        
        axes[1,1].barh(feature_importance['feature'], feature_importance['importance'])
        axes[1,1].set_xlabel('特征重要性 (系数绝对值)')
        axes[1,1].set_title('特征重要性排序')
        axes[1,1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('模型评估结果.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def visualize_coefficients(self):
        """可视化逻辑回归系数"""
        print("\n" + "="*60)
        print("逻辑回归系数可视化")
        print("="*60)
        
        # 获取系数
        coefficients = self.model.coef_[0]
        
        # 创建系数DataFrame
        coef_df = pd.DataFrame({
            'feature': self.feature_names,
            'coefficient': coefficients,
            'abs_coefficient': np.abs(coefficients)
        }).sort_values('abs_coefficient', ascending=False)
        
        print("逻辑回归系数:")
        for _, row in coef_df.iterrows():
            print(f"{row['feature']}: {row['coefficient']:.4f}")
        
        # 创建可视化图表
        fig, axes = plt.subplots(2, 2, figsize=(20, 15))
        
        # 1. 系数条形图（区分正负）
        colors = ['red' if x < 0 else 'blue' for x in coef_df['coefficient']]
        bars = axes[0,0].barh(coef_df['feature'], coef_df['coefficient'], color=colors, alpha=0.7)
        axes[0,0].axvline(x=0, color='black', linestyle='-', alpha=0.3)
        axes[0,0].set_xlabel('系数值')
        axes[0,0].set_title('逻辑回归系数 (红色=负影响, 蓝色=正影响)')
        axes[0,0].grid(True, alpha=0.3)
        
        # 添加数值标签
        for i, (bar, coef) in enumerate(zip(bars, coef_df['coefficient'])):
            axes[0,0].text(coef + (0.01 if coef >= 0 else -0.01), bar.get_y() + bar.get_height()/2, 
                          f'{coef:.3f}', va='center', ha='left' if coef >= 0 else 'right')
        
        # 2. 系数绝对值排序
        axes[0,1].barh(coef_df['feature'], coef_df['abs_coefficient'], color='green', alpha=0.7)
        axes[0,1].set_xlabel('系数绝对值')
        axes[0,1].set_title('特征重要性 (系数绝对值)')
        axes[0,1].grid(True, alpha=0.3)
        
        # 添加数值标签
        for i, (feature, abs_coef) in enumerate(zip(coef_df['feature'], coef_df['abs_coefficient'])):
            axes[0,1].text(abs_coef + 0.01, i, f'{abs_coef:.3f}', va='center')
        
        # 3. 正负系数分布
        positive_coef = coef_df[coef_df['coefficient'] > 0]
        negative_coef = coef_df[coef_df['coefficient'] < 0]
        
        axes[1,0].barh(positive_coef['feature'], positive_coef['coefficient'], 
                      color='blue', alpha=0.7, label=f'正系数 ({len(positive_coef)}个)')
        axes[1,0].set_xlabel('系数值')
        axes[1,0].set_title('正系数特征 (促进续保)')
        axes[1,0].legend()
        axes[1,0].grid(True, alpha=0.3)
        
        # 4. 负系数分布
        axes[1,1].barh(negative_coef['feature'], negative_coef['coefficient'], 
                      color='red', alpha=0.7, label=f'负系数 ({len(negative_coef)}个)')
        axes[1,1].set_xlabel('系数值')
        axes[1,1].set_title('负系数特征 (抑制续保)')
        axes[1,1].legend()
        axes[1,1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('逻辑回归系数可视化.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 输出系数解释
        print("\n系数解释:")
        print("="*40)
        print("正系数 (促进续保):")
        for _, row in positive_coef.iterrows():
            print(f"  {row['feature']}: {row['coefficient']:.4f}")
        
        print("\n负系数 (抑制续保):")
        for _, row in negative_coef.iterrows():
            print(f"  {row['feature']}: {row['coefficient']:.4f}")
        
        return coef_df
    
    def predict_new_data(self, new_data=None):
        """对新数据进行预测"""
        print("\n" + "="*60)
        print("新数据预测")
        print("="*60)
        
        if new_data is None:
            # 使用测试集进行示例预测
            print("使用测试集进行预测示例...")
            y_pred = self.model.predict(self.X_test_scaled)
            y_pred_proba = self.model.predict_proba(self.X_test_scaled)
            
            # 显示前10个预测结果
            results_df = pd.DataFrame({
                '真实值': self.y_test.values[:10],
                '预测值': y_pred[:10],
                '续保概率': y_pred_proba[:10, 1],
                '不续保概率': y_pred_proba[:10, 0]
            })
            
            print("前10个预测结果:")
            print(results_df)
            
            return results_df
        else:
            # 对新数据进行预测
            # 这里需要根据实际的新数据格式进行处理
            pass
    
    def generate_model_report(self):
        """生成模型报告"""
        print("\n" + "="*60)
        print("模型报告生成")
        print("="*60)
        
        # 获取模型性能
        y_pred = self.model.predict(self.X_test_scaled)
        y_pred_proba = self.model.predict_proba(self.X_test_scaled)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(self.y_test, y_pred),
            'precision': precision_score(self.y_test, y_pred),
            'recall': recall_score(self.y_test, y_pred),
            'f1': f1_score(self.y_test, y_pred),
            'auc': roc_auc_score(self.y_test, y_pred_proba)
        }
        
        # 获取系数信息
        coefficients = self.model.coef_[0]
        coef_df = pd.DataFrame({
            'feature': self.feature_names,
            'coefficient': coefficients,
            'abs_coefficient': np.abs(coefficients)
        }).sort_values('abs_coefficient', ascending=False)
        
        print("模型性能总结:")
        print(f"  准确率: {metrics['accuracy']:.4f}")
        print(f"  精确率: {metrics['precision']:.4f}")
        print(f"  召回率: {metrics['recall']:.4f}")
        print(f"  F1分数: {metrics['f1']:.4f}")
        print(f"  AUC分数: {metrics['auc']:.4f}")
        
        print("\n最重要的5个特征:")
        top_features = coef_df.head(5)
        for _, row in top_features.iterrows():
            direction = "促进续保" if row['coefficient'] > 0 else "抑制续保"
            print(f"  {row['feature']}: {row['coefficient']:.4f} ({direction})")
        
        return {
            'metrics': metrics,
            'coefficients': coef_df,
            'model': self.model
        }
    
    def run_full_analysis(self):
        """运行完整的分析流程"""
        print("开始保险续保预测模型分析...")
        print("="*60)
        
        # 数据预处理
        self.preprocess_data()
        
        # 训练模型
        self.train_model()
        
        # 评估模型
        metrics = self.evaluate_model()
        
        # 可视化系数
        coef_df = self.visualize_coefficients()
        
        # 预测示例
        self.predict_new_data()
        
        # 生成报告
        report = self.generate_model_report()
        
        print("\n" + "="*60)
        print("分析完成！")
        print("="*60)
        print("生成的文件:")
        print("- 模型评估结果.png")
        print("- 逻辑回归系数可视化.png")
        
        return report

def main():
    """主函数"""
    # 获取当前脚本所在目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_dir, 'policy_data.xlsx')
    
    # 创建预测模型并运行分析
    model = RenewalPredictionModel(file_path)
    report = model.run_full_analysis()
    
    return report

if __name__ == "__main__":
    main()
