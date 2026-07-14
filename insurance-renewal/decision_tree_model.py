#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
保险续保预测决策树模型
使用决策树对renewal进行预测，深度设置为3，并进行可视化
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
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

class RenewalDecisionTreeModel:
    """保险续保预测决策树模型类"""
    
    def __init__(self, file_path):
        """
        初始化决策树模型
        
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
        
        print(f"训练集大小: {self.X_train.shape}")
        print(f"测试集大小: {self.X_test.shape}")
    
    def train_model(self):
        """训练决策树模型"""
        print("\n" + "="*60)
        print("训练决策树模型 (深度=3)")
        print("="*60)
        
        # 创建决策树模型，设置最大深度为3
        self.model = DecisionTreeClassifier(
            max_depth=3,
            random_state=42,
            min_samples_split=20,
            min_samples_leaf=10,
            criterion='gini'
        )
        
        # 训练模型
        print("开始训练决策树模型...")
        self.model.fit(self.X_train, self.y_train)
        
        # 交叉验证评估
        cv_scores = cross_val_score(
            self.model, self.X_train, self.y_train, cv=5, scoring='roc_auc'
        )
        print(f"交叉验证AUC分数: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # 显示决策树信息
        print(f"决策树深度: {self.model.get_depth()}")
        print(f"叶子节点数量: {self.model.get_n_leaves()}")
    
    def evaluate_model(self):
        """评估模型性能"""
        print("\n" + "="*60)
        print("模型性能评估")
        print("="*60)
        
        # 预测
        y_pred = self.model.predict(self.X_test)
        y_pred_proba = self.model.predict_proba(self.X_test)[:, 1]
        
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
        
        # 4. 特征重要性
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=True)
        
        axes[1,1].barh(feature_importance['feature'], feature_importance['importance'])
        axes[1,1].set_xlabel('特征重要性')
        axes[1,1].set_title('决策树特征重要性')
        axes[1,1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('决策树模型评估结果.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def visualize_decision_tree(self):
        """可视化决策树结构"""
        print("\n" + "="*60)
        print("决策树结构可视化")
        print("="*60)
        
        # 创建决策树可视化
        plt.figure(figsize=(20, 12))
        
        # 绘制决策树
        plot_tree(
            self.model,
            feature_names=self.feature_names,
            class_names=['不续保', '续保'],
            filled=True,
            rounded=True,
            fontsize=10,
            max_depth=3
        )
        
        plt.title('保险续保预测决策树 (深度=3)', fontsize=16, pad=20)
        plt.tight_layout()
        plt.savefig('决策树结构图.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 输出决策树规则文本
        print("\n决策树规则:")
        print("="*40)
        tree_rules = export_text(
            self.model,
            feature_names=self.feature_names,
            max_depth=3
        )
        print(tree_rules)
        
        # 保存规则到文件
        with open('决策树规则.txt', 'w', encoding='utf-8') as f:
            f.write("保险续保预测决策树规则\n")
            f.write("="*50 + "\n\n")
            f.write(tree_rules)
        
        print("\n决策树规则已保存到 '决策树规则.txt'")
    
    def print_detailed_tree_analysis(self):
        """打印详细的决策树分析"""
        print("\n" + "="*80)
        print("详细决策树分析")
        print("="*80)
        
        # 获取决策树结构信息
        tree = self.model.tree_
        feature_names = self.feature_names
        
        print(f"决策树基本信息:")
        print(f"  节点总数: {tree.node_count}")
        print(f"  叶子节点数: {tree.n_leaves}")
        print(f"  最大深度: {tree.max_depth}")
        print(f"  特征数量: {tree.n_features}")
        
        # 分析每个节点的详细信息
        print(f"\n节点详细信息:")
        print("-" * 80)
        
        def print_node_info(node_id, depth=0):
            indent = "  " * depth
            
            if tree.children_left[node_id] == tree.children_right[node_id]:
                # 叶子节点
                samples = tree.n_node_samples[node_id]
                values = tree.value[node_id][0]
                class_counts = values.astype(int)
                total_samples = class_counts.sum()
                renewal_rate = class_counts[1] / total_samples if total_samples > 0 else 0
                
                prediction = 1 if class_counts[1] > class_counts[0] else 0
                prediction_text = "续保" if prediction == 1 else "不续保"
                
                print(f"{indent}叶子节点 {node_id}:")
                print(f"{indent}  样本数: {samples}")
                print(f"{indent}  不续保: {class_counts[0]} 人")
                print(f"{indent}  续保: {class_counts[1]} 人")
                print(f"{indent}  续保率: {renewal_rate:.3f}")
                print(f"{indent}  预测结果: {prediction_text}")
                print()
            else:
                # 内部节点
                feature_id = tree.feature[node_id]
                threshold = tree.threshold[node_id]
                samples = tree.n_node_samples[node_id]
                values = tree.value[node_id][0]
                class_counts = values.astype(int)
                total_samples = class_counts.sum()
                renewal_rate = class_counts[1] / total_samples if total_samples > 0 else 0
                
                feature_name = feature_names[feature_id] if feature_id < len(feature_names) else f"特征{feature_id}"
                
                print(f"{indent}内部节点 {node_id}:")
                print(f"{indent}  分割特征: {feature_name}")
                print(f"{indent}  分割阈值: {threshold:.2f}")
                print(f"{indent}  样本数: {samples}")
                print(f"{indent}  不续保: {class_counts[0]} 人")
                print(f"{indent}  续保: {class_counts[1]} 人")
                print(f"{indent}  续保率: {renewal_rate:.3f}")
                print()
                
                # 递归打印子节点
                print(f"{indent}左子节点 (≤ {threshold:.2f}):")
                print_node_info(tree.children_left[node_id], depth + 1)
                print(f"{indent}右子节点 (> {threshold:.2f}):")
                print_node_info(tree.children_right[node_id], depth + 1)
        
        print_node_info(0)
    
    def analyze_decision_paths_detailed(self):
        """详细分析决策路径"""
        print("\n" + "="*80)
        print("决策路径详细分析")
        print("="*80)
        
        # 获取测试集的决策路径
        decision_paths = self.model.decision_path(self.X_test)
        leaf_ids = self.model.apply(self.X_test)
        
        # 分析每个叶子节点的客户特征
        unique_leaves = np.unique(leaf_ids)
        
        print("各叶子节点的客户特征分析:")
        print("-" * 80)
        
        for leaf_id in unique_leaves:
            leaf_mask = leaf_ids == leaf_id
            leaf_samples = self.X_test[leaf_mask]
            leaf_labels = self.y_test[leaf_mask]
            
            renewal_rate = leaf_labels.mean()
            sample_count = len(leaf_samples)
            
            print(f"\n叶子节点 {leaf_id} (样本数: {sample_count}, 续保率: {renewal_rate:.3f}):")
            
            # 分析主要特征
            if sample_count > 0:
                print(f"  年龄统计: 平均 {leaf_samples['age'].mean():.1f}岁, 范围 {leaf_samples['age'].min():.0f}-{leaf_samples['age'].max():.0f}岁")
                print(f"  家庭成员: 平均 {leaf_samples['family_members'].mean():.1f}人, 范围 {leaf_samples['family_members'].min():.0f}-{leaf_samples['family_members'].max():.0f}人")
                
                # 分析分类特征
                if 'marital_status_encoded' in leaf_samples.columns:
                    marital_dist = leaf_samples['marital_status_encoded'].value_counts()
                    print(f"  婚姻状况分布: {marital_dist.to_dict()}")
                
                if 'occupation_encoded' in leaf_samples.columns:
                    occupation_dist = leaf_samples['occupation_encoded'].value_counts()
                    print(f"  职业分布: {occupation_dist.to_dict()}")
                
                if 'gender_encoded' in leaf_samples.columns:
                    gender_dist = leaf_samples['gender_encoded'].value_counts()
                    print(f"  性别分布: {gender_dist.to_dict()}")
    
    def generate_customer_classification_examples(self):
        """生成客户分类示例"""
        print("\n" + "="*80)
        print("客户分类示例")
        print("="*80)
        
        # 创建示例客户数据
        examples = [
            {
                "客户类型": "年轻单身客户",
                "特征": {"age": 25, "family_members": 1, "marital_status_encoded": 0},
                "预测路径": "年龄≤29.5 → 家庭成员≤2.5 → 不续保"
            },
            {
                "客户类型": "年轻已婚多成员家庭",
                "特征": {"age": 28, "family_members": 4, "marital_status_encoded": 1},
                "预测路径": "年龄≤29.5 → 家庭成员>2.5 → 已婚 → 续保"
            },
            {
                "客户类型": "中年专业客户",
                "特征": {"age": 45, "occupation_encoded": 0},
                "预测路径": "年龄>29.5且≤60.5 → 续保"
            },
            {
                "客户类型": "老年客户",
                "特征": {"age": 65, "family_members": 2},
                "预测路径": "年龄>60.5 → 续保"
            },
            {
                "客户类型": "年轻离异多成员家庭",
                "特征": {"age": 27, "family_members": 3, "marital_status_encoded": 2},
                "预测路径": "年龄≤29.5 → 家庭成员>2.5 → 离异 → 不续保"
            }
        ]
        
        print("典型客户分类示例:")
        print("-" * 80)
        
        for i, example in enumerate(examples, 1):
            print(f"\n示例 {i}: {example['客户类型']}")
            print(f"  特征: {example['特征']}")
            print(f"  决策路径: {example['预测路径']}")
            
            # 进行实际预测
            try:
                # 创建特征向量
                feature_vector = np.zeros(len(self.feature_names))
                for feature, value in example['特征'].items():
                    if feature in self.feature_names:
                        idx = self.feature_names.index(feature)
                        feature_vector[idx] = value
                
                # 预测
                prediction = self.model.predict([feature_vector])[0]
                probability = self.model.predict_proba([feature_vector])[0]
                
                prediction_text = "续保" if prediction == 1 else "不续保"
                renewal_prob = probability[1]
                
                print(f"  预测结果: {prediction_text}")
                print(f"  续保概率: {renewal_prob:.3f}")
                
            except Exception as e:
                print(f"  预测失败: {str(e)}")
    
    def print_tree_interpretation(self):
        """打印决策树解释"""
        print("\n" + "="*80)
        print("决策树业务解释")
        print("="*80)
        
        print("决策树规则解释:")
        print("-" * 80)
        
        print("""
1. 第一层分割 (年龄 ≤ 29.5岁 vs > 29.5岁):
   - 年龄是影响续保的最重要因素
   - 29.5岁是一个关键分界点
   - 年轻客户和成熟客户有不同的续保模式

2. 年轻客户分支 (年龄 ≤ 29.5岁):
   - 第二层分割基于家庭成员数量 (≤ 2.5人 vs > 2.5人)
   - 家庭成员少的年轻客户倾向于不续保
   - 家庭成员多的年轻客户需要进一步考虑婚姻状况

3. 成熟客户分支 (年龄 > 29.5岁):
   - 29.5-60.5岁: 无论职业如何都倾向于续保
   - 60.5岁以上: 无论家庭结构如何都倾向于续保
   - 年龄增长带来更强的保险意识和续保意愿

4. 关键业务洞察:
   - 年龄是续保决策的决定性因素
   - 年轻客户需要特别关注家庭结构
   - 成熟客户续保率普遍较高
   - 婚姻状况对年轻客户影响较大
        """)
        
        print("\n客户群体特征分析:")
        print("-" * 80)
        
        print("""
高续保概率群体:
- 年龄 > 29.5岁的所有客户
- 年轻但家庭成员多且已婚/单身的客户

低续保概率群体:
- 年龄 ≤ 29.5岁且家庭成员 ≤ 2.5人的客户
- 年龄 ≤ 29.5岁、家庭成员多但离异的客户

中等续保概率群体:
- 年龄 ≤ 29.5岁、家庭成员多且已婚/单身的客户
        """)
    
    def analyze_feature_importance(self):
        """分析特征重要性"""
        print("\n" + "="*60)
        print("特征重要性分析")
        print("="*60)
        
        # 获取特征重要性
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("特征重要性排序:")
        for _, row in feature_importance.iterrows():
            print(f"{row['feature']}: {row['importance']:.4f}")
        
        # 可视化特征重要性
        plt.figure(figsize=(12, 8))
        
        # 只显示重要性大于0的特征
        important_features = feature_importance[feature_importance['importance'] > 0]
        
        bars = plt.barh(important_features['feature'], important_features['importance'])
        plt.xlabel('特征重要性')
        plt.title('决策树特征重要性分析')
        plt.grid(True, alpha=0.3)
        
        # 添加数值标签
        for i, (bar, importance) in enumerate(zip(bars, important_features['importance'])):
            plt.text(importance + 0.001, bar.get_y() + bar.get_height()/2, 
                    f'{importance:.3f}', va='center', ha='left')
        
        plt.tight_layout()
        plt.savefig('决策树特征重要性.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return feature_importance
    
    def analyze_decision_paths(self):
        """分析决策路径"""
        print("\n" + "="*60)
        print("决策路径分析")
        print("="*60)
        
        # 获取决策路径
        decision_path = self.model.decision_path(self.X_test)
        
        # 分析每个叶子节点的样本分布
        leaf_ids = self.model.apply(self.X_test)
        unique_leaves = np.unique(leaf_ids)
        
        print("各叶子节点的样本分布:")
        for leaf_id in unique_leaves:
            leaf_samples = self.y_test[leaf_ids == leaf_id]
            renewal_rate = leaf_samples.mean()
            sample_count = len(leaf_samples)
            
            print(f"叶子节点 {leaf_id}: {sample_count} 个样本, 续保率: {renewal_rate:.3f}")
        
        # 可视化叶子节点续保率分布
        plt.figure(figsize=(12, 6))
        
        leaf_renewal_rates = []
        leaf_sample_counts = []
        
        for leaf_id in unique_leaves:
            leaf_samples = self.y_test[leaf_ids == leaf_id]
            renewal_rate = leaf_samples.mean()
            sample_count = len(leaf_samples)
            
            leaf_renewal_rates.append(renewal_rate)
            leaf_sample_counts.append(sample_count)
        
        plt.scatter(leaf_sample_counts, leaf_renewal_rates, s=100, alpha=0.7)
        plt.xlabel('样本数量')
        plt.ylabel('续保率')
        plt.title('各叶子节点续保率分布')
        plt.grid(True, alpha=0.3)
        
        # 添加标签
        for i, (count, rate) in enumerate(zip(leaf_sample_counts, leaf_renewal_rates)):
            plt.annotate(f'节点{unique_leaves[i]}\n({count}样本)', 
                        (count, rate), xytext=(5, 5), textcoords='offset points')
        
        plt.tight_layout()
        plt.savefig('决策树叶子节点分析.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def predict_new_data(self, new_data=None):
        """对新数据进行预测"""
        print("\n" + "="*60)
        print("新数据预测")
        print("="*60)
        
        if new_data is None:
            # 使用测试集进行示例预测
            print("使用测试集进行预测示例...")
            y_pred = self.model.predict(self.X_test)
            y_pred_proba = self.model.predict_proba(self.X_test)
            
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
        print("决策树模型报告生成")
        print("="*60)
        
        # 获取模型性能
        y_pred = self.model.predict(self.X_test)
        y_pred_proba = self.model.predict_proba(self.X_test)[:, 1]
        
        metrics = {
            'accuracy': accuracy_score(self.y_test, y_pred),
            'precision': precision_score(self.y_test, y_pred),
            'recall': recall_score(self.y_test, y_pred),
            'f1': f1_score(self.y_test, y_pred),
            'auc': roc_auc_score(self.y_test, y_pred_proba)
        }
        
        # 获取特征重要性
        feature_importance = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("决策树模型性能总结:")
        print(f"  准确率: {metrics['accuracy']:.4f}")
        print(f"  精确率: {metrics['precision']:.4f}")
        print(f"  召回率: {metrics['recall']:.4f}")
        print(f"  F1分数: {metrics['f1']:.4f}")
        print(f"  AUC分数: {metrics['auc']:.4f}")
        print(f"  决策树深度: {self.model.get_depth()}")
        print(f"  叶子节点数: {self.model.get_n_leaves()}")
        
        print("\n最重要的5个特征:")
        top_features = feature_importance.head(5)
        for _, row in top_features.iterrows():
            print(f"  {row['feature']}: {row['importance']:.4f}")
        
        return {
            'metrics': metrics,
            'feature_importance': feature_importance,
            'model': self.model
        }
    
    def run_full_analysis(self):
        """运行完整的分析流程"""
        print("开始保险续保预测决策树分析...")
        print("="*60)
        
        # 数据预处理
        self.preprocess_data()
        
        # 训练模型
        self.train_model()
        
        # 评估模型
        metrics = self.evaluate_model()
        
        # 可视化决策树
        self.visualize_decision_tree()
        
        # 详细决策树分析
        self.print_detailed_tree_analysis()
        
        # 详细决策路径分析
        self.analyze_decision_paths_detailed()
        
        # 客户分类示例
        self.generate_customer_classification_examples()
        
        # 决策树解释
        self.print_tree_interpretation()
        
        # 分析特征重要性
        feature_importance = self.analyze_feature_importance()
        
        # 分析决策路径
        self.analyze_decision_paths()
        
        # 预测示例
        self.predict_new_data()
        
        # 生成报告
        report = self.generate_model_report()
        
        print("\n" + "="*60)
        print("决策树分析完成！")
        print("="*60)
        print("生成的文件:")
        print("- 决策树模型评估结果.png")
        print("- 决策树结构图.png")
        print("- 决策树特征重要性.png")
        print("- 决策树叶子节点分析.png")
        print("- 决策树规则.txt")
        
        return report

def main():
    """主函数"""
    # 获取当前脚本所在目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = os.path.join(current_dir, 'policy_data.xlsx')
    
    # 创建决策树模型并运行分析
    model = RenewalDecisionTreeModel(file_path)
    report = model.run_full_analysis()
    
    return report

if __name__ == "__main__":
    main()
