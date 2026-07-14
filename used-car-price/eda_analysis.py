#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
二手车价格预测 - 探索性数据分析(EDA)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体和图表样式
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

# 设置pandas显示选项
pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', 100)

print("=" * 60)
print("二手车价格预测 - 探索性数据分析(EDA)")
print("=" * 60)

# 读取数据
print("\n1. 数据加载...")
df = pd.read_csv('used_car_train_20200313.csv', sep=' ')
print(f"数据形状: {df.shape}")

# 基础信息
print("\n2. 数据基础信息")
print(f"总记录数: {len(df):,}")
print(f"特征数量: {df.shape[1]}")
print(f"内存使用: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

# 缺失值分析
print("\n3. 缺失值分析")
missing_data = df.isnull().sum()
missing_percent = (missing_data / len(df)) * 100
missing_df = pd.DataFrame({
    '缺失数量': missing_data,
    '缺失比例(%)': missing_percent
})
missing_df = missing_df[missing_df['缺失数量'] > 0].sort_values('缺失数量', ascending=False)
print(missing_df)

# 数据类型分析
print("\n4. 数据类型分析")
print(df.dtypes.value_counts())

# 目标变量分析
print("\n5. 目标变量(price)分析")
print(f"价格统计信息:")
print(f"  最小值: {df['price'].min():,} 元")
print(f"  最大值: {df['price'].max():,} 元")
print(f"  平均值: {df['price'].mean():,.2f} 元")
print(f"  中位数: {df['price'].median():,.2f} 元")
print(f"  标准差: {df['price'].std():,.2f} 元")

# 价格分布分析
price_stats = df['price'].describe()
print(f"\n价格分位数分析:")
for q in [0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]:
    print(f"  {q*100:4.0f}%分位数: {df['price'].quantile(q):8,.0f} 元")

# 异常值检测
Q1 = df['price'].quantile(0.25)
Q3 = df['price'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
outliers = df[(df['price'] < lower_bound) | (df['price'] > upper_bound)]
print(f"\n价格异常值检测 (IQR方法):")
print(f"  下界: {lower_bound:.2f} 元")
print(f"  上界: {upper_bound:.2f} 元")
print(f"  异常值数量: {len(outliers):,} ({len(outliers)/len(df)*100:.2f}%)")

# 时间特征分析
print("\n6. 时间特征分析")
# 转换时间格式 - 处理可能的无效日期
df['regDate_parsed'] = pd.to_datetime(df['regDate'], format='%Y%m%d', errors='coerce')
df['creatDate_parsed'] = pd.to_datetime(df['creatDate'], format='%Y%m%d', errors='coerce')

print(f"注册日期范围: {df['regDate_parsed'].min()} 到 {df['regDate_parsed'].max()}")
print(f"创建日期范围: {df['creatDate_parsed'].min()} 到 {df['creatDate_parsed'].max()}")

# 计算汽车年龄
df['car_age'] = (df['creatDate_parsed'] - df['regDate_parsed']).dt.days / 365.25
print(f"汽车年龄统计:")
print(f"  平均年龄: {df['car_age'].mean():.2f} 年")
print(f"  年龄范围: {df['car_age'].min():.2f} - {df['car_age'].max():.2f} 年")

# 分类特征分析
print("\n7. 分类特征分析")

categorical_features = ['brand', 'bodyType', 'fuelType', 'gearbox', 'seller', 'offerType']
for feature in categorical_features:
    if feature in df.columns:
        print(f"\n{feature} 分布:")
        value_counts = df[feature].value_counts().head(10)
        for value, count in value_counts.items():
            print(f"  {value}: {count:,} ({count/len(df)*100:.2f}%)")

# 数值特征分析
print("\n8. 数值特征分析")
numerical_features = ['model', 'power', 'kilometer', 'regionCode']
for feature in numerical_features:
    if feature in df.columns:
        print(f"\n{feature} 统计:")
        print(f"  平均值: {df[feature].mean():.2f}")
        print(f"  中位数: {df[feature].median():.2f}")
        print(f"  标准差: {df[feature].std():.2f}")
        print(f"  范围: {df[feature].min()} - {df[feature].max()}")

# 匿名特征分析
print("\n9. 匿名特征(v_0到v_14)分析")
v_features = [f'v_{i}' for i in range(15)]
v_stats = df[v_features].describe()
print("匿名特征统计摘要:")
print(v_stats)

# 相关性分析
print("\n10. 特征相关性分析")
# 选择数值型特征进行相关性分析
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
# 移除ID类特征
numeric_cols = [col for col in numeric_cols if col not in ['SaleID', 'name', 'regDate', 'creatDate']]

correlation_matrix = df[numeric_cols].corr()
price_corr = correlation_matrix['price'].sort_values(key=abs, ascending=False)
print("与价格相关性最高的特征:")
for feature, corr in price_corr.head(10).items():
    if feature != 'price':
        print(f"  {feature}: {corr:.4f}")

# 保存分析结果到文件
print("\n11. 保存分析结果...")

# 创建图表
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 价格分布
axes[0, 0].hist(df['price'], bins=50, alpha=0.7, color='skyblue', edgecolor='black')
axes[0, 0].set_title('价格分布直方图')
axes[0, 0].set_xlabel('价格 (元)')
axes[0, 0].set_ylabel('频次')

# 价格对数分布
axes[0, 1].hist(np.log1p(df['price']), bins=50, alpha=0.7, color='lightgreen', edgecolor='black')
axes[0, 1].set_title('价格对数分布直方图')
axes[0, 1].set_xlabel('log(价格+1)')
axes[0, 1].set_ylabel('频次')

# 汽车年龄分布
axes[1, 0].hist(df['car_age'], bins=30, alpha=0.7, color='orange', edgecolor='black')
axes[1, 0].set_title('汽车年龄分布')
axes[1, 0].set_xlabel('年龄 (年)')
axes[1, 0].set_ylabel('频次')

# 里程数分布
axes[1, 1].hist(df['kilometer'], bins=30, alpha=0.7, color='pink', edgecolor='black')
axes[1, 1].set_title('里程数分布')
axes[1, 1].set_xlabel('里程数 (万公里)')
axes[1, 1].set_ylabel('频次')

plt.tight_layout()
plt.savefig('eda_plots.png', dpi=300, bbox_inches='tight')
plt.close()

# 相关性热力图
plt.figure(figsize=(12, 10))
correlation_subset = df[numeric_cols[:20]].corr()  # 选择前20个特征避免图表过于拥挤
sns.heatmap(correlation_subset, annot=True, cmap='coolwarm', center=0, 
            square=True, fmt='.2f', cbar_kws={'shrink': 0.8})
plt.title('特征相关性热力图')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
plt.close()

print("EDA分析完成！图表已保存为 eda_plots.png 和 correlation_heatmap.png")

# 生成分析报告
analysis_report = f"""
# 二手车价格预测 - 探索性数据分析报告

## 数据概览
- **数据集大小**: {df.shape[0]:,} 条记录 × {df.shape[1]} 个特征
- **内存使用**: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB
- **数据完整性**: {((df.shape[0] * df.shape[1] - df.isnull().sum().sum()) / (df.shape[0] * df.shape[1]) * 100):.2f}%

## 目标变量分析
- **价格范围**: {df['price'].min():,} - {df['price'].max():,} 元
- **平均价格**: {df['price'].mean():,.2f} 元
- **中位数价格**: {df['price'].median():,.2f} 元
- **价格标准差**: {df['price'].std():,.2f} 元

## 数据质量
### 缺失值情况
{missing_df.to_string() if not missing_df.empty else "无缺失值"}

### 异常值检测
- 价格异常值数量: {len(outliers):,} ({len(outliers)/len(df)*100:.2f}%)

## 关键发现
1. **价格分布**: 价格呈现明显的右偏分布，存在高价值车辆
2. **汽车年龄**: 平均车龄 {df['car_age'].mean():.2f} 年，范围 {df['car_age'].min():.2f} - {df['car_age'].max():.2f} 年
3. **里程数**: 主要集中在 {df['kilometer'].quantile(0.25):.1f} - {df['kilometer'].quantile(0.75):.1f} 万公里
4. **品牌分布**: 品牌 {df['brand'].mode().iloc[0]} 出现最频繁 ({df['brand'].value_counts().iloc[0]:,} 次)

## 特征相关性
与价格相关性最高的特征:
{chr(10).join([f"- {feature}: {corr:.4f}" for feature, corr in price_corr.head(5).items() if feature != 'price'])}

## 建议
1. 考虑对价格进行对数变换以处理右偏分布
2. 处理缺失值，特别是bodyType、fuelType和gearbox字段
3. 创建汽车年龄特征作为重要预测因子
4. 分析匿名特征v_0到v_14的重要性
5. 考虑异常值处理策略
"""

print(analysis_report)
