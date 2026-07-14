#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
二手车价格预测 - 数据处理和训练脚本
包含特征工程和模型训练功能
"""

import pandas as pd
import numpy as np
from datetime import datetime
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

def feature_engineering(df, brand_stats=None):
    """
    特征工程函数
    
    根据EDA.md的分析结果，对数据进行清洗和特征工程处理
    
    Args:
        df (pd.DataFrame): 原始数据DataFrame
        brand_stats (pd.DataFrame, optional): 品牌统计特征，用于测试数据
        
    Returns:
        tuple: (处理后的DataFrame, 品牌统计特征)
    """
    print("开始特征工程处理...")
    
    # 创建数据副本，避免修改原始数据
    df_processed = df.copy()
    
    # a. 价格处理：根据EDA.md建议进行对数变换处理右偏分布
    print("a. 价格处理：进行对数变换...")
    if 'price' in df_processed.columns:
        df_processed['price_log'] = np.log1p(df_processed['price'])
        print(f"   原始价格范围: {df_processed['price'].min():.2f} - {df_processed['price'].max():.2f}")
        print(f"   对数价格范围: {df_processed['price_log'].min():.4f} - {df_processed['price_log'].max():.4f}")
    else:
        print("   测试数据无price列，跳过价格处理")
    
    # b. 日期特征：计算与base_date(2000-01-01)相差的天数
    print("b. 日期特征处理...")
    base_date = pd.to_datetime('2000-01-01')
    
    # 转换日期格式
    df_processed['regDate_parsed'] = pd.to_datetime(df_processed['regDate'], format='%Y%m%d', errors='coerce')
    df_processed['creatDate_parsed'] = pd.to_datetime(df_processed['creatDate'], format='%Y%m%d', errors='coerce')
    
    # 计算与base_date的天数差
    df_processed['regDate_diff'] = (df_processed['regDate_parsed'] - base_date).dt.days
    df_processed['creatDate_diff'] = (df_processed['creatDate_parsed'] - base_date).dt.days
    
    # 计算汽车年龄（年）
    df_processed['car_age'] = (df_processed['creatDate_parsed'] - df_processed['regDate_parsed']).dt.days / 365.25
    
    print(f"   注册日期范围: {df_processed['regDate_parsed'].min()} 到 {df_processed['regDate_parsed'].max()}")
    print(f"   汽车年龄范围: {df_processed['car_age'].min():.2f} - {df_processed['car_age'].max():.2f} 年")
    
    # c. 数值特征处理：对power列进行分位数裁剪（裁剪头尾0.5%的极端值）
    print("c. 数值特征处理：power列分位数裁剪...")
    power_lower = df_processed['power'].quantile(0.005)
    power_upper = df_processed['power'].quantile(0.995)
    
    print(f"   power裁剪前范围: {df_processed['power'].min()} - {df_processed['power'].max()}")
    print(f"   裁剪阈值: {power_lower:.2f} - {power_upper:.2f}")
    
    df_processed['power'] = df_processed['power'].clip(lower=power_lower, upper=power_upper)
    print(f"   power裁剪后范围: {df_processed['power'].min()} - {df_processed['power'].max()}")
    
    # d. 类别特征处理：将notRepairedDamage列的'0.0'和'1.0'转换为数字0和1
    print("d. 类别特征处理：notRepairedDamage转换...")
    print(f"   notRepairedDamage原始值分布:")
    print(df_processed['notRepairedDamage'].value_counts())
    
    # 转换字符串为数值
    df_processed['notRepairedDamage'] = df_processed['notRepairedDamage'].replace({
        '0.0': 0,
        '1.0': 1,
        '-': np.nan  # 将'-'标记为缺失值
    })
    
    print(f"   notRepairedDamage转换后分布:")
    print(df_processed['notRepairedDamage'].value_counts(dropna=False))
    
    # e. 统计特征（关键）：按brand分组计算价格统计值
    print("e. 统计特征：按brand计算价格统计值...")
    if 'price' in df_processed.columns:
        brand_stats = df_processed.groupby('brand')['price'].agg([
            ('brand_price_mean', 'mean'),
            ('brand_price_median', 'median'),
            ('brand_price_max', 'max'),
            ('brand_price_min', 'min'),
            ('brand_price_std', 'std'),
            ('brand_price_count', 'count')
        ]).reset_index()
        
        # 合并统计特征回原DataFrame
        df_processed = df_processed.merge(brand_stats, on='brand', how='left')
        
        print(f"   品牌统计特征已添加: {list(brand_stats.columns[1:])}")
        print(f"   品牌数量: {len(brand_stats)}")
    elif brand_stats is not None:
        # 使用训练数据的品牌统计特征
        df_processed = df_processed.merge(brand_stats, on='brand', how='left')
        print(f"   使用训练数据的品牌统计特征")
    else:
        print("   测试数据无price列且无brand_stats，跳过品牌统计特征")
    
    # f. 缺失值填充
    print("f. 缺失值填充...")
    
    # 使用-1填充notRepairedDamage的缺失值
    df_processed['notRepairedDamage'] = df_processed['notRepairedDamage'].fillna(-1)
    
    # 使用众数填充分类特征
    categorical_features = ['bodyType', 'fuelType', 'gearbox']
    for feature in categorical_features:
        if feature in df_processed.columns:
            mode_value = df_processed[feature].mode()[0] if not df_processed[feature].mode().empty else 0
            df_processed[feature] = df_processed[feature].fillna(mode_value)
            print(f"   {feature}: 使用众数 {mode_value} 填充")
    
    # 使用中位数填充数值特征
    numerical_features = df_processed.select_dtypes(include=[np.number]).columns.tolist()
    # 排除不需要填充的特征
    exclude_features = ['SaleID', 'name', 'price', 'price_log', 'regDate', 'creatDate']
    numerical_features = [col for col in numerical_features if col not in exclude_features]
    
    for feature in numerical_features:
        if df_processed[feature].isnull().sum() > 0:
            median_value = df_processed[feature].median()
            df_processed[feature] = df_processed[feature].fillna(median_value)
            print(f"   {feature}: 使用中位数 {median_value:.2f} 填充")
    
    # g. 删除无用列
    print("g. 删除无用列...")
    columns_to_drop = [
        'SaleID',  # ID列
        'name',    # 名称编码，信息量有限
        'regDate', 'creatDate',  # 原始日期列，已转换为其他特征
        'regDate_parsed', 'creatDate_parsed',  # 中间处理列
        'offerType'  # 全部为0，无信息量
    ]
    
    # 只删除存在的列
    columns_to_drop = [col for col in columns_to_drop if col in df_processed.columns]
    df_processed = df_processed.drop(columns=columns_to_drop)
    
    print(f"   删除的列: {columns_to_drop}")
    print(f"   处理后特征数量: {df_processed.shape[1]}")
    
    # 检查最终数据质量
    print("\n最终数据质量检查:")
    print(f"   数据形状: {df_processed.shape}")
    print(f"   缺失值总数: {df_processed.isnull().sum().sum()}")
    
    if df_processed.isnull().sum().sum() > 0:
        print("   剩余缺失值分布:")
        missing_summary = df_processed.isnull().sum()
        missing_summary = missing_summary[missing_summary > 0]
        print(missing_summary)
    
    print("特征工程处理完成！")
    
    # 返回处理后的数据和品牌统计特征（如果有的话）
    if 'price' in df_processed.columns and 'brand_stats' in locals():
        return df_processed, brand_stats
    else:
        return df_processed, None


def train_and_predict():
    """
    训练和预测主函数
    """
    print("=" * 60)
    print("开始训练和预测流程")
    print("=" * 60)
    
    # 1. 加载训练数据
    print("\n1. 加载训练数据...")
    train_df = pd.read_csv('used_car_train_20200313.csv', sep=' ')
    print(f"训练数据形状: {train_df.shape}")
    
    # 2. 调用feature_engineering函数处理训练数据
    print("\n2. 对训练数据进行特征工程...")
    train_processed, brand_stats = feature_engineering(train_df)
    print(f"处理后训练数据形状: {train_processed.shape}")
    
    # 3. 定义特征X和目标y
    print("\n3. 定义特征和目标变量...")
    # 排除price和SaleID（如果存在）外的所有列作为特征
    exclude_cols = ['price']
    if 'SaleID' in train_processed.columns:
        exclude_cols.append('SaleID')
    
    X = train_processed.drop(columns=exclude_cols)
    y = train_processed['price']
    
    print(f"特征数量: {X.shape[1]}")
    print(f"特征列表: {list(X.columns)}")
    print(f"目标变量范围: {y.min():.2f} - {y.max():.2f}")
    
    # 4. 对类别型特征进行标签编码
    print("\n4. 对类别型特征进行标签编码...")
    categorical_features = []
    label_encoders = {}
    
    for col in X.columns:
        if X[col].dtype == 'object' or X[col].nunique() < 20:  # 假设类别特征
            categorical_features.append(col)
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            label_encoders[col] = le
            print(f"   {col}: 编码完成，唯一值数量: {X[col].nunique()}")
    
    print(f"类别特征数量: {len(categorical_features)}")
    
    # 5. 划分训练集和验证集
    print("\n5. 划分训练集和验证集...")
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=True
    )
    
    print(f"训练集大小: {X_train.shape}")
    print(f"验证集大小: {X_val.shape}")
    
    # 6. 使用LightGBM进行训练
    print("\n6. 开始LightGBM训练...")
    
    # 设置LightGBM参数
    lgb_params = {
        'objective': 'regression',
        'metric': 'mae',
        'boosting_type': 'gbdt',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.9,
        'bagging_fraction': 0.8,
        'bagging_freq': 5,
        'verbose': -1,
        'random_state': 42
    }
    
    # 创建LightGBM数据集
    train_data = lgb.Dataset(X_train, label=y_train)
    val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
    
    # 训练模型
    model = lgb.train(
        lgb_params,
        train_data,
        valid_sets=[train_data, val_data],
        valid_names=['train', 'valid'],
        num_boost_round=2000,
        callbacks=[
            lgb.early_stopping(stopping_rounds=100, verbose=True),
            lgb.log_evaluation(period=100)
        ]
    )
    
    # 7. 在验证集上进行预测并计算MAE
    print("\n7. 验证集预测和评估...")
    y_val_pred = model.predict(X_val, num_iteration=model.best_iteration)
    mae_score = mean_absolute_error(y_val, y_val_pred)
    
    print(f"验证集MAE分数: {mae_score:.4f}")
    print(f"最佳迭代次数: {model.best_iteration}")
    
    # 8. 加载测试数据并进行预测
    print("\n8. 加载测试数据并进行预测...")
    test_df = pd.read_csv('used_car_testB_20200421.csv', sep=' ')
    print(f"测试数据形状: {test_df.shape}")
    
    # 对测试数据进行相同的特征工程处理
    test_processed, _ = feature_engineering(test_df, brand_stats)
    print(f"处理后测试数据形状: {test_processed.shape}")
    
    # 准备测试特征
    X_test = test_processed.drop(columns=['price'] if 'price' in test_processed.columns else [])
    
    # 对测试数据进行相同的标签编码
    for col in categorical_features:
        if col in X_test.columns:
            # 处理测试集中可能存在的新的类别值
            X_test[col] = X_test[col].astype(str)
            # 对于训练集中不存在的类别值，使用训练集的第一个值
            X_test[col] = X_test[col].apply(
                lambda x: label_encoders[col].transform([x])[0] 
                if x in label_encoders[col].classes_ 
                else label_encoders[col].transform([label_encoders[col].classes_[0]])[0]
            )
    
    # 确保测试集包含训练集的所有特征
    missing_cols = set(X.columns) - set(X_test.columns)
    if missing_cols:
        print(f"测试集缺少特征: {missing_cols}")
        for col in missing_cols:
            X_test[col] = 0  # 用0填充缺失的特征
    
    # 确保测试集特征顺序与训练集一致
    X_test = X_test[X.columns]
    
    # 进行预测
    y_test_pred = model.predict(X_test, num_iteration=model.best_iteration)
    
    print(f"测试集预测完成，预测数量: {len(y_test_pred)}")
    print(f"预测价格范围: {y_test_pred.min():.2f} - {y_test_pred.max():.2f}")
    
    # 9. 创建提交文件
    print("\n9. 创建提交文件...")
    
    # 获取测试集的SaleID（如果存在）
    if 'SaleID' in test_df.columns:
        submission_df = pd.DataFrame({
            'SaleID': test_df['SaleID'],
            'price': y_test_pred
        })
    else:
        # 如果没有SaleID，使用索引
        submission_df = pd.DataFrame({
            'SaleID': range(len(y_test_pred)),
            'price': y_test_pred
        })
    
    # 保存提交文件
    submission_file = 'submission.csv'
    submission_df.to_csv(submission_file, index=False)
    
    print(f"提交文件已保存: {submission_file}")
    print(f"提交文件形状: {submission_df.shape}")
    print(f"提交文件预览:")
    print(submission_df.head())
    
    # 10. 特征重要性分析
    print("\n10. 特征重要性分析...")
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importance(importance_type='gain')
    }).sort_values('importance', ascending=False)
    
    print("Top 10 重要特征:")
    print(feature_importance.head(10))
    
    return model, mae_score, submission_df


def main():
    """
    主函数：执行完整的训练和预测流程
    """
    try:
        # 执行训练和预测
        model, mae_score, submission_df = train_and_predict()
        
        print("\n" + "=" * 60)
        print("训练和预测完成！")
        print("=" * 60)
        print(f"最终验证集MAE分数: {mae_score:.4f}")
        print(f"提交文件已生成: submission.csv")
        print(f"提交文件包含 {len(submission_df)} 条预测结果")
        
    except Exception as e:
        print(f"程序执行出错: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
