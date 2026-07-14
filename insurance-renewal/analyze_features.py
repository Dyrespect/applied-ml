#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
分析逻辑回归特征编码含义
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

def analyze_feature_encoding():
    """分析特征编码含义"""
    
    # 读取数据
    df = pd.read_excel('policy_data.xlsx')
    
    # 需要编码的分类变量
    categorical_columns = [
        'gender', 'birth_region', 'insurance_region', 'income_level',
        'education_level', 'occupation', 'marital_status', 'policy_type',
        'policy_term', 'claim_history'
    ]
    
    print("特征编码分析")
    print("="*60)
    
    encoding_info = {}
    
    for col in categorical_columns:
        if col in df.columns:
            le = LabelEncoder()
            encoded_values = le.fit_transform(df[col])
            
            # 创建编码映射
            encoding_map = dict(zip(le.classes_, le.transform(le.classes_)))
            encoding_info[col] = {
                'mapping': encoding_map,
                'values': df[col].value_counts().to_dict()
            }
            
            print(f"\n{col} 编码映射:")
            for original, encoded in encoding_map.items():
                count = df[col].value_counts()[original]
                print(f"  {original} -> {encoded} (数量: {count})")
    
    return encoding_info, df

if __name__ == "__main__":
    encoding_info, df = analyze_feature_encoding()
