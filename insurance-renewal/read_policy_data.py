#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
读取policy_data.xlsx文件并输出前五行数据
"""

import pandas as pd
import os

def read_policy_data():
    """
    读取policy_data.xlsx文件并输出前五行数据
    """
    try:
        # 获取当前脚本所在目录
        current_dir = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(current_dir, 'policy_data.xlsx')
        
        # 检查文件是否存在
        if not os.path.exists(file_path):
            print(f"错误：文件 {file_path} 不存在")
            return
        
        # 读取Excel文件
        print("正在读取policy_data.xlsx文件...")
        df = pd.read_excel(file_path)
        
        # 显示数据基本信息
        print(f"数据形状：{df.shape}")
        print(f"列名：{list(df.columns)}")
        print("\n" + "="*50)
        print("前五行数据：")
        print("="*50)
        
        # 输出前五行数据
        print(df.head())
        
        # 显示数据类型信息
        print("\n" + "="*50)
        print("数据类型信息：")
        print("="*50)
        print(df.dtypes)
        
    except FileNotFoundError:
        print("错误：找不到policy_data.xlsx文件")
    except Exception as e:
        print(f"读取文件时发生错误：{str(e)}")

if __name__ == "__main__":
    read_policy_data()
