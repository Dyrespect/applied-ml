#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
二手车数据探索脚本
用于加载和初步分析二手车训练数据
"""

import pandas as pd

# 设置pandas显示选项，显示所有列
pd.set_option('display.max_columns', None)

# 读取训练数据文件
print("正在读取数据文件...")
df = pd.read_csv('used_car_train_20200313.csv', sep=' ')

print("=" * 50)
print("数据基本信息")
print("=" * 50)

# 显示数据前5行
print("\n数据前5行:")
print(df.head())

print("\n" + "=" * 50)
print("数据详细信息")
print("=" * 50)

# 显示数据信息
print("\n数据信息:")
print(df.info())

print("\n" + "=" * 50)
print("数据统计描述")
print("=" * 50)

# 显示数据统计描述
print("\n数据统计描述:")
print(df.describe())

print("\n" + "=" * 50)
print("数据探索完成")
print("=" * 50)
