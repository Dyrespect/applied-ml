import os
import warnings
from typing import Tuple, Dict, Any, List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_squared_error
import math

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 忽略警告
warnings.filterwarnings('ignore')


def prepare_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """准备数据：合并聚合数据和SHIBOR利率"""
    workspace_dir = os.environ.get("DATA_DIR", "data")
    
    # 读取聚合数据
    agg_path = os.path.join(workspace_dir, "agg_2014_03_to_2014_08.csv")
    agg_df = pd.read_csv(agg_path, parse_dates=["report_date"])
    
    # 读取SHIBOR数据
    shibor_path = os.path.join(workspace_dir, "mfd_bank_shibor.csv")
    shibor_df = pd.read_csv(shibor_path)
    shibor_df["mfd_date"] = pd.to_datetime(shibor_df["mfd_date"].astype(str), format="%Y%m%d")
    
    # 合并数据，使用隔夜利率作为外部特征
    merged_df = pd.merge(
        agg_df, 
        shibor_df[["mfd_date", "Interest_O_N"]], 
        left_on="report_date", 
        right_on="mfd_date", 
        how="left"
    )
    
    # 删除多余的列
    merged_df = merged_df.drop("mfd_date", axis=1)
    
    # 确保数据按日期排序
    merged_df = merged_df.sort_values("report_date").reset_index(drop=True)
    
    # 填充缺失的利率数据（使用前向填充）
    merged_df["Interest_O_N"] = merged_df["Interest_O_N"].fillna(method="ffill")
    
    print(f"数据准备完成，总记录数: {len(merged_df)}")
    print(f"日期范围: {merged_df['report_date'].min()} 到 {merged_df['report_date'].max()}")
    print(f"缺失值检查:")
    print(merged_df.isnull().sum())
    
    return merged_df


def split_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """数据分割：训练集(3-7月) vs 验证集(8月)"""
    # 训练集：2014-03-01 到 2014-07-31
    train_mask = (df["report_date"] >= "2014-03-01") & (df["report_date"] <= "2014-07-31")
    train_df = df[train_mask].copy()
    
    # 验证集：2014-08-01 到 2014-08-31
    val_mask = (df["report_date"] >= "2014-08-01") & (df["report_date"] <= "2014-08-31")
    val_df = df[val_mask].copy()
    
    print(f"训练集记录数: {len(train_df)}")
    print(f"验证集记录数: {len(val_df)}")
    
    return train_df, val_df


def test_sarimax_models(y: np.ndarray, exog: np.ndarray, 
                       model_configs: List[Dict]) -> Tuple[Dict, float]:
    """测试多个SARIMAX模型配置，返回最佳模型"""
    best_aic = float('inf')
    best_config = None
    
    print(f"测试 {len(model_configs)} 种模型配置...")
    
    for i, config in enumerate(model_configs):
        try:
            model = SARIMAX(
                y,
                exog=exog,
                order=config['order'],
                seasonal_order=config['seasonal_order'],
                enforce_stationarity=False,
                enforce_invertibility=False
            )
            fitted_model = model.fit(disp=False, maxiter=100)
            
            if fitted_model.aic < best_aic:
                best_aic = fitted_model.aic
                best_config = config
                
            print(f"配置 {i+1}: {config['name']} - AIC: {fitted_model.aic:.2f}")
                
        except Exception as e:
            print(f"配置 {i+1}: {config['name']} - 失败: {str(e)[:50]}...")
            continue
    
    if best_config is None:
        # 使用最简单的配置作为后备
        best_config = {
            'name': 'Simple ARIMA(1,1,1)',
            'order': (1, 1, 1),
            'seasonal_order': (0, 0, 0, 0)
        }
        best_aic = float('inf')
    
    print(f"最佳配置: {best_config['name']} - AIC: {best_aic:.2f}")
    return best_config, best_aic


def find_best_models(train_df: pd.DataFrame) -> Tuple[Dict, Dict]:
    """寻找最优的SARIMAX模型参数"""
    print("\n=== 寻找最优模型参数 ===")
    
    # 准备训练数据
    y_purchase = train_df["total_purchase_amt"].values
    y_redeem = train_df["total_redeem_amt"].values
    exog = train_df[["Interest_O_N"]].values
    
    # 定义模型配置
    model_configs = [
        # 简单ARIMA模型
        {'name': 'ARIMA(1,0,1)', 'order': (1, 0, 1), 'seasonal_order': (0, 0, 0, 0)},
        {'name': 'ARIMA(2,0,2)', 'order': (2, 0, 2), 'seasonal_order': (0, 0, 0, 0)},
        {'name': 'ARIMA(1,0,2)', 'order': (1, 0, 2), 'seasonal_order': (0, 0, 0, 0)},
        {'name': 'ARIMA(2,0,1)', 'order': (2, 0, 1), 'seasonal_order': (0, 0, 0, 0)},
        
        # 带季节性的SARIMA模型
        {'name': 'SARIMA(1,0,1)x(1,0,1,7)', 'order': (1, 0, 1), 'seasonal_order': (1, 0, 1, 7)},
        {'name': 'SARIMA(1,0,1)x(0,1,1,7)', 'order': (1, 0, 1), 'seasonal_order': (0, 1, 1, 7)},
        {'name': 'SARIMA(2,0,1)x(1,0,0,7)', 'order': (2, 0, 1), 'seasonal_order': (1, 0, 0, 7)},
        {'name': 'SARIMA(1,0,2)x(0,1,0,7)', 'order': (1, 0, 2), 'seasonal_order': (0, 1, 0, 7)},
    ]
    
    # 申购模型参数搜索（平稳序列，d=0）
    print("为申购金额寻找最优SARIMAX模型...")
    purchase_config, purchase_aic = test_sarimax_models(y_purchase, exog, model_configs)
    
    # 赎回模型参数搜索（非平稳序列，d=1）
    print("\n为赎回金额寻找最优SARIMAX模型...")
    # 为赎回模型调整配置，使用d=1
    redeem_configs = []
    for config in model_configs:
        redeem_config = config.copy()
        if config['order'][1] == 0:  # 如果d=0，改为d=1
            order = list(config['order'])
            order[1] = 1
            redeem_config['order'] = tuple(order)
            redeem_config['name'] = redeem_config['name'].replace('d=0', 'd=1')
        redeem_configs.append(redeem_config)
    
    redeem_config, redeem_aic = test_sarimax_models(y_redeem, exog, redeem_configs)
    
    print(f"\n申购模型最优配置: {purchase_config['name']}, AIC: {purchase_aic:.2f}")
    print(f"赎回模型最优配置: {redeem_config['name']}, AIC: {redeem_aic:.2f}")
    
    return purchase_config, redeem_config


def backtest_models(train_df: pd.DataFrame, val_df: pd.DataFrame, 
                   purchase_config: Dict, redeem_config: Dict) -> Dict[str, float]:
    """在验证集上进行回测"""
    print("\n=== 模型回测 ===")
    
    # 准备数据
    train_purchase = train_df["total_purchase_amt"].values
    train_redeem = train_df["total_redeem_amt"].values
    train_exog = train_df[["Interest_O_N"]].values
    
    val_purchase = val_df["total_purchase_amt"].values
    val_redeem = val_df["total_redeem_amt"].values
    val_exog = val_df[["Interest_O_N"]].values
    
    # 训练申购模型
    print("训练申购模型...")
    sarimax_purchase = SARIMAX(
        train_purchase,
        exog=train_exog,
        order=purchase_config['order'],
        seasonal_order=purchase_config['seasonal_order'],
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    fitted_purchase = sarimax_purchase.fit(disp=False)
    
    # 训练赎回模型
    print("训练赎回模型...")
    sarimax_redeem = SARIMAX(
        train_redeem,
        exog=train_exog,
        order=redeem_config['order'],
        seasonal_order=redeem_config['seasonal_order'],
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    fitted_redeem = sarimax_redeem.fit(disp=False)
    
    # 在验证集上预测
    print("在验证集上进行预测...")
    fc_purchase = fitted_purchase.forecast(steps=len(val_df), exog=val_exog)
    fc_redeem = fitted_redeem.forecast(steps=len(val_df), exog=val_exog)
    
    # 计算RMSE
    rmse_purchase = math.sqrt(mean_squared_error(val_purchase, fc_purchase))
    rmse_redeem = math.sqrt(mean_squared_error(val_redeem, fc_redeem))
    
    print(f"申购模型验证集RMSE: {rmse_purchase:,.2f}")
    print(f"赎回模型验证集RMSE: {rmse_redeem:,.2f}")
    
    return {
        "purchase_rmse": rmse_purchase,
        "redeem_rmse": rmse_redeem,
        "fitted_purchase": fitted_purchase,
        "fitted_redeem": fitted_redeem
    }


def final_training_and_prediction(full_df: pd.DataFrame, 
                                purchase_config: Dict, redeem_config: Dict) -> pd.DataFrame:
    """在完整数据上重新训练并预测9月份"""
    print("\n=== 最终训练与预测 ===")
    
    # 准备完整训练数据
    y_purchase = full_df["total_purchase_amt"].values
    y_redeem = full_df["total_redeem_amt"].values
    exog = full_df[["Interest_O_N"]].values
    
    # 训练最终模型
    print("训练最终申购模型...")
    final_purchase = SARIMAX(
        y_purchase,
        exog=exog,
        order=purchase_config['order'],
        seasonal_order=purchase_config['seasonal_order'],
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    fitted_purchase = final_purchase.fit(disp=False)
    
    print("训练最终赎回模型...")
    final_redeem = SARIMAX(
        y_redeem,
        exog=exog,
        order=redeem_config['order'],
        seasonal_order=redeem_config['seasonal_order'],
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    fitted_redeem = final_redeem.fit(disp=False)
    
    # 准备9月份的外部特征（使用8月最后一天的利率）
    last_interest = full_df["Interest_O_N"].iloc[-1]
    forecast_exog = np.full((30, 1), last_interest)  # 假设9月利率保持稳定
    
    # 预测9月份
    print("预测2014年9月份...")
    fc_purchase = fitted_purchase.forecast(steps=30, exog=forecast_exog)
    fc_redeem = fitted_redeem.forecast(steps=30, exog=forecast_exog)
    
    # 创建预测结果DataFrame
    forecast_dates = pd.date_range(start="2014-09-01", end="2014-09-30", freq="D")
    forecast_df = pd.DataFrame({
        "report_date": forecast_dates.strftime("%Y-%m-%d"),
        "purchase": np.maximum(fc_purchase, 0),  # 确保非负
        "redeem": np.maximum(fc_redeem, 0)
    })
    
    return forecast_df


def save_results(forecast_df: pd.DataFrame) -> None:
    """保存预测结果到指定格式"""
    workspace_dir = os.environ.get("DATA_DIR", "data")
    output_path = os.path.join(workspace_dir, "improved_forecast_2014_09.csv")
    
    # 保存为指定格式
    forecast_df.to_csv(output_path, index=False)
    print(f"预测结果已保存到: {output_path}")
    
    # 显示预测结果
    print("\n预测结果预览:")
    print(forecast_df.head(10))
    print("...")
    print(forecast_df.tail(5))


def create_visualization(full_df: pd.DataFrame, forecast_df: pd.DataFrame) -> None:
    """创建历史+预测的可视化图表"""
    print("\n=== 创建可视化图表 ===")
    
    workspace_dir = os.environ.get("DATA_DIR", "data")
    output_path = os.path.join(workspace_dir, "improved_history_plus_forecast.png")
    
    # 准备预测数据
    forecast_df["report_date"] = pd.to_datetime(forecast_df["report_date"])
    
    plt.figure(figsize=(16, 10))
    
    # 历史数据
    plt.plot(full_df["report_date"], full_df["total_purchase_amt"], 
             label="历史申购金额", color="#1f77b4", linewidth=2)
    plt.plot(full_df["report_date"], full_df["total_redeem_amt"], 
             label="历史赎回金额", color="#ff7f0e", linewidth=2)
    
    # 预测数据
    plt.plot(forecast_df["report_date"], forecast_df["purchase"], 
             label="预测申购金额(2014-09)", color="#1f77b4", linestyle="--", linewidth=2)
    plt.plot(forecast_df["report_date"], forecast_df["redeem"], 
             label="预测赎回金额(2014-09)", color="#ff7f0e", linestyle="--", linewidth=2)
    
    # 添加分割线
    plt.axvline(x=pd.Timestamp("2014-08-31"), color="red", linestyle=":", alpha=0.7, label="训练/预测分界线")
    
    plt.title("改进的SARIMAX模型：申购与赎回金额预测(2014-03~2014-09)", 
              fontsize=16, fontweight='bold', pad=20)
    plt.xlabel("报告日期", fontsize=12)
    plt.ylabel("金额", fontsize=12)
    plt.legend(fontsize=11, loc="upper left")
    plt.grid(True, alpha=0.3, linestyle="--")
    
    # 设置x轴
    ax = plt.gca()
    ax.set_xlim(pd.Timestamp("2014-03-01"), pd.Timestamp("2014-09-30"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"可视化图表已保存到: {output_path}")


def main():
    """主函数"""
    print("=== 改进的SARIMAX预测系统（稳健参数选择） ===")
    
    # 1. 数据准备
    full_df = prepare_data()
    
    # 2. 数据分割
    train_df, val_df = split_data(full_df)
    
    # 3. 寻找最优模型
    purchase_config, redeem_config = find_best_models(train_df)
    
    # 4. 回测验证
    backtest_results = backtest_models(train_df, val_df, purchase_config, redeem_config)
    
    # 5. 最终训练与预测
    forecast_df = final_training_and_prediction(full_df, purchase_config, redeem_config)
    
    # 6. 保存结果
    save_results(forecast_df)
    
    # 7. 创建可视化
    create_visualization(full_df, forecast_df)
    
    print("\n=== 预测完成 ===")
    print(f"申购模型验证RMSE: {backtest_results['purchase_rmse']:,.2f}")
    print(f"赎回模型验证RMSE: {backtest_results['redeem_rmse']:,.2f}")


if __name__ == "__main__":
    main()
