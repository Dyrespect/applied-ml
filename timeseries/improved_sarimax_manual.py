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
import itertools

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


def grid_search_sarimax(y: np.ndarray, exog: np.ndarray, 
                       p_values: List[int], d_values: List[int], q_values: List[int],
                       P_values: List[int], D_values: List[int], Q_values: List[int], 
                       m: int = 7) -> Tuple[Tuple, float]:
    """网格搜索最优SARIMAX参数"""
    best_aic = float('inf')
    best_params = None
    
    # 生成所有参数组合
    param_combinations = list(itertools.product(p_values, d_values, q_values, P_values, D_values, Q_values))
    
    print(f"开始网格搜索，共 {len(param_combinations)} 种参数组合...")
    
    for i, (p, d, q, P, D, Q) in enumerate(param_combinations):
        try:
            model = SARIMAX(
                y,
                exog=exog,
                order=(p, d, q),
                seasonal_order=(P, D, Q, m),
                enforce_stationarity=False,
                enforce_invertibility=False
            )
            fitted_model = model.fit(disp=False, maxiter=50)
            
            if fitted_model.aic < best_aic:
                best_aic = fitted_model.aic
                best_params = ((p, d, q), (P, D, Q, m))
                
            if (i + 1) % 20 == 0:
                print(f"已测试 {i + 1}/{len(param_combinations)} 种组合，当前最佳AIC: {best_aic:.2f}")
                
        except Exception as e:
            continue
    
    print(f"网格搜索完成，最佳参数: {best_params}, AIC: {best_aic:.2f}")
    return best_params, best_aic


def find_best_models(train_df: pd.DataFrame) -> Tuple[Tuple, Tuple, Tuple, Tuple]:
    """寻找最优的SARIMAX模型参数"""
    print("\n=== 寻找最优模型参数 ===")
    
    # 准备训练数据
    y_purchase = train_df["total_purchase_amt"].values
    y_redeem = train_df["total_redeem_amt"].values
    exog = train_df[["Interest_O_N"]].values
    
    # 申购模型参数搜索（平稳序列，d=0）
    print("为申购金额寻找最优SARIMAX模型...")
    purchase_params, purchase_aic = grid_search_sarimax(
        y_purchase, exog,
        p_values=[0, 1, 2, 3],
        d_values=[0],  # 申购序列平稳
        q_values=[0, 1, 2, 3],
        P_values=[0, 1],
        D_values=[0, 1],
        Q_values=[0, 1]
    )
    
    # 赎回模型参数搜索（非平稳序列，d=1）
    print("\n为赎回金额寻找最优SARIMAX模型...")
    redeem_params, redeem_aic = grid_search_sarimax(
        y_redeem, exog,
        p_values=[0, 1, 2, 3],
        d_values=[1],  # 赎回序列非平稳
        q_values=[0, 1, 2, 3],
        P_values=[0, 1],
        D_values=[0, 1],
        Q_values=[0, 1]
    )
    
    print(f"\n申购模型最优参数: {purchase_params[0]} x {purchase_params[1]}, AIC: {purchase_aic:.2f}")
    print(f"赎回模型最优参数: {redeem_params[0]} x {redeem_params[1]}, AIC: {redeem_aic:.2f}")
    
    return purchase_params[0], purchase_params[1], redeem_params[0], redeem_params[1]


def backtest_models(train_df: pd.DataFrame, val_df: pd.DataFrame, 
                   purchase_order: Tuple, purchase_seasonal: Tuple,
                   redeem_order: Tuple, redeem_seasonal: Tuple) -> Dict[str, float]:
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
        order=purchase_order,
        seasonal_order=purchase_seasonal,
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    fitted_purchase = sarimax_purchase.fit(disp=False)
    
    # 训练赎回模型
    print("训练赎回模型...")
    sarimax_redeem = SARIMAX(
        train_redeem,
        exog=train_exog,
        order=redeem_order,
        seasonal_order=redeem_seasonal,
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
                                purchase_order: Tuple, purchase_seasonal: Tuple,
                                redeem_order: Tuple, redeem_seasonal: Tuple) -> pd.DataFrame:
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
        order=purchase_order,
        seasonal_order=purchase_seasonal,
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    fitted_purchase = final_purchase.fit(disp=False)
    
    print("训练最终赎回模型...")
    final_redeem = SARIMAX(
        y_redeem,
        exog=exog,
        order=redeem_order,
        seasonal_order=redeem_seasonal,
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
    print("=== 改进的SARIMAX预测系统（手动参数搜索） ===")
    
    # 1. 数据准备
    full_df = prepare_data()
    
    # 2. 数据分割
    train_df, val_df = split_data(full_df)
    
    # 3. 寻找最优模型
    purchase_order, purchase_seasonal, redeem_order, redeem_seasonal = find_best_models(train_df)
    
    # 4. 回测验证
    backtest_results = backtest_models(train_df, val_df, 
                                     purchase_order, purchase_seasonal,
                                     redeem_order, redeem_seasonal)
    
    # 5. 最终训练与预测
    forecast_df = final_training_and_prediction(full_df, 
                                              purchase_order, purchase_seasonal,
                                              redeem_order, redeem_seasonal)
    
    # 6. 保存结果
    save_results(forecast_df)
    
    # 7. 创建可视化
    create_visualization(full_df, forecast_df)
    
    print("\n=== 预测完成 ===")
    print(f"申购模型验证RMSE: {backtest_results['purchase_rmse']:,.2f}")
    print(f"赎回模型验证RMSE: {backtest_results['redeem_rmse']:,.2f}")


if __name__ == "__main__":
    main()
