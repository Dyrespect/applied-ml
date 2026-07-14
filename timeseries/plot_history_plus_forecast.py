import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


# 中文显示
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def main() -> None:
    workspace_dir = os.environ.get("DATA_DIR", "data")
    hist_csv = os.path.join(workspace_dir, "agg_2014_03_to_2014_08.csv")
    forecast_csv = os.path.join(workspace_dir, "forecast_2014_09.csv")
    output_png = os.path.join(workspace_dir, "history_plus_2014_09_forecast.png")

    # 历史数据
    hist = pd.read_csv(hist_csv, parse_dates=["report_date"])\
             .sort_values("report_date")

    # 未来预测
    fc = pd.read_csv(forecast_csv)
    fc["report_date"] = pd.to_datetime(fc["report_date"])  # 已是YYYY-MM-DD

    # 画图
    plt.figure(figsize=(14, 8))

    # 历史：申购、赎回
    plt.plot(hist["report_date"], hist["total_purchase_amt"], label="历史申购", color="#1f77b4")
    plt.plot(hist["report_date"], hist["total_redeem_amt"], label="历史赎回", color="#ff7f0e")

    # 预测：申购、赎回
    plt.plot(fc["report_date"], fc["purchase"], label="预测申购(2014-09)", linestyle="--", color="#1f77b4")
    plt.plot(fc["report_date"], fc["redeem"], label="预测赎回(2014-09)", linestyle="--", color="#ff7f0e")

    plt.title("2014-03~2014-09 申购与赎回金额(历史+预测)", fontsize=16, fontweight='bold', pad=20)
    plt.xlabel("报告日期", fontsize=12)
    plt.ylabel("金额", fontsize=12)
    plt.legend(loc="upper left")
    plt.grid(True, linestyle="--", alpha=0.3)

    # x轴：2014-03 到 2014-09
    ax = plt.gca()
    ax.set_xlim(pd.Timestamp("2014-03-01"), pd.Timestamp("2014-09-30"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax.xaxis.set_minor_locator(mdates.MonthLocator())
    plt.xticks(rotation=45)

    plt.tight_layout()
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    print(f"图表已保存至: {output_png}")


if __name__ == "__main__":
    main()


