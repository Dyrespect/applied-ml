# applied-ml

四个应用机器学习项目，覆盖时间序列预测、二分类、回归和工具调用 Agent。约 4,100 行 Python。

数据不随仓库分发（体积和来源的关系），每个子目录的说明里给了获取方式。代码里的数据路径都走 `DATA_DIR` 环境变量，默认读 `./data`。

---

## timeseries — 资金流入流出预测 / 股价预测 (SARIMAX, Prophet)

阿里天池「资金流入流出预测」赛题：给定用户申购赎回流水，预测下个月每日的资金流入流出。

从一个基础 ARIMA 出发，逐步做到能用：

| 文件 | 做的事 |
|---|---|
| `improved_sarimax_manual.py` | ADF 平稳性检验定差分阶数，手工网格搜索 (p,d,q)×(P,D,Q,s)，按 AIC 选型 |
| `robust_sarimax_forecast.py` | 加了收敛失败回退和异常值截断——真实数据里 SARIMAX 经常不收敛，直接崩 |
| `final_improved_forecast.py` | 定稿版本，周期性 s=7（申购赎回有明显的星期效应） |
| `predict_688692SH_seasonal.py` / `predict_688692SH_prophet.py` | 同一套方法迁移到个股日线，SARIMAX 和 Prophet 对照 |
| `sales_prediction.py` | 销量预测 |

**做这个学到的东西**：时间序列上，模型选型带来的收益远小于把周期项找对。星期效应识别出来之前，怎么调阶数都在原地打转。

数据：[天池 Purchase and Redemption Data](https://tianchi.aliyun.com/dataset/dataDetail?dataId=2) — `user_balance_table.csv` / `mfd_bank_shibor.csv` / `mfd_day_share_interest.csv`

## insurance-renewal — 保险续保预测 (逻辑回归 / 决策树)

保单续约的二分类。1,689 行，重点在特征工程和可解释性，不在模型本身。

- `eda_analysis.py` — 分布、相关性热力图、各特征与续保率的关系
- `logistic_regression_model.py` — 逻辑回归，输出系数可视化（哪个变量在推高/压低续保率，方向和量级）
- `decision_tree_model.py` — 决策树 + GridSearchCV 调参，画出树结构和叶子节点分布

`决策树解释.md` 和 `逻辑回归解释.md` 是我读模型输出的笔记——业务方要的不是 AUC，是「为什么这个人不续保」。

数据不公开（来源未确认），仓库里保留了跑出来的图。

## used-car-price — 二手车价格预测 (LightGBM)

阿里天池二手车交易价格预测。

- `eda_analysis.py` — 字段理解、缺失值、匿名特征 v_0..v_14 的分布
- `process_and_train.py` — 特征工程 + LightGBM 回归

特征工程做了三件事：价格 `log1p` 变换（长尾分布，直接回归会被高价车拽偏）、注册日期到售出日期的时间差分、品牌维度的统计特征（count / mean / std）。

`EDA.md` / `特征工程.md` / `字段含义.md` 是分析过程。

数据：[天池二手车交易价格预测](https://tianchi.aliyun.com/competition/entrance/231784/information) — 训练集 54MB，仓库不带。

## mcp-agent — 高德 MCP 旅行规划

`hangzhou_travel_planner.py` — 用 qwen-agent 接高德地图 MCP server，把「帮我规划杭州两日游」拆成地点检索、路线规划、时间编排几步工具调用。

Function Calling / MCP 的一个小样。真正的 Agent 系统在另外两个仓：
- [longrun-agent](https://github.com/Dyrespect/longrun-agent) — 跨 context window 的长时自主编码 agent
- [novel-killer](https://github.com/Dyrespect/novel-killer) — 4 Agent 协作 + RAG/GraphRAG 长篇生成

---

## 跑起来

```bash
pip install -r requirements.txt
DATA_DIR=./data python timeseries/final_improved_forecast.py
```

## License

MIT
