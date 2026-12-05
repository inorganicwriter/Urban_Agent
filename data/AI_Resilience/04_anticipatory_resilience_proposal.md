# Anticipatory Urban Resilience: Reading Recovery Capacity from Everyday Mobility Rhythms

**事前城市韧性筛查：从灾前日常移动性节律预测冲击后恢复能力**

---

> **一句话定位 (Pitch).** 城市某一地块在灾难后能否快速恢复，并非灾后才显现的"结果"，也不只是其基础设施的"静态属性"，而是**早在灾难发生前数月的日常活动节律中就已被编码的、可预测的动态属性**。我们用城市已经拥有的高频流量数据，在灾难来临之前画出 500 m 粒度的"脆弱地图 (fragility atlas)"。

---

## 0. English Abstract (manuscript-ready draft)

Urban resilience is almost always measured either *retrospectively* — by observing how far activity drops and how slowly it recovers **after** a shock — or *statically*, through infrastructural and socioeconomic indices that ignore how a place actually functions day to day. Both are ill-suited to the central operational need of climate adaptation: deciding, **before the next extreme event**, which neighborhoods will struggle to recover. Here we propose that a place's post-shock recovery capacity is latent in its **everyday functional redundancy** — the degree to which its normal activity can already shift across times of day, day types, and substitutable destinations under routine micro-perturbations such as rain, holidays, and congestion. Using 5–15 minute, 500 m resolution human inflow time series for Beijing spanning up to 13 months, we (i) define a behavioral recovery-time constant τ for each grid cell following identified extreme-weather shocks, (ii) extract **pre-shock-only** rhythm features encoding functional redundancy, and (iii) show — against infrastructural, socioeconomic, and topological baselines, under spatial cross-validation — that everyday rhythm features carry predictive information about τ beyond what static indicators capture. The result is an *ex ante* fragility atlas and a reframing of the policy lever from "build more infrastructure" toward "diversify everyday function."

---

## 1. 研究背景与动机 (Background & Motivation)

### 1.1 操作性缺口

气候变化使极端降水、高温、复合型灾害的频率与强度上升。城市适应规划面临的**核心操作问题不是"灾后损失有多大"，而是"下一次灾难来临前，哪些地方最难恢复、应优先加固"**。这是一个**事前 (ex ante)、空间精细 (intra-city)、可排序 (prioritizable)** 的需求。

### 1.2 现有韧性测量的三种范式及其盲点

| 范式 | 代表做法 | 致命盲点 |
|------|----------|----------|
| **工程 / 拓扑韧性** | 路网、基础设施网络的连通性、介数中心性、渗流阈值 | **静态、供给侧**；只刻画"管道"，不刻画人如何使用城市；同样路网两地恢复力可天差地别 |
| **事后经验韧性** | 灾后用手机 / 社交媒体数据测活动"掉多深、多久回到基线"（恢复曲线） | **反应式**：只有灾难发生后才知道，对"下一次"无指导价值；无法事前排序 |
| **指数 / 调查韧性** | 社会经济脆弱性指数（如 BRIC）、社区韧性打分 | **粗（县/区级）、静态、非行为**；基础设施与收入相同的两格被打同分，掩盖真实差异 |

### 1.3 本研究的范式转换

我们把韧性从"灾后结果"或"静态属性"重构为**正常动态中一个可预测的属性**：

> **核心命题**：一个地块灾后的恢复能力，等价于它在平时已经展现出的"活动可重组的余量"。

这一转换之所以成立，依赖一个有机制的中介概念——**日常功能冗余 (everyday functional redundancy)**。

---

## 2. 理论框架 (Theoretical Framework)

### 2.1 机制：城市每天都在对自己做压力测试

一个地块如果在**平时的微扰动**（降雨、节假日、早晚高峰拥堵、周末模式切换）下，其活动就已经能在**不同时段、不同日型、可替代的相邻目的地**之间灵活迁移，说明该地块的功能不依赖单一时间窗或单一来源——它**天然具备重组余量**。当一次大冲击到来时，这种余量正是它快速恢复的物理基础。

因此：**正常时期的高频流量节律，在任何灾难之前，就已经携带了恢复力的信息。**

### 2.2 概念模型

设地块 \(i\) 的日常冗余为 \(R_i\)，灾后恢复时间常数为 \(\tau_i\)（越小恢复越快），暴露强度为 \(E_i\)（如灾时降水量），基础设施/社会经济为 \(X_i\)。理论预测：

\[
\tau_i = f(R_i,\; E_i,\; X_i), \qquad \frac{\partial \tau_i}{\partial R_i} < 0
\]

即**控制暴露与基础设施后，日常冗余越高，恢复越快**。

### 2.3 可证伪的假设

- **H1（可预测性）**：仅用**灾前**特征即可显著预测灾后 \(\tau_i\)，且优于静态基线。
- **H2（机制）**：日常功能冗余 \(R_i\) 在控制基础设施 \(X_i\) 与暴露 \(E_i\) 后，对 \(\tau_i\) 仍有显著负向作用（隔离"行为冗余"通道，排除其只是基础设施代理）。
- **H3（多维性）**：时间冗余（多峰、低峰谷比）与空间冗余（与邻格高可替代性）对 \(\tau_i\) 有**独立**贡献。
- **H4（经济意义）**：高 \(\tau_i\)（慢恢复）地块在灾后经济活力代理（夜间灯光 / POI 活跃度 / 充电流量）上呈现更深、更久的下降——即 \(\tau_i\) 不只是流量伪迹，而对应真实经济恢复。

---

## 3. 研究问题 (Research Questions)

1. **RQ1**：如何从高频 inflow 时序中**行为化地定义并稳健估计**地块级恢复时间常数 \(\tau_i\)？
2. **RQ2**：仅用**灾前**节律特征，\(\tau_i\) 的可预测性有多高？是否显著优于基础设施 / 社会经济 / 拓扑基线？
3. **RQ3**：在控制暴露与基础设施后，**日常功能冗余**是否仍是恢复力的独立、可解释的预测因子？
4. **RQ4**：由此生成的事前脆弱地图，能否识别出"看起来不危险、实际难恢复"的隐性脆弱地块，并被经济活力数据交叉验证？

---

## 4. 数据 (Data)

### 4.1 核心数据（本地已有）

| 数据 | 规模 / 分辨率 | 用途 |
|------|---------------|------|
| `北京市500m网格流入量及OD汇总数据/500grid/gaode_inflow_top10p.h5` | 30,145 时间步 × 5,853 网格，15 min，10 个月 | **主分析**（活跃网格，质量较好） |
| `gaode_inflow.h5` | 36,778 × 33,768，5 min，8 个月 | 高时间分辨率稳健性检验 |
| `gaode_inflow_final.h5` | 38,844 × 58,525，15 min，13 个月（**脏数据，需清洗**） | 最长窗口，做事件覆盖度扩展 |
| `beijing_grid500_coordinate.txt` | 61,840 网格（geoid_500, lon, lat） | 网格定位与空间邻接 |
| `北京矢量数据/` | 区县、六环、500 m 网格 SHP | 空间裁剪、制图底图 |
| `北京公交和地铁数据/` | 公交/地铁线站、路网 OSM | 基础设施基线特征 |
| `北京市POI_2025/` (~7 GB 解压) | 2025 北京 POI | 功能混合度（控制变量）、活力验证 |

### 4.2 需增补的公开数据

| 用途 | 来源 |
|------|------|
| 极端天气事件（降水 P95+、高温） | ERA5 / [Open-Meteo Historical](https://open-meteo.com/) / 中国气象灾害公报 |
| 节假日 / 调休日历 | 国务院办公厅节假日安排（剔除混淆） |
| 经济活力验证 | VIIRS 夜间灯光 (NOAA)；POI 活跃度变化 |
| 灾时暴露强度（网格级降水） | ERA5 grid / GPM IMERG |

### 4.3 数据质量与处理要点

- `gaode_inflow_final.h5` 已标注为脏数据：**先用 `top10p` 与 `inflow` 做主分析**，`final` 仅用于扩大事件覆盖度的稳健性。
- 5 min 与 15 min 两套分辨率互为稳健性。
- 流量为高德活跃用户代理，存在**人群覆盖偏差**（见 §9 局限）。
- 时间戳与坐标系（GCJ-02）需统一；网格邻接基于 500 m 规则格网。

---

## 5. 方法 (Methodology)

### 5.1 总体流程

```
原始 H5 ──► 网格×时间面板 ──► 基线节律建模 ──► 冲击识别(双条件)
                                                  │
        事前冗余特征 ◄── 灾前窗口          灾后窗口 ──► 恢复曲线拟合 → τ_i
                │                                          │
                └──────► 预测模型 + 基线对照 + 空间CV ◄─────┘
                                  │
                    机制隔离 → 脆弱地图 → 经济验证
```

### 5.2 Step 1 — 基线节律建模

对每个网格 \(i\) 估计**期望流量** \(B_i(t)\)，捕捉 time-of-day × day-of-week 的常规模式。采用 STL 分解或周期中位数剖面：

\[
B_i(t) = \text{median}\big\{A_i(t') : t' \equiv t \ (\text{mod weekly cycle}),\ t' \in \text{pre-shock}\big\}
\]

### 5.3 Step 2 — 冲击识别（双条件，降低误标）

事件日须同时满足：

1. **外生气象条件**：网格/城市级降水或高温越过 P95（来自 ERA5/Open-Meteo）；
2. **内生流量响应**：全市级 inflow 相对 \(B(t)\) 骤降超过阈值 \(\delta\)（如 −20%）。

并**剔除法定节假日/调休**与已知大型活动，避免混淆。

### 5.4 Step 3 — 行为化恢复指标 \(\tau_i\)

定义灾时相对赤字 \(D_i(t) = \dfrac{B_i(t) - A_i(t)}{B_i(t)}\)。三个互补韧性量：

- **稳健性损失（深度）**：\(\text{Drop}_i = \max_t D_i(t)\)
- **恢复速度**：对谷后赤字拟合指数衰减 \(D_i(t) = D_0 \exp\!\big(-(t - t_{\text{trough}})/\tau_i\big)\)，\(\tau_i\) 即恢复时间常数（半衰期 \(= \tau_i \ln 2\)）
- **累计损失（韧性三角面积）**：\(\mathrm{AUC}_i = \int_{\text{event}} D_i(t)\, dt\)

主因变量取 \(\tau_i\)；\(\mathrm{AUC}_i\) 与 \(\text{Drop}_i\) 作为多结果稳健性。对基线过低、拟合不稳的网格设置可识别性筛选。

### 5.5 Step 4 — 灾前"日常功能冗余"特征（仅用 pre-shock）

| 维度 | 特征 | 机制假设 |
|------|------|----------|
| 时间冗余 | 日内流量分布熵、峰谷比、峰数（多峰性） | 多峰/高熵 → 不依赖单一时段 → τ↓ |
| 日型弹性 | 周内 vs 周末模式差异、工作日间变异 | 模式可切换 → τ↓ |
| 可预测性 | 自相关、可压缩性 / 近似熵 | 过度规律=单一功能 → τ↑ |
| 空间冗余 | 与邻接网格 inflow 的相关/可替代性、空间溢出强度 | 邻里可分担 → τ↓ |
| 功能混合（控制） | POI/EULUC 香农混合度 | 控制土地利用，隔离纯节律效应 |

### 5.6 Step 5 — 预测建模与基线对照

- **模型**：梯度提升 (LightGBM/XGBoost) 为主，Temporal Fusion Transformer 作非线性/时序对照。
- **必须战胜的基线**：
  - (i) **基础设施 + 社会经济**：路网/地铁可达、土地利用、（房价/区位）；
  - (ii) **静态拓扑**：流量/路网网络的介数中心性；
  - (iii) **朴素**：仅用 \(\text{Drop}_i\) 或全局均值。
- **评估**：**空间分块交叉验证 (spatial block CV)** 防止空间泄漏；**时间外推**（早期冲击训练 → 留出后期冲击预测）；报告 \(R^2\)、MAE、**校准曲线**、残差 **Moran's I**。

### 5.7 Step 6 — 机制隔离（检验 H2）

在控制暴露 \(E_i\)（灾时网格降水）与基础设施 \(X_i\) 后，检验冗余 \(R_i\) 对 \(\tau_i\) 的偏效应：
- 线性/分层模型的偏回归系数；
- causal forest / 偏依赖图给出异质效应；
- 关键防混淆：**暴露异质性**（有的网格淹得更重）必须用网格级气象控制，否则 \(\tau\) 差异会被暴露污染。

### 5.8 Step 7 — 脆弱地图与经济验证（检验 H4）

- 用模型对**全部活跃网格**输出预测 \(\hat\tau_i\)，生成事前 fragility atlas；
- 标出"低暴露预期、却高 \(\hat\tau\)"的**隐性脆弱**地块；
- 用 VIIRS 夜间灯光 / POI 活跃度 / 充电流量在历史事件中的下降，验证高 \(\tau\) 地块确有更深更久的经济恢复滞后。

---

## 6. 新意：与既有工作的明确区分 (Novelty)

| 既有工作 | 本研究 |
|----------|--------|
| 灾后恢复曲线（事后描述） | **事前预测** τ，灾难前即可排序 |
| 静态路网拓扑韧性 | **行为动态**冗余，刻画"人如何用城市" |
| 县/区级社会经济韧性指数 | **500 m 粒度**、可城内精细靶向 |
| 异常检测 / 灾损制图 | **恢复速度的因果可解释预测** |
| "韧性=多建基础设施" | **"韧性=日常功能更多样"**的新规划杠杆 |

**一句话**：这是把城市韧性当成一次"风险评分"，但评分对象是 500 m 活动的**恢复力**，且**在灾难发生之前**就能算出来——类比医学上"用平时体征预测病后康复速度"。

---

## 7. 预期贡献 (Expected Contributions)

1. **概念**：提出"日常功能冗余 → 灾后恢复力"的可证伪机制，重构韧性测量范式。
2. **方法**：行为化 \(\tau\) 定义 + 仅用灾前特征的预测框架 + 严格空间/时间验证与机制隔离。
3. **实证**：在北京 500 m × 高频数据上量化日常节律对恢复力的预测增益。
4. **应用**：可迁移、低成本（用城市已有数据）的**事前脆弱地图**，服务气候适应规划优先级。

---

## 8. 验证与稳健性 (Validation & Robustness)

- 不同冲击阈值 \(\delta\)、不同极端天气定义（降水/高温/复合）；
- 5 min vs 15 min 分辨率；`top10p` vs `inflow` vs 清洗后 `final`；
- 节假日剔除前后；
- 空间块 CV + 留一事件 CV；
- 安慰剂检验：在"伪冲击日"（随机非事件日）上模型不应给出系统性 τ 结构；
- 经济结果交叉验证（NTL / POI / 充电）。

---

## 9. 局限与缓解 (Limitations & Mitigations)

| 局限 | 缓解 |
|------|------|
| 单城（北京），外部效度有限 | 框架可迁移；讨论中以深圳/11 城通勤数据论证可推广性 |
| 高德活跃用户**覆盖偏差**（老人/低收入欠采样） | 用相对变化（赤字比例）而非绝对量；讨论偏差方向 |
| 冲击标注主观 | 双条件 + 公开气象 + 安慰剂检验 |
| 低基线网格 τ 不可识别 | 设可识别性门槛，分层报告 |
| 冗余与密度/功能混合**相关** | 显式控制 POI/EULUC 混合度与密度，做机制隔离 |
| 暴露异质性混淆 | 网格级气象暴露作控制变量 |

---

## 10. 目标刊物 (Target Venues)

- **首选**：*Nature Cities* / *Nature Communications*（灾害 + 城市 + 方法新意）
- **方法侧重**：*KDD*（spatio-temporal early-warning track）、*Transactions on Spatial Algorithms and Systems*
- **领域刊**：*Computers, Environment and Urban Systems (CEUS)*、*IJGIS*

---

## 11. 时间线 (Timeline, ~9–12 个月)

| 阶段 | 月份 | 产出 |
|------|------|------|
| S1 数据清洗 + 网格面板 + 基线节律 | M1–M2 | 干净面板、`B_i(t)` |
| S2 冲击识别 + 气象对齐 | M2–M3 | 事件目录、暴露字段 |
| S3 τ 估计 + 多结果指标 | M3–M4 | 网格级 τ / AUC / Drop |
| S4 灾前冗余特征工程 | M4–M5 | 特征库 |
| S5 预测建模 + 基线对照 + 空间CV | M5–M7 | 主结果、可预测性证据 |
| S6 机制隔离 + 经济验证 | M7–M9 | H2/H4 证据 |
| S7 脆弱地图 + 制图 + 写作 | M9–M12 | 图件、初稿、投稿 |

---

## 12. 预处理代码框架 (Code Skeleton)

```python
# -*- coding: utf-8 -*-
"""
事前韧性：从灾前节律预测灾后恢复 τ —— Step 1~3 框架
所有注释为中文，代码为英文。
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/Users/yinganmin/Downloads/Data/北京市500m网格流入量及OD汇总数据")
H5_MAIN = ROOT / "500grid" / "gaode_inflow_top10p.h5"
COORD = ROOT / "beijing_grid500_coordinate.txt"


def load_inflow(h5_path: Path) -> pd.DataFrame:
    """加载 inflow 时序：行=时间步，列=网格 geoid，值=流入量。"""
    # H5 由 pandas to_hdf 写出，键通常为 'df' / 't'；用 pandas 直接读取
    df = pd.read_hdf(h5_path)
    df.index = pd.to_datetime(df.index)  # 若索引非时间需另行映射
    return df


def baseline_profile(series: pd.Series, freq_min: int = 15) -> pd.Series:
    """构造期望流量 B_i(t)：按 (星期几, 一天内时段) 取灾前中位数剖面。"""
    idx = series.index
    key = list(zip(idx.dayofweek, idx.hour * 60 // freq_min))
    prof = series.groupby(key).median()  # 周内×日内剖面
    return pd.Series([prof[k] for k in key], index=idx)


def detect_shocks(city_inflow: pd.Series, weather: pd.DataFrame,
                  drop_thr: float = -0.20, precip_pct: float = 0.95) -> pd.DatetimeIndex:
    """双条件冲击识别：极端气象 ∧ 全市流量骤降，并剔除节假日。"""
    base = baseline_profile(city_inflow)
    deficit = (city_inflow - base) / base
    extreme_days = weather.index[weather["precip"] >= weather["precip"].quantile(precip_pct)]
    flow_days = deficit.index[deficit <= drop_thr]
    shock = pd.DatetimeIndex(sorted(set(extreme_days.date) & set(flow_days.date)))
    # TODO: 剔除法定节假日/调休与大型活动
    return shock


def recovery_tau(grid_series: pd.Series, base: pd.Series,
                 t0, window) -> dict:
    """对单网格单次冲击拟合恢复曲线，返回 τ、最大赤字、累计损失 AUC。"""
    seg = grid_series.loc[t0:t0 + window]
    b = base.loc[t0:t0 + window]
    deficit = ((b - seg) / b).clip(lower=0)        # 相对赤字
    drop = float(deficit.max())
    auc = float(np.trapz(deficit.values))           # 韧性三角面积
    # 谷后指数衰减拟合 D(t)=D0*exp(-(t-t_trough)/tau)
    trough = deficit.idxmax()
    post = deficit.loc[trough:]
    y = post.values + 1e-6
    x = (post.index - trough).total_seconds().values / 3600.0  # 小时
    # 对 log(y) 线性回归求 tau（稳健起见可加权/截断）
    if len(x) >= 5 and y[0] > 0:
        slope = np.polyfit(x, np.log(y), 1)[0]
        tau = float(-1.0 / slope) if slope < 0 else np.nan
    else:
        tau = np.nan
    return {"tau_h": tau, "drop": drop, "auc": auc}


def everyday_redundancy_features(grid_series: pd.Series) -> dict:
    """灾前日常功能冗余特征（时间冗余 + 可预测性）。"""
    daily = grid_series.groupby(grid_series.index.floor("D")).apply(list)
    # 日内分布熵（多峰/均衡 → 高熵 → 冗余高）
    def shannon(v):
        v = np.asarray(v, float); v = v[v > 0]
        p = v / v.sum() if v.sum() > 0 else v
        return float(-(p * np.log(p + 1e-12)).sum())
    ent = np.nanmean([shannon(v) for v in daily])
    arr = grid_series.values.astype(float)
    peak_to_mean = float(np.nanmax(arr) / (np.nanmean(arr) + 1e-9))
    autocorr = float(pd.Series(arr).autocorr(lag=int(24*60/15)))  # 日滞后自相关
    return {"intraday_entropy": ent, "peak_to_mean": peak_to_mean, "daily_autocorr": autocorr}
    # 注：空间冗余特征（邻格相关/可替代性）在网格邻接构建后追加
```

---

## 13. 关键参考文献 (Indicative References, ~10)

> 以下为与核心论点最相关的代表性方向，正式投稿时需逐条核对版本与页码。

1. Holling, C. S. (1973). *Resilience and stability of ecological systems.* Annual Review of Ecology and Systematics. — 韧性概念源头。
2. Bruneau, M. et al. (2003). *A framework to quantitatively assess and enhance seismic resilience.* Earthquake Spectra. — "韧性三角"。
3. Folke, C. (2006). *Resilience: the emergence of a perspective for social–ecological systems.* Global Environmental Change.
4. Cutter, S. L. et al. (2010). *Disaster resilience indicators (BRIC).* — 指数式社区韧性的代表与盲点。
5. Hosseini, S., Barker, K., Ramirez-Marquez, J. (2016). *A review on quantitative resilience metrics.* Reliability Engineering & System Safety.
6. González, M. C., Hidalgo, C. A., Barabási, A.-L. (2008). *Understanding individual human mobility patterns.* Nature. — 移动性规律基础。
7. Wang, Q., Taylor, J. E. (2016). *Patterns and limitations of urban human mobility resilience under extreme events.* PLoS ONE / 相关系列。
8. Yabe, T., Ukkusuri, S. V. et al. (2020–2022). *Mobility-based recovery and resilience after disasters.* — 事后恢复曲线代表工作（本研究的"事前"对照）。
9. Schläpfer, M. et al. (2021). *The universal visitation law of human mobility.* Nature. — 访问/流量结构规律。
10. Batty, M. (2013). *The New Science of Cities.* MIT Press. — 城市作为流的系统。

---

*文档版本：v1.0 ｜ 路径：`Ideas/04_anticipatory_resilience_proposal.md` ｜ 状态：待用户确认后进入 Step 1 脚本实现。*
