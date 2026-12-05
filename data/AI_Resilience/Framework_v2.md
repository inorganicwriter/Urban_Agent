# MobilityVitals：完整研究方案 v3.0
## 从灾前移动节律预测城市商业经济韧性的智能体推理框架

---

> **v3.0 相较 v2.0 的更新说明**
> 1. **引子/切入点**：整合三条韧性预测传统（社会经济结构变量、基础设施拓扑、行为依赖网络），明确本研究的范式位置
> 2. **论文叙事§2**：相关工作中增加基础设施拓扑传统的梳理
> 3. **基线模型**：新增 B6（基础设施拓扑基线）和 B7（Yabe行为依赖网络基线）
> 4. **参考文献**：新增 Yabe et al.（2024）及基础设施韧性相关文献

---

## Part 0：工具体系（与v2.0相同，不变）

```python
# ═══════════════════════════════════════════════════════════
# Tool 1: 活动冗余度
# 维度：空间替代能力（Spatial Substitutability）
# 韧性机制：多个已知替代POI → 切换成本低 → 访问量快速恢复
# ═══════════════════════════════════════════════════════════
def get_activity_redundancy(cbg_id: str, time_window: str) -> dict:
    """
    对CBG内居民访问的各POI大类，统计可选替代POI数量与分布。

    输入：
        cbg_id      : 目标CBG的GEOID
        time_window : 时间窗口，格式 "YYYY-MM_YYYY-MM"

    返回：
        {
          "essential_redundancy"    : float,  # 必要类POI(食品/药店/医疗)
                                              # 的平均可选POI数量
          "discretionary_redundancy": float,  # 可选类POI的平均可选POI数量
          "top_categories": [
              {"category": str, "alt_poi_count": int}, ...
          ],
          "redundancy_score"        : float   # 综合冗余得分 [0,1]
        }

    数据来源：Veraset访问记录 + SafeGraph POI类别
    不包含：活动频率分布、时间分布、访客来源
    """

# ═══════════════════════════════════════════════════════════
# Tool 2: 时间节律弹性
# 维度：时间调度弹性（Temporal Scheduling Flexibility）
# 韧性机制：出行时间分散 → 活动可推迟而非取消 → 冲击期末访问量反弹
# ═══════════════════════════════════════════════════════════
def get_temporal_rhythm_elasticity(cbg_id: str, time_window: str) -> dict:
    """
    分析CBG内活动发生时间的分散程度与规律性。

    输入：
        cbg_id      : 目标CBG的GEOID
        time_window : 时间窗口

    返回：
        {
          "hourly_entropy"          : float,  # 小时级访问分布Shannon熵
          "dow_entropy"             : float,  # 星期级访问分布Shannon熵
          "peak_hour_concentration" : float,  # 最高峰小时/全天均值
          "offpeak_activity_ratio"  : float,  # 非高峰时段访问占比
          "elasticity_score"        : float   # 综合弹性得分 [0,1]
        }

    数据来源：Veraset小时级访问时间戳
    不包含：活动类别、访客来源、POI数量
    """

# ═══════════════════════════════════════════════════════════
# Tool 3: 访客来源冗余度
# 维度：来访来源冗余（Visitor Source Redundancy）
# 韧性机制：来源多元 → 单一来源受冲击不影响整体
# ═══════════════════════════════════════════════════════════
def get_visitor_source_redundancy(cbg_id: str, time_window: str) -> dict:
    """
    分析流入目标CBG的访客来源地多元化程度。

    输入：
        cbg_id      : 目标CBG的GEOID（作为被访问地）
        time_window : 时间窗口

    返回：
        {
          "source_shannon_entropy"  : float,  # 来源CBG的Shannon熵
          "source_hhi"              : float,  # 来源集中度HHI
          "top3_source_share"       : float,  # 前3大来源CBG占比
          "local_visitor_ratio"     : float,  # 本CBG居民自访比例
          "source_income_mean"      : float,  # 来源CBG ACS收入均值
          "redundancy_score"        : float   # 综合来源冗余得分 [0,1]
        }

    数据来源：Veraset居住地坐标 + ACS收入
    不包含：目标CBG居民外出行为、活动类别、时间分布
    """

# ═══════════════════════════════════════════════════════════
# Tool 4: 必要-可选活动结构
# 维度：活动类型结构（Essential-Discretionary Structure）
# 韧性机制：适中必要活动比 → 稳定基础+弹性上限（倒U型）
# ═══════════════════════════════════════════════════════════
def get_essential_discretionary_balance(cbg_id: str,
                                        time_window: str) -> dict:
    """
    必要活动：食品杂货/药店/医疗/银行/加油站
    可选活动：餐饮/零售/娱乐/健身/艺术文化

    输入：
        cbg_id      : 目标CBG的GEOID
        time_window : 时间窗口

    返回：
        {
          "essential_share"              : float,
          "discretionary_share"          : float,
          "essential_visit_stability"    : float,  # 必要活动周内变异系数
          "discretionary_visit_volatility": float,
          "balance_score"                : float   # essential≈0.4时最高
        }

    数据来源：Veraset访问记录 + SafeGraph POI NAICS类别
    不包含：POI数量（Tool1）、时间分布（Tool2）、访客来源（Tool3）
    """

# ═══════════════════════════════════════════════════════════
# Tool 5: 移动网络连通性
# 维度：移动网络位置（Mobility Network Position）
# 韧性机制：网络中心节点更快获取替代资源；强邻里传导正向溢出
# ═══════════════════════════════════════════════════════════
def get_network_connectivity(cbg_id: str, time_window: str) -> dict:
    """
    输入：
        cbg_id      : 目标CBG的GEOID
        time_window : 时间窗口

    返回：
        {
          "weighted_degree_centrality"  : float,
          "closeness_centrality"        : float,
          "is_mobility_hub"             : bool,   # 度中心性>城市90分位
          "top5_neighbors_avg_income"   : float,
          "top5_neighbors_avg_rar"      : float   # 邻里韧性均值（迭代用）
        }

    数据来源：全CBG移动图（Veraset）+ ACS收入 + NetworkX
    不包含：访客来源分布（Tool3）、活动类型（Tool1/4）
    """

# ═══════════════════════════════════════════════════════════
# Tool 6: 历史微扰动响应
# 维度：历史韧性表现（Historical Perturbation Response）
# 韧性机制：历史小波动的快速恢复是大冲击韧性的最直接先行证据
# ═══════════════════════════════════════════════════════════
def get_historical_perturbation_response(cbg_id: str,
                                          baseline_window: str) -> dict:
    """
    微扰动定义：某日访问量 < 过去14日均值的70%，且持续≤3天

    输入：
        cbg_id         : 目标CBG的GEOID
        baseline_window: 基线期 "YYYY-MM-DD_YYYY-MM-DD"

    返回：
        {
          "perturbation_count"   : int,
          "avg_drop_depth"       : float,
          "avg_recovery_days"    : float,
          "recovery_rate"        : float,
          "historical_rar"       : float   # 与主韧性标签定义一致
        }

    数据来源：Veraset日度CBG访问量时序
    严格使用灾前基线窗口，不使用冲击期或恢复期数据
    """
```

---

## Part 1：研究概述

### 1.1 核心命题（更新）

> 城市商业经济韧性不是只能在灾后测量的结果，也不仅由静态的社会经济结构或基础设施拓扑所决定，而是潜藏在日常移动网络**时序动态**中、可在灾前预测的内在属性。本研究提出"城市移动性储备"（Urban Mobility Reserve, UMR）概念，通过Agentic LLM对灾前移动节律的主动推理，预测城市CBG在冲击后的**访问量恢复**（流量韧性）与**消费支出恢复**（经济韧性），类比医学"用平时体征预测病后康复速度"的范式。

### 1.2 引子：三条传统的会合点（更新）

城市经济韧性的预测研究形成了三条相对独立的传统，各有其洞察，也各有其局限：

**传统一：社会经济结构变量**（Martin & Sunley 2015; Cutter et al. 2014）

收入水平、产业多样性、人力资本构成——这是最经典的韧性预测框架。芝加哥的研究显示，受过大学教育的劳动力比例每提升10%，区域经济从衰退中恢复的速度可加快约18%。但这一传统的根本局限在于：**所有预测变量都是人口普查数据，更新频率年级，且只反映结构状态，无法捕捉行为动态**。

**传统二：基础设施容量与拓扑结构**（Ouyang & Duenas-Osorio 2012; Colon et al. 2021; Reggiani et al. 2002）

道路网络密度、公共交通可达性、基础设施冗余度——这一传统从工程系统的视角定义韧性。拥有高接近中心性道路连接的区域，在灾后人员和物资的重新调配上具有结构优势；公交线路密集的CBG，其居民在私家车出行受限时有更多替代选项。但这一框架遗漏了决定性的一环：**物理基础设施的存在并不等于人们会使用它，而韧性的实现必须通过人的实际行为**。

**传统三：行为依赖网络**（Yabe et al. 2024, Nature Human Behaviour）

Yabe等人的突破性发现打通了上述两个传统之间的黑箱：通过同日共访（same-day co-visit）模式，量化了POI之间的行为依赖关系，并证明这一依赖网络比物理距离模型将韧性可预测性提升了**40%**。大型购物中心、大学校园、机场等高中心性POI是经济冲击级联传导的关键节点——而这种关系完全无法从物理距离或土地利用类型中读出，只能从人的移动行为中提取。

**三条传统的共同盲点**：它们都在描述一个**静态快照**——某时刻的结构、容量或依赖关系。而真正决定韧性的，是这些结构在时间上的**动态储备**：当冲击来临前的12-24小时，居民有没有在不同时段灵活安排活动？是否习惯于在同一类别中访问多个不同的POI？访客来源是否足够多元，不至于因某一群体缺席而崩溃？

这些问题的答案，藏在每一天每一小时的移动轨迹序列里——就像心率变异性藏在每一次心跳之中，平日无声，危机时刻决定生死。

### 1.3 研究问题

- **Q1**：灾前8周CBG移动节律，能否预测该区域冲击后的访问量恢复（RAR_v）与消费支出恢复（RAR_s）？
- **Q2**：RAR_v与RAR_s的空间分离揭示了什么经济机制？
- **Q3**：Agentic LLM主动移动推理是否优于：(a)社会经济结构静态特征；(b)基础设施拓扑特征；(c)Yabe式行为依赖网络；(d)Guo式被动移动融合？
- **Q4**：自然冲击（空气质量危机）上训练的模型能否泛化到政策冲击（NYC拥堵收费）？

### 1.4 科学创新点（更新）

| 创新维度 | 具体内容 | 对比传统 |
|---|---|---|
| **概念创新** | 提出"城市移动性储备（UMR）" | 补充三条传统，引入时序动态维度 |
| **双因变量** | 同时预测RAR_v和RAR_s，揭示流量/经济分离 | 首次联合分析两类恢复指标 |
| **方法创新** | Agentic LLM主动推理时序移动图 | 超越Guo被动融合；超越Yabe线性回归 |
| **跨冲击泛化** | 自然灾害→政策冲击零样本迁移 | 首次验证UMR的跨冲击普适性 |

---

## Part 2：数据规格（与v2.0相同）

```
数据源 1：Veraset 移动数据（主数据源）
  ├── 路径：/US_veraset/ 或 /veraset_data/
  ├── 时间覆盖：
  │     主分析 → 2023年全年
  │     泛化验证 → 2025年1-4月
  ├── 核心字段：device_id, timestamp, latitude, longitude,
  │             home_cbg, work_cbg
  └── 用途：RAR_v标签构建 + TME输入 + 6个Tool特征计算

数据源 2：SafeGraph Spending（消费支出，优先使用）
  ├── 核心字段：placekey, spend_date_range_start,
  │             raw_total_spend, raw_num_transactions
  └── 用途：RAR_s标签（月度消费金额恢复率）

  【备选：Veraset dwell_time代理】
  加权访问量（Σ visits × mean_dwell_time）作为消费强度代理

数据源 3：SafeGraph Global Places
  ├── 路径：/Global_places_SafeGraph/
  ├── 核心字段：placekey, lat/lon, top_category,
  │             sub_category, naics_code, cbg_geoid
  └── 用途：POI类别分类 + CBG-POI图节点特征

数据源 4：NYC Congestion Pricing
  ├── 路径：/nyc_congestion_pricing/ 或 /NY_congestion/
  └── 用途：泛化验证冲击（2025-01-05）

数据源 5：US Census TIGER Shapefiles（公开）
  └── 用途：CBG地理边界，坐标→CBG空间关联

数据源 6：ACS 5-year Estimates 2023（公开）
  ├── 字段：median_household_income, total_population,
  │         poverty_rate（CBG级别）
  └── 用途：基线变量 + Tool 3/5邻里收入属性

数据源 7：EPA Smart Location Database【新增，用于B6基线】
  ├── 下载：https://www.epa.gov/smartgrowth/smart-location-mapping
  ├── 空间精度：Census Block Group级别，覆盖全美
  ├── 核心字段（与基础设施拓扑相关）：
  │     D3a  : 道路网络密度（lane miles per square mile）
  │     D3b  : 交叉口密度（intersections per square mile）
  │     D4a  : 距最近公交站距离（feet）
  │     D4c  : 公交服务频率（transit routes within 0.25 mile）
  │     D4d  : 公交路线多样性（distinct transit routes）
  │     NatWalkInd: 国家步行性指数
  │     AutoOrientedRoads: 以车为导向的道路比例
  └── 用途：B6基础设施拓扑基线的全部特征

数据源 8：OpenStreetMap（公开，用于B6高级扩展）
  ├── 下载：https://download.geofabrik.de/
  └── 用途：计算道路网络图拓扑指标（betweenness等）

数据源 9：EPA AirNow API（公开，用于冲击识别）
  ├── endpoint：https://www.airnowapi.org/aq/observation/
  └── 用途：确认2023年6月空气质量冲击时间边界
```

### 冲击事件定义（与v2.0相同）

```
主冲击：2023年美国东北部空气质量危机
  冲击期     ：2023-06-06 至 2023-06-12
  受影响城市  ：NYC, Philadelphia, Boston, Chicago
  时间窗口：
    灾前特征期 → 2023-04-01 至 2023-06-05（66天）
    冲击期     → 2023-06-06 至 2023-06-12（7天）
    恢复观测期 → 2023-06-13 至 2023-07-31（49天）

验证冲击：NYC拥堵收费政策
  冲击日期：2025-01-05
  受影响范围：曼哈顿60街以南
  时间窗口：
    灾前特征期 → 2024-11-01 至 2025-01-04
    恢复观测期 → 2025-01-05 至 2025-04-30
```

---

## Part 3：双因变量定义与构建（与v2.0相同）

```python
def compute_RAR_visits(cbg_id, daily_visits,
                       baseline_start="2023-04-01",
                       baseline_end="2023-06-05",
                       recovery_start="2023-06-13",
                       recovery_end="2023-07-31") -> dict:
    """
    访问量恢复面积比（RAR_v）
    V_pre = mean(daily_visits[baseline])
    RAR_v = 1 - Σmax(V_pre-V_t, 0) / (V_pre × len(recovery))

    过滤：baseline均值<10次/天 或 冲击深度<10% → 排除
    返回：{rar_v, drop_depth_v, recovery_halflife_v}
    """

def compute_RAR_spend(cbg_id, monthly_spend,
                      baseline_months=["2023-04","2023-05"],
                      shock_month="2023-06",
                      recovery_months=["2023-07"]) -> dict:
    """
    消费支出恢复率（RAR_s）
    【优先】SafeGraph Spending: RAR_s = S_recovery / S_pre
    【备选】Veraset加权访问量代理
    返回：{rar_s, drop_depth_s, data_source}
    """
```

**双指标分析框架（四象限）**：

```
                RAR_s高（消费恢复快）  │  RAR_s低（消费恢复慢）
                ──────────────────────────────────────────────
RAR_v高（访问  │  完全恢复型           │  空心复苏型
量恢复快）     │  最理想状态           │  人来了但消费未恢复
               │                      │  (消费习惯改变？)
──────────────────────────────────────────────────────────────
RAR_v低（访问  │  高效访客型           │  完全脆弱型
量恢复慢）     │  人少但剩余者消费多   │  最脆弱，政策优先干预
               │  (高端化/筛选效应)    │
```

**预期样本量**：~12,600 CBGs（Chicago+Philadelphia+Boston+NYC）

---

## Part 4：特征工程（与v2.0相同）

```python
class TemporalMobilityGraphBuilder:
    """
    时序CBG-POI二分图序列
    分辨率：周，序列长度：8帧
    CBG节点特征：(人口密度, 中位收入, CBG面积) shape=(N_cbg, 3)
    POI节点特征：(NAICS大类One-hot 17维 + 必要类标识 1维 +
                  坐标归一化 2维) shape=(N_poi, 20)
    边：visit(CBG→POI, 权重=log(1+count)) +
        belong(POI→CBG, 权重=1.0)
    输出：List[HeteroData]，长度=8
    """

def compute_UMR_feature_vector(cbg_id, veraset_df,
                                safegraph_df, acs_df,
                                baseline_window) -> np.ndarray:
    """
    调用6个工具，输出36维UMR特征向量
    （按城市Z-score标准化）
    """
```

---

## Part 5：模型架构（与v2.0相同）

### 5.1 时序移动图编码器（TME）

```python
class TemporalMobilityEncoder(nn.Module):
    """
    架构：
        帧内：R-GCN (2层, d=128)
        跨帧：Temporal Transformer (4头, 2层)
              位置编码：距冲击距离（非绝对位置）
    预训练：时序边掩码对比学习 (InfoNCE, 300 epochs)
    超参：d=128, n_heads=4, dropout=0.1, seq_len=8
    输出：cbg_embeddings ∈ R^(N_cbg × 128)
    """
```

### 5.2 移动推理智能体（MobAgent）

```python
class MobilityReasoningAgent:
    """
    基础模型：GPT-4.1 / Gemini-2.5-Flash
    框架：ReAct（最大6轮）
    工具：6个（见Part 0）
    
    System Prompt核心内容：
        韧性机制（冗余/弹性/来源多元/结构平衡/网络位置/历史表现）
        对RAR_v和RAR_s分别给出预测值及差异分析
    
    输出格式：
        {rar_v_pred, rar_s_pred, rar_divergence_reason,
         key_drivers, reasoning_chain, tools_called}
    """
```

### 5.3 双目标预测头

```python
class DualResiliencePredictionHead(nn.Module):
    """
    输入：z_tme(128) + z_agent(36) → Concat → LayerNorm → 164维
    共享层：MLP 164→128→64
    双头：MLP_v: 64→32→1 (RAR_v)
          MLP_s: 64→32→1 (RAR_s)
    
    损失：L = λ₁·MSE_v + λ₂·MSE_s
             + λ₃·Rank_v + λ₄·Rank_s
             + λ₅·MSE(pred_v-pred_s, rar_v-rar_s)
    
    训练：AdamW lr=2e-4, CosineAnnealingLR, batch=256, epochs=100
    分割：训练=Chicago+Philadelphia, 验证=Boston, 测试=NYC
    """
```

---

## Part 6：实验设计（**重点更新**）

### 6.1 基线模型（v3.0新增B6、B7）

```
B1: 社会经济结构变量 + 线性回归【传统一】
    ─────────────────────────────────────────
    特征：ACS中位收入 + 产业多样性HHI + 人口密度 + 贫困率
    目标：RAR_v 和 RAR_s 分别回归
    代表：Martin & Sunley (2015); Cutter et al. (2014)
    意义：最经典的城市韧性预测基准

B2: 静态移动统计 + Ridge
    ─────────────────────────────────────────
    特征：基线期平均日访问量、POI类别数、
          访客量标准差、访问峰值比
    目标：RAR_v 和 RAR_s 分别回归
    意义：简单移动性统计基线

B3: MobFusion-G 复现【Guo et al. 2026直接基线】
    ─────────────────────────────────────────
    方法：单帧R-GCN（静态，灾前1周快照）→ 预测RAR_v/RAR_s
    注：Guo原框架为静态截面预测，此处改造为韧性预测任务
    意义：本研究须明确超越的AI基线

B4: TME-Only（消融：无Agent推理）
    ─────────────────────────────────────────
    方法：时序TME → 双头直接预测（无工具调用）
    意义：验证Agent推理对TME的边际贡献

B5: UMR-Features-Only（消融：无端到端TME）
    ─────────────────────────────────────────
    方法：手工36维UMR特征 → XGBoost → 分别预测RAR_v/RAR_s
    意义：验证端到端表征学习 vs. 手工特征的贡献

【新增】B6: 基础设施拓扑特征 + Ridge/XGBoost【传统二】
    ─────────────────────────────────────────
    特征来源：EPA Smart Location Database（CBG级，免下载处理）
    核心特征（共12维）：
        道路结构:
          D3a  道路网络密度（lane miles/sq.mile）
          D3b  交叉口密度（intersections/sq.mile）
          AutoOrientedRoads  以车为导向道路比例
        公共交通:
          D4a  距最近公交站距离（feet，取倒数）
          D4c  0.25英里内公交路线数
          D4d  不同公交路线数（多样性）
        可达性综合:
          NatWalkInd  国家步行性指数
          D5ar  到工作岗位的汽车可达性
          D5br  到工作岗位的公交可达性
        网络拓扑（OSM补充，可选）:
          road_betweenness_mean  CBG内道路节点平均介数中心性
          road_closeness_mean    CBG内道路节点平均接近中心性
          road_avg_degree        CBG内道路网络平均度数
    
    目标：RAR_v 和 RAR_s 分别回归
    代表：Ouyang & Duenas-Osorio (2012); Colon et al. (2021)
    意义：
        ① 代表基础设施传统的预测上限
        ② 验证"物理可达性"对韧性的贡献是否已被行为移动性所涵盖
        ③ 若B6 < MobilityVitals，说明行为信号包含了设施信号之外的额外信息

【新增】B7: Yabe式行为依赖网络 + Leontief【传统三，直接基线】
    ─────────────────────────────────────────
    方法：
        Step 1: 用Veraset 2023年灾前数据（4-5月）构建POI-POI
                行为依赖网络（同日共访，Tc=6h, Nc=1）
                w_ij = n_ij / n_i（同Yabe 2024定义）
        Step 2: 将POI级依赖权重聚合到CBG级别
                CBG_i的依赖脆弱性 = Σ_j w_ij（外依赖总量）
                CBG_i的依赖中心性 = Σ_j w_ji（被依赖总量）
                CBG_i的依赖多样性 = Σ_j类别(w_ij)的熵
        Step 3: 用CBG级依赖特征（6维）回归预测RAR_v/RAR_s
    目标：RAR_v 和 RAR_s
    代表：Yabe et al. (2024, Nature Human Behaviour)
    意义：
        ① 验证Yabe框架在韧性预测任务上的直接有效性
        ② 本研究是否在Yabe基础上有增量贡献（时序 + LLM推理）
        ③ 若B7显著优于B1-B2但低于MobilityVitals，说明行为时序
           动态包含了静态依赖网络之外的关键信息

【对比矩阵总结】
        │ 时序  │ 行为  │ 基础  │ 社经  │ AI推理
        │ 动态  │ 依赖  │ 设施  │ 结构  │ 主动
B1      │  ✗   │  ✗   │  ✗   │  ✓   │  ✗
B2      │  ✗   │  ✗   │  ✗   │  ✗   │  ✗    （静态移动统计）
B3(Guo) │  ✗   │  △   │  ✗   │  ✗   │  ✗    （单帧被动）
B4(TME) │  ✓   │  ✗   │  ✗   │  ✗   │  ✗    （时序无推理）
B5(UMR) │  ✗   │  ✓   │  ✗   │  ✗   │  ✗    （手工特征）
B6【新】│  ✗   │  ✗   │  ✓   │  ✗   │  ✗
B7【新】│  ✗   │  ✓   │  ✗   │  ✗   │  ✗    （Yabe静态）
Ours    │  ✓   │  ✓   │  ✗   │  ✗   │  ✓    （完整方案）
```

### 6.2 消融实验矩阵（与v2.0相同）

```
A1: 时序深度消融
    T=1/2/4/8帧 → 需要多长历史窗口？

A2: 工具逐一消除
    完整6工具 → 依次移除Tool 1-6
    → 哪个"生命体征"最关键？

A3: Agent推理深度
    无工具/1轮/2轮/4轮/6轮推理
    → 工具调用的必要性 + 边际收益轮次

A4: 双目标联合训练 vs. 单独训练
    → 任务间互增益验证

A5: Leave-one-city-out
    → 城市间泛化偏差
```

### 6.3 跨冲击泛化实验（与v2.0相同）

```
训练：2023年空气质量冲击（Chicago + Philadelphia）
验证：Boston
泛化测试：NYC拥堵收费（2025-01-05，零样本迁移）

补充RDD：曼哈顿60街为地理断点，
检验预测误差是否在断点处显著跳跃

预期意义：
    r²(跨冲击) > 0.30 → UMR捕捉的是内在结构韧性
    （非冲击类型特异性信号）→ Nature Cities/PNAS级别结论
```

### 6.4 机制验证与分析实验

```
E1: 三条传统的互补性分析【新增】
    将B1（社经）、B6（基础设施）、B7（Yabe依赖网络）
    预测残差与MobilityVitals的预测结果做相关分析
    → 本框架捕捉的额外信息来自何处？
    → 移动时序动态 vs. 各传统的独特贡献分解

E2: Agent-Yabe一致性验证【更新】
    统计Agent最常调用的工具，
    对比Yabe(2024)发现的高依赖中心性POI类别
    （购物中心、大学、医院）是否与高Tool5得分CBG相关

E3: 双指标分离的空间地图
    可视化RAR_v - RAR_s空间分布
    → "空心复苏区"格局 + Justice40弱势社区对比

E4: 预警时间窗口测试
    用冲击前1/2/4/8周特征预测韧性
    → 最少提前多久可给出有效预警？

E5: 基础设施vs.行为的韧性贡献解耦【新增】
    对同一组CBG，同时拟合：
    RAR_v ~ UMR_features + Infrastructure_features + City_FE
    → 控制基础设施后，UMR的β系数是否仍显著？
    → 这是方法论贡献的严格计量证明

E6: 误差案例分析
    预测误差最大的前100个CBG手工检查
    → 大型场馆/政府设施/季节性业务的特殊效应
```

---

## Part 7：评估指标（与v2.0相同）

```python
metrics = {
    "primary": {
        "Pearson_r2_v"  : "RAR_v预测精度（访问量韧性）",
        "Pearson_r2_s"  : "RAR_s预测精度（消费支出韧性）",
        "Spearman_rho_v": "RAR_v排名相关",
        "Spearman_rho_s": "RAR_s排名相关"
    },
    "secondary": {
        "MAE_v"          : "访问量韧性平均绝对误差",
        "MAE_s"          : "消费支出韧性平均绝对误差",
        "Top20_Precision": "预测最脆弱20% CBG的准确率",
        "Diverge_r2"     : "RAR_v - RAR_s差值预测精度",
        "CrossShock_r2"  : "跨冲击泛化Pearson r²"
    },
    "policy": {
        "Vulnerability_F1"   : "脆弱CBG识别F1（RAR<0.5为正例）",
        "City_Generalization": "Leave-one-city-out均值Spearman_rho"
    }
}
```

---

## Part 8：论文结构（更新）

```
Title:
  "MobilityVitals: Predicting Urban Economic Resilience from
   Pre-Disaster Mobility Rhythms via Agentic Foundation Model Reasoning"

§1 Introduction                                        (~1.5页)
   三条传统的局限（社经/基础设施拓扑/行为依赖网络）
   → 共同盲点：静态快照，无时序动态
   → 本文贡献（UMR + 双因变量 + Agentic方法 + 跨冲击泛化）

§2 Related Work                                        (~1.5页)
   2.1 城市经济韧性：三条预测传统
       - 社会经济结构（Martin & Sunley 2015; Cutter et al. 2014）
       - 基础设施容量/拓扑（Ouyang 2012; Colon et al. 2021）
       - 行为依赖网络（Yabe et al. 2024）
   2.2 移动性与城市经济（Wang et al. 2024; Moro et al. 2021）
   2.3 基础模型与城市智能
       （Guo et al. 2026; Liu et al. 2026; Manvi et al. 2024）
   2.4 Agentic AI推理（Yao et al. 2022 ReAct）

§3 Problem Formulation                                 (~0.5页)
   韧性标签定义（RAR_v, RAR_s）/ 预测任务形式化

§4 MobilityVitals Framework                            (~3页)
   4.1 城市移动性储备（UMR）概念
   4.2 TME时序移动图编码器
   4.3 MobAgent工具体系（6个工具 + ReAct）
   4.4 双目标预测头

§5 Experimental Setup                                  (~1页)
   5.1 数据与冲击事件
   5.2 七类基线模型（B1-B7，含基础设施拓扑和Yabe依赖网络）
   5.3 训练/验证/测试分割

§6 Results                                             (~2.5页)
   6.1 主结果：vs. 七类基线（Table 1，突出超越三条传统）
   6.2 消融实验（Table 2）
   6.3 跨冲击泛化（Table 3）

§7 Analysis                                            (~2页)
   7.1 三条传统的互补性分解（Figure 1）
   7.2 流量/经济韧性的空间分离（Figure 2：地图）
   7.3 Agent推理案例（Figure 3）
   7.4 预警时间窗口（Figure 4）

§8 Conclusion & Policy Implications                    (~0.5页)
```

---

## Part 9：实现路线图

```
阶段1：数据处理（4周）
────────────────────────────────────────────────────
Week 1-2: Veraset数据清洗与CBG聚合
          ① 读取2023全年Parquet文件
          ② 坐标→CBG空间关联（TIGER shapefile + sjoin）
          ③ 日度CBG访问量矩阵（365 × N_cbg）
          ④ 小时级时间戳（Tool 2用）
          ⑤ home_cbg提取（Tool 3用）
          输出：daily_visits_{city}.parquet
                hourly_visits_{city}.parquet
                visitor_source_{city}.parquet

Week 3: 韧性标签 + 基础设施特征计算【新增B6数据处理】
          ① EPA AirNow API确认冲击边界
          ② 批量计算RAR_v
          ③ 批量计算RAR_s（Spending或dwell代理）
          ④ 下载EPA Smart Location Database
             → 按GEOID关联到CBG，输出infra_features_{city}.csv
          ⑤ （可选）OSM道路网络拓扑计算（NetworkX + OSMnx）
          输出：resilience_labels_{city}.csv
                infra_features_{city}.csv

Week 4: 图构建 + UMR特征 + Yabe依赖网络【新增B7数据处理】
          ① 构建8帧周度CBG-POI异构图
          ② 批量UCR特征向量计算（6个工具）
          ③ 构建POI-POI行为依赖网络（Yabe方法，4-5月共访）
             → 计算每个CBG的聚合依赖特征（6维）
          输出：temporal_graphs_{city}/
                umr_features_{city}.npy
                yabe_cbg_features_{city}.csv

阶段2：模型实现（4周）
────────────────────────────────────────────────────
Week 5-6: TME实现与预训练（PyG框架）
Week 7: MobAgent实现（LangChain ReAct + API调用）
Week 8: 预测头实现与联合训练

阶段3：实验（4周）
────────────────────────────────────────────────────
Week 9-10: 主实验（B1-B7全部基线 + 消融A1-A5）
           【新增】B6和B7的训练与评估
           【新增】E1三条传统互补性分析
           【新增】E5基础设施vs.行为贡献解耦
Week 11:   跨冲击泛化实验（NYC 2025）
Week 12:   分析实验与可视化

阶段4：写作（3周）
────────────────────────────────────────────────────
Week 13-15: 论文写作 → 提交KDD 2026
```

---

## Part 10：依赖库与环境

```python
dependencies = {
    "data_processing": [
        "pandas>=2.0",
        "geopandas>=0.14",
        "pyarrow>=14.0",
        "shapely>=2.0",
        "requests>=2.31",
        "osmnx>=1.6"          # 【新增】OSM道路网络拓扑（B6可选）
    ],
    "graph_learning": [
        "torch>=2.1",
        "torch_geometric>=2.4",
        "torch_scatter",
        "torch_sparse",
        "networkx>=3.1"
    ],
    "llm_agent": [
        "openai>=1.35",
        "langchain>=0.2",
        "langchain-openai",
        "google-generativeai"
    ],
    "analysis_visualization": [
        "scipy>=1.11",
        "scikit-learn>=1.3",
        "xgboost>=2.0",
        "matplotlib>=3.7",
        "seaborn>=0.13",
        "contextily>=1.5",
        "statsmodels>=0.14"   # 【新增】E5解耦回归分析
    ]
}

hardware = {
    "TME训练"    : "4× NVIDIA L40S (44GB)，预计~6小时",
    "MobAgent推理": "CPU主导，预计费用~$200-400（GPT-4.1）",
    "数据处理"   : "内存≥256GB",
    "存储"       : "≥2TB"
}
```

---

## Part 11：参考文献（v3.0更新）

```
[1]  Guo, B., Li, D., Hong, Z., Sun, K., Huang, H., Prakash, A., &
     Wang, S. (2026). Enhancing the Socioeconomic Understanding of
     Foundation Models with Urban Mobility. arXiv:2606.01745.
     → 直接对话：MobFusion被动融合 vs. MobilityVitals主动推理；
       静态截面预测 vs. 动态韧性预测

[2]  Liu, T., Pang, H., Zhang, X., Ouyang, T., Zhang, Z., Feng, J.,
     Li, Y., & Hui, P. (2026). CityLens: Evaluating Large
     Vision-Language Models for Urban Socioeconomic Sensing.
     ICLR 2026.
     → 回应：LVLM对抽象经济指标失效（R²≈0）；
       本研究用移动行为推理弥补视觉信号缺失

[3]  Wang, S., Zheng, Y., Wang, G., Yabe, T., Moro, E., &
     Pentland, A. S. (2024). Infrequent Activities Predict Economic
     Outcomes in Major American Cities.
     Nature Cities, 1, 305–314.
     → 建立在：非频繁活动携带最强经济信号；
       超越：迁移至韧性预测，构建机制性工具体系

[4]  Zheng, Y., Keith, D. R., Wang, S., Diao, M., & Zhao, J. (2024).
     Effects of Electric Vehicle Charging Stations on the Economic
     Vitality of Local Businesses.
     Nature Communications, 15, 7437.
     → 借鉴：Veraset访问量与消费支出因果强相关验证；
       支持RAR_v作为经济韧性代理的合理性

【新增】
[5]  Yabe, T., García Bulle Bueno, B., Frank, M. R., Pentland, A., &
     Moro, E. (2024). Behaviour-based Dependency Networks between
     Places Shape Urban Economic Resilience.
     Nature Human Behaviour.
     → 直接对话（B7基线来源）：行为依赖网络将韧性可预测性
       提升40%；本研究在Yabe发现基础上引入时序动态和LLM推理；
       传统三的代表性工作

[6]  Ouyang, M., & Duenas-Osorio, L. (2012). Time-dependent
     Resilience Assessment and Improvement of Urban Infrastructure
     Systems. Chaos: Journal of Nonlinear Science, 22, 033122.
     → 基础设施拓扑传统的经典方法论来源（B6基线）

[7]  Colon, C., Hallegatte, S., & Rozenberg, J. (2021). Criticality
     Analysis of a Country's Transport Network via an Agent-based
     Supply Chain Model. Nature Sustainability, 4, 209–215.
     → 基础设施网络拓扑与经济韧性的代表性研究（B6参考）

[8]  Reggiani, A., Bucci, P., & Russo, G. (2011). Accessibility and
     Impedance Forms: Empirical Applications to the German
     Commuting Network. International Regional Science Review.
     → 基础设施可达性与区域韧性的早期系统性研究

[9]  Meerow, S., Newell, J. P., & Stults, M. (2016). Defining Urban
     Resilience: A Review. Landscape and Urban Planning, 147, 38–49.
     → 城市韧性概念综述，三条传统框架来源

[10] Martin, R., & Sunley, P. (2015). On the Notion of Regional
     Economic Resilience. Journal of Economic Geography, 15(1), 1–42.
     → 社会经济结构传统的奠基性文献（B1基线）

[11] Manvi, R., Khanna, S., Mai, G., Burke, M., Lobell, D., &
     Ermon, S. (2024). GeoLLM: Extracting Geospatial Knowledge
     from Large Language Models. ICLR 2024.

[12] Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K.,
     & Cao, Y. (2022). ReAct: Synergizing Reasoning and Acting in
     Language Models. ICLR 2023.

[13] Moro, E., Calacci, D., Dong, X., & Pentland, A. (2021).
     Mobility Patterns are Associated with Experienced Income
     Segregation in Large US Cities.
     Nature Communications, 12, 4633.

[14] Chang, S., Pierson, E., Koh, P. W., et al. (2021). Mobility
     Network Models of COVID-19 Explain Inequities and Inform
     Reopening. Nature, 589(7840), 82–87.
```

---

## 附录：工具→基线→传统 完整对应关系

```
三条传统与本研究的对话矩阵：

传统一（社经结构）  →  B1基线  →  与UMR的E5控制变量分析
传统二（基础设施）  →  B6基线  →  验证物理可达性是否被行为信号涵盖
传统三（行为依赖）  →  B7基线  →  验证时序动态是否超越静态依赖网络

本研究提案（UMR）：
    Tool 1（活动冗余）    ←→  传统二（替代路径）+ 传统三（功能依赖）
    Tool 2（时间弹性）    ←→  新维度（时序动态，三条传统均未涉及）
    Tool 3（来源冗余）    ←→  传统三（依赖来源多元化）
    Tool 4（活动结构）    ←→  传统一（产业多样性的行为侧表达）
    Tool 5（网络连通）    ←→  传统二（连通性）+ 传统三（网络中心性）
    Tool 6（历史响应）    ←→  新维度（自经历的韧性记录，三条传统均无法提供）

最终论证：
    MobilityVitals > max(B1, B6, B7, B3) 且
    E5中UMR系数在控制B1+B6后仍显著
    → 日常移动节律包含三条传统之外不可替代的韧性信息
```