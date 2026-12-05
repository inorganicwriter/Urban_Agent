# 外部真实事件与移动数据验证数据规范 (External Validation Data Contract)

> [!CAUTION]
> ### 重要声明与事实勘误 (Notice & Retraction)
> 1. **数据性质勘误**：此前演示所使用的 `data/external/SZ_20230907_HAIKUI` 序列为**合成演示数据 (Synthetic Demo)**，非真实经过审计的历史观测。现已规范重命名为 `data/external/SZ_20230907_HAIKUI_SYNTHETIC_DEMO`，标注为 `data_kind: "synthetic"` 及 `provenance_status: "unverified"`。
> 2. **结论撤回**：收回任何声称“已完成真实历史数据高精度验证/外部闭环成功完成”的表述。该勘误针对深圳合成演示；北京核心 OD 后报事件按第0节的分组件契约单独判断，校准诊断不得写成独立测试或物理灾情验证。
> 3. **防循环泄露约束**：外部事件严禁在缺乏权威气象预报源与发布时间戳的前提下输入人工定制的 `hazard_distribution`；实测灾情数据 (`impacts.csv`) 仅用于后验空间秩相关计算，严禁输入模型。

---

## 0. 北京核心 OD 后报验证范围

核心研究事件必须使用 `validation_scope: "od_mobility_hindcast"`、`city_name: "Beijing"`、
`input_mode: "observed_hindcast"` 和 `require_observed_od: true`。活动、OD 和逐区逐小时气象
必须覆盖完整分析窗口；核心事件禁止使用重力 OD 回退。其他活动序列或合成强度事件只能标为
`activity_hindcast`、`ex_ante_scenario` 或 `diagnostic`；正常参考窗口标为 `non_event_control`。
辅助事件和控制均不进入核心自动发现和正式精度结论。

核心事件必须提供分组件 `component_provenance`：

- `mobility.status = "verified"`；
- `od.status = "verified"` 且 `od.full_analysis_window = true`；
- `od.post_event_use = "evaluation_only"`；
- `weather.mode = "observed_hindcast"`；
- 物理灾情明确标为 `partial_*` 或 `unavailable`，未记录分区保持缺失而非零值。

`lead_time_hours` 表示气象提前期；`baseline_window_hours` 表示活动归一化窗口，默认 24 小时。
灾后活动与 OD 只能用于评估。校准事件即使数值门禁合格也只能输出 `DIAGNOSTIC`，只有未参与
调参的冻结测试事件才能支持正式 `PASS`。核心科学门禁失败时 CLI 返回退出码 `3`。

当前核心事件为 `BJ_20240423_RAIN_HINDCAST`、`BJ_20240519_RAIN_HINDCAST` 和
`BJ_20240525_RAIN_HINDCAST`，三者均为校准事件，因此独立测试状态仍为 `BLOCKED`。
`BJ_20240525_RAIN_HINDCAST` 在注册前已查看移动性结果，其灾前窗口还包含 `0519` 事件，
不得作为独立测试证据。基线包括 24h/168h 季节朴素法和仅用灾前活动拟合的 Ridge AR(1,24)。
物理灾情、真实排水能力和精确事前定量预报缺口不因 OD 完整而自动消失。

已有 `BJ_20240410_NON_EVENT_CONTROL` 和 `BJ_20240508_NON_EVENT_CONTROL` 两个 114h、16 区、
完整 OD 的正常参考窗口。核心与控制事件均输出 `od_validation.csv`，包括事件期变化、恢复比、
目的地多样性、活跃目的地、零单元比例和城市流量加权指标；所有灾后 OD 均为 evaluation-only。

---

## 1. 核心治理原则

1. **真实性与严禁伪造 (No Synthetic Masquerading)**：
   - 严禁将合成生成的数据伪装为真实观测数据。
   - 数据属性 (`data_kind`) 严格分为：
     - `"observed"`：真实世界历史观测。**必须**具有 `provenance_status: "verified"` 并附带公开数据源 URL/数据集 ID、原始文件哈希及聚合方法；否则将被系统直接拒绝加载。
     - `"synthetic"`：合成测试或演示数据。在 CLI 中运行必须显式指定 `--allow-unverified`（或 `--dry-run`），否则以 `exit code 2` 拒绝执行。
     - `"fixture"`：极简测试桩数据。在 CLI 中运行必须显式指定 `--dry-run`，否则以 `exit code 2` 拒绝执行。
2. **因果时序与事前性保证 (Ex-ante Causality)**：
   - 模型推演输入**仅允许使用灾害发生前（提前期 `lead_time_hours`）已发布的气象预警与预报**。
   - 若只能获取事后实际观测雨量作为气象强迫，元数据中必须显式标记 `input_mode: "observed_hindcast"`，并在报告中明确提示属于后报验证 (Hindcast)，而非真实事前推演。
3. **防泄露与防循环相关 (Anti-Leakage & Provenance)**：
   - 严禁使用与实测灾情循环相关的局部灾害强度输入。若 `event.json` 包含 `hazard_distribution` 但未提供可验证的事前预报源与发布时间戳，系统将自动丢弃该输入并采用模型默认空间分布。
   - `impacts.csv` 绝不参与模型推演，仅用于事后评估预测脆弱度与实测灾情的 Spearman 相关性。
4. **严格事件级留出 (Strict Event-Level Holdout)**：
   - 测试事件集合 (`role: "test"`) 严禁参与模型权重调优、超参数优化或智能体微调。
   - 调优仅允许在明确标记为 `role: "calibration"` 的事件上进行，且测试集与校准集事件 ID 必须严格互斥。
5. **自动化质量门禁标准 (Quality Gate Standards)**：
   - 验证报告和 CLI 输出均由代码自动判定门禁状态：
     - **Provenance 审计**：必须为 `observed` 且 `verified`。
     - **基线超越检验**：RMSE 不得高于任何基线，且相对最佳基线的技巧分必须至少为 2%。基线为 24h/168h 季节朴素法和仅用灾前活动拟合的 Ridge AR(1,24)。
     - **空间排序方向**：优先使用扣除灾前安慰剂窗口日常波动后的超额损失；Spearman 相关系数必须为正且 `p < 0.10`。不显著时标为 `INCONCLUSIVE`，不得宣称空间排序有效。
     - **不确定性覆盖**：95% 置信带实际覆盖率 (PICP) $\ge 80.0\%$。
     - **振幅误差精度**：最大活动损失绝对误差 $\le 15.0\%$。
   - 任意一项失败或无法得出结论，综合门禁即为 **`FAILED`**，禁止宣称闭环完成。校准事件只能输出 `DIAGNOSTIC`，即使部分数值门禁通过也不能作为独立测试证据。

---

## 2. 目录结构

每个外部验证事件独立存放在 `data/external/<event_id>/` 目录下：

```text
data/external/
├── README.md                          # 本规范说明文档
└── <event_id>/                        # 事件目录（如 BJ_20240525_RAIN_HINDCAST）
    ├── event.json                     # 事件元数据与预警输入
    ├── quality.json                   # 数据质量、覆盖范围和已知混杂因素
    ├── zones.csv                      # 外部空间单元到模型分区的映射（北京16区；旧fixture为12区）
    ├── activity.csv                   # 小时级区域活动代理观测序列
    ├── od.csv                         # 核心事件必需：小时级真实 OD 矩阵
    ├── weather.csv                    # 逐区逐小时气象强迫
    ├── station_weather.csv            # 可选：测站观测，不代表完整分区覆盖
    ├── model_forecast_weather.csv      # 可选：历史数值预报，须注明初始化信息限制
    ├── impacts.csv                    # 可选：区域实际物理灾情/积水观测，仅用于评估
    └── PROVENANCE.json                # 数据来源、授权及 SHA-256 校验清单
```

---

## 3. 文件格式与字段定义

### 3.1 `event.json`（事件元数据）

| 字段 | 类型 | 必填 | 约束与说明 | 示例 |
| :--- | :--- | :--- | :--- | :--- |
| `event_id` | string | 是 | 唯一事件标识符 | `"BJ_20240525_RAIN_HINDCAST"` |
| `city_name` | string | 是 | 城市名称，需与模型城市匹配 | `"Beijing"` |
| `hazard_type` | string | 是 | 灾害类型：`"rainstorm"`, `"typhoon"`, `"extreme_heat"`, `"urban_flood"`, `"transit_failure"` | `"rainstorm"` |
| `start_time` | string | 是 | 灾害事件起始时间（ISO 8601，含时区） | `"2024-05-25T09:00:00+08:00"` |
| `end_time` | string | 是 | 灾害事件结束时间（ISO 8601，含时区） | `"2024-05-26T03:00:00+08:00"` |
| `forecast_available_time` | string | 是 | `ex_ante_forecast` 必须 `<= start_time - lead_time_hours`；后报可记录资料获取时间，不得解释为历史发布时间 | `"2024-05-25T06:00:00+08:00"` |
| `lead_time_hours` | integer | 是 | 预报提前期（小时），`>= 1` | `12` |
| `baseline_window_hours` | integer | 否 | 活动归一化窗口，默认完整 24h，与气象提前期分离 | `24` |
| `duration_hours` | integer | 是 | 灾害持续时间（小时），`>= 1` | `18` |
| `total_hours` | integer | 是 | 总验证窗口时长（小时），`>= duration_hours + 12` | `96` |
| `event_start_hour` | integer | 是 | 事件在总窗口中的相对小时索引（从0开始） | `24` |
| `peak_intensity` | float | 是 | 归一化灾害强度峰值，区间 `[0.0, 1.0]` | `0.95` |
| `hazard_distribution` | object | 否 | 分区局部冲击强度（需附带事前预报源和时间戳，否则将被丢弃） | `null` |
| `forecast_source` | string | 是 | 气象预报或预警发布权威机构 | `"深圳市气象局历史预警记录"` |
| `role` | string | 是 | 数据用途，`"test"` 或 `"calibration"` | `"test"` |
| `data_kind` | string | 是 | 数据性质，`"observed"`、`"synthetic"` 或 `"fixture"` | `"synthetic"` |
| `provenance_status` | string | 否 | 审计状态，`"verified"` 或 `"unverified"`（`data_kind: observed` 强制要求 `"verified"`） | `"unverified"` |
| `input_mode` | string | 是 | 输入模式，`"ex_ante_forecast"` 或 `"observed_hindcast"` | `"observed_hindcast"` |
| `validation_scope` | string | 否 | 验证范围；北京核心为 `"od_mobility_hindcast"`，默认 `"diagnostic"` | `"od_mobility_hindcast"` |
| `require_observed_od` | boolean | 否 | 核心 OD 事件必须为 `true`，禁止回退 | `true` |
| `component_provenance` | object | 核心必填 | 移动性、OD、气象、物理灾情及静态上下文的分组件状态 | 见第0节 |

### 3.2 `zones.csv`（空间映射表）

将外部数据中的源区域（如行政区、街道办事处、交通小区）映射至目标城市模型分区。北京核心
使用注册的 16 个 `BJ_*` 行政区；旧工程 fixture 使用 12 个 `SZ_*` 分区，二者不能混用。

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `source_zone_id` | string | 外部数据中的原始区域标识符 |
| `model_zone_id` | string | 对应的城市模型分区 ID，必须属于目标城市注册分区 |
| `weight` | float | 该源区域计入模型分区的权重比例（`> 0.0`），同一源区域的所有权重和应为 1.0 |

### 3.3 `activity.csv`（小时级活动观测表）

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `timestamp` | string | 小时观测时间戳（ISO 8601，如 `2023-09-07T00:00:00+08:00`），时区必须与 `event.json` 一致 |
| `zone_id` | string | 区域标识（对应 `zones.csv` 中的 `source_zone_id` 或直接为 `model_zone_id`） |
| `activity_metric` | float | 小时聚合活动绝对指标（如进出站客流量、定位活跃人次、通过车次等，`>= 0.0`） |
| `metric_type` | string | 活动代理类型（如 `"metro_ridership"`, `"cellular_activity"`, `"traffic_flow"`） |

**时序连续性要求**：
- 每个区域的时间序列必须严格连续（步长 1 小时），不得缺失、跳跃或重复。
- 总小时数必须与 `event.json` 的 `total_hours` 完全一致。

### 3.4 `impacts.csv`（可选：区域物理灾情表）

用于空间维度的 Rank 相关性验证（如易涝点数量、抢险出警记录、路段积水阻断次数等）：

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `zone_id` | string | 区域标识符（`model_zone_id` 或 `source_zone_id`） |
| `impact_score` | float | 归一化影响得分 `[0.0, 1.0]` 或实测灾情绝对计数值 |
| `impact_type` | string | 灾情类型（如 `"waterlogging_points"`, `"traffic_disruption_events"`） |

### 3.5 `PROVENANCE.json`（数据来源与校验表）

```json
{
  "event_id": "SZ_20230907_HAIKUI_SYNTHETIC_DEMO",
  "data_kind": "synthetic",
  "provenance_status": "unverified",
  "source_name": "Synthetic Demonstration Dataset (Unverified Demo)",
  "license": "CC0-1.0 (Public Domain)",
  "retrieved_at": "2026-10-18T00:00:00+08:00",
  "time_range": "2023-09-06T18:00:00+08:00 to 2023-09-10T17:00:00+08:00",
  "checksums": {
    "event.json": "...",
    "zones.csv": "...",
    "activity.csv": "...",
    "impacts.csv": "..."
  }
}
```

> **注意**：当 `data_kind: "observed"` 或 `provenance_status: "verified"` 时，`PROVENANCE.json` 还必须包含以下字段：
> - `source_url` 或 `dataset_id`：可追溯的数据源公开链接或数据库登记号。
> - `raw_file_checksums`：未经聚合的原始数据文件 SHA-256 哈希字典。
> - `aggregation_method`：原始数据至 `activity.csv` 的清洗聚合算法描述。

---

## 4. 运行与验证指引

1. 自动发现并运行北京核心 OD 后报事件（辅助诊断默认排除）：
   ```powershell
   python run_external_validation.py --monte-carlo 20
   ```
2. 运行指定核心事件：
   ```powershell
   python run_external_validation.py --event-id BJ_20240519_RAIN_HINDCAST --monte-carlo 20
   ```
3. 运行隔离合成测试桩（Dry-run 冒烟测试）：
   ```powershell
   python run_external_validation.py --data-root tests/fixtures/external --event-id minimal_event --dry-run
   ```
4. 运行未验证合成演示序列（仅诊断，需显式授权）：
   ```powershell
   python run_external_validation.py --event-id SZ_20230907_HAIKUI_SYNTHETIC_DEMO --allow-unverified
   ```
