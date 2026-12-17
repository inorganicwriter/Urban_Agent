# 服务器数据适配与测试运行指南（给负责服务器的 Agent）

工作分两个阶段，**第二阶段必须等研究负责人明确批准后才能开始**：

- **第一阶段：数据适配**（第 0–8 节）。把 2026 年测试期数据接入当前代码，在**不改代码**的前提下自检，然后提交报告。
- **第二阶段：配置 API Key 并正式运行测试**（第 9 节）。正式测试运行只能跑一次。

本地仓库是唯一的参考版本。所有代码修改都在本地完成；服务器只检出本地提交，不在服务器上改代码。

---

## 0. 规则（必须遵守）

1. **不改代码**。`urban_resilience/`、`prepare_beijing_data.py`、`tests/` 一律不改。遇到代码不支持的情况，停下来，
   按第 7 节的格式报告。
2. **不改预注册的规则**：阈值、窗口长度、样本量、prompt 都不动。这些规则由预注册文件约束。
3. **原始数据不离开服务器**。高德原始数据、`outputs/`、`data/beijing_sources/text/`、降水 `.npz` 都被 git 忽略，不要
   提交，也不要上传到任何地方。可以提交的只有：`data/beijing_sources/grid_events.json`（事件注册表）；如果节假日确需
   补充，还有 `data/beijing_sources/holiday_calendar.json`。
4. **第一阶段不碰 LLM 密钥**。数据适配用不到 `URBAN_LLM_API_KEY`。任何阶段都不要把密钥写进文件、脚本、日志或报告。
5. **改写 `outputs/grid/` 之前先备份**（见第 4 节）。2026 年不含 LLM 的测试结果已经算过一次，任何差异都要报告，不能
   悄悄覆盖。
6. **第一阶段不运行 `run-test --yes`**。不加 `--yes` 的 `run-test` 只打印测试事件和成本估算，可以用来自检。

---

## 1. 先对齐代码版本

```bash
git fetch origin
git checkout <研究负责人给你的提交或分支>
git status --porcelain --untracked-files=no   # 必须为空：run-test 拒绝在有未提交改动的工作区上运行
pip install -r requirements.txt
python -m pytest -q                           # 必须全部通过
```

---

## 2. 需要达到的最终状态（验收清单）

| # | 内容 | 位置 / 格式 | 由谁读取 |
|---|---|---|---|
| A | 事件注册表含 2026 年事件，且合格标记正确 | `data/beijing_sources/grid_events.json` | `data/registry.py` |
| B | 2026 年降水产品 | `data/beijing_sources/gridded_hourly_precip_2026.npz` | `LocalPrecipitationProvider`（按年份自动发现） |
| C | 节假日日历覆盖 2026 年（已有：元旦、春节、清明、劳动节、端午、中秋、国庆及调休） | `data/beijing_sources/holiday_calendar.json` | `data/calendar.py` |
| D | 同时覆盖校准期和测试期的 1 km 面板 | `outputs/grid/inflow_1000m/` | `LocalMobilityProvider` |
| E | 500 m 面板（只用它的格子表做静态特征的成员关系） | `outputs/grid/inflow_500m/` | 同上 |
| F | 静态特征缓存（建在全量 500 m 格网上） | `outputs/grid/features/{static,osm,euluc}_cells.csv` | `data/static_features.py` |
| G | 每个合格事件的 1 km 目标表 | `outputs/grid/targets/<事件>/1000m/{units.csv,summary.json,placebo_metrics.npz}` | H-A、E1、E3、H-B |
| H | 每个合格事件的 1 km 特征表 | `outputs/grid/features/<事件>/1000m/features.csv` | 同上 |
| I | 校准期半合成数据（E3 的分类器训练用） | `outputs/grid/evaluation/calibration/synthetic/{truth.csv,tool_features.csv.gz}` | `run-test` |
| J | 文本台账（可选；没有则视为未接入） | `data/beijing_sources/text/{warnings.csv,impacts.csv}` | `data/text_evidence.py` |

正式测试运行只用 `1000m` 这一个尺度。500 m、2 km 和扩展面板在测试期**不需要**。

---

## 3. 各项数据的格式契约

代码对这些契约是严格检查的：一旦不满足就直接报错，不会悄悄填 0 或空值。报错信息会告诉你哪里不对。

### B. 降水产品 `gridded_hourly_precip_2026.npz`

- 由 `np.savez_compressed` 写出，包含以下键：
  - `times`：本地时间（北京时间）的 ISO 字符串，**不带时区**，例如 `2026-03-01T00:00`，逐小时连续；
  - `lon`、`lat`：格点坐标，**WGS-84**；
  - `precip_mm`：形状为（小时数 × 格点数）的 float32，缺测为 NaN；
  - `source`：一句说明来源的字符串。
- **覆盖范围要包含整个 2026 年面板时段**，最好前后再各留几天：雨天会从基线和安慰剂窗口里剔除，这一步需要读整个时段
  的雨量；不能只覆盖事件本身。
- 用现有工具下载（与 2023–24 年产品同源）：
  ```python
  from urban_resilience.data.gridded_precip import download_gridded_precip
  download_gridded_precip("2026-02-17", "2026-08-07", path="data/beijing_sources/gridded_hourly_precip_2026.npz")
  ```
  下载是原子写入，中断后重跑会从缓存继续。

### D/E. 面板（`GridPanel` 目录格式）

每个面板目录包含以下文件：

- `values.npy`：float32，形状为（小时数 T × 单元数 N），表示每小时流入人数，缺失为 NaN；
- `valid_hour.npy`：长度为 T 的 bool，表示这一小时是否通过全市质量门槛；
- `cells.csv`：索引列名为 `unit_id`，必须有 `longitude`、`latitude`（**GCJ-02**）、`x_km`、`y_km`；建议有 `col`、
  `row`、`district`（取值为 `BJ_HAIDIAN` 这类代码）；
- `meta.json`：至少包含 `start`（带 +08:00 的 ISO 时间）、`hours`、`timezone`（`Asia/Shanghai`）、`scale_m`。

**关键约束：一个 `1000m` 面板必须同时覆盖校准期和测试期。** 原因有两个：

- `build-grid-targets` 和 `build-grid-features` 会对注册表里**所有**合格事件逐个面板构建；
- `run-test` 在同一个面板上训练校准事件、评估测试事件。

推荐做法：把现有的 2023–24 年 1 km 面板和 2026 年数据**拼成一个面板**，要求如下：

- 时间轴从 2023-09-01 一直连续到 2026 年数据结束；中间没有数据的小时，值记为 NaN，`valid_hour` 记为 False；
- **单元 ID 与现有 1 km 面板完全一致**，即 500 m 格网 2×2 合并后的块 ID，形如 `1000m_<col>_<row>`；`cells.csv` 直接
  沿用现有的；
- 2023–24 年那一段的数值必须与现有面板**逐字节一致**，第 6 节有检查方法。

如果 2026 年原生 1 km 格子对不上 500 m 格网的 2×2 块（无法得到相同的单元 ID），**就停下来报告**，不要自行编造映射。
这需要在本地做设计决定。

### F. 静态特征

- 三个缓存文件都是按 500 m 格子 ID 索引的表，并且必须建在**全量 500 m 格网**上（坐标表里的全部 61,840 个格子）。
  一个缓存如果缺了面板里的某些格子，会被直接拒绝。
- 如果服务器上的缓存行数不是 61,840：先备份，然后删掉，让 `build-grid-features` 在全量格网上重建。
- `static_1000m.csv` 覆盖文件**不建议**使用。如果一定要用，它的索引必须恰好覆盖面板里的全部 `unit_id`，否则会报错。

### J. 文本台账（UTF-8 CSV）

- `warnings.csv` 的列：`issue_time`、`expire_or_cancel_time`、`hazard_type`、`severity_level`、`scope_level`、
  `affected_districts`、`raw_text`，可选 `warning_id`。
- `impacts.csv` 的列：`event_date`、`report_time`、`clear_time`、`district`、`location_name`、`lon`、`lat`、
  **`crs`**、`impact_type`、`water_depth_cm`、`raw_text`。
- 时间可以带时区，也可以不带；不带时区按北京时间处理。解析失败的时间会记一条警告，请把警告数量报告出来。
- **`crs` 是必填列**，取值为 WGS-84、GCJ-02 或 BD-09（`WGS 84`、`gcj-02`、`bd-09ll` 这类写法都能识别）。只要有坐标而
  坐标系未知，加载就会报错，因为猜错坐标系会让记录偏移约 0.5 km。
- 预警等级可以写颜色、数字 1–4，或者 Ⅰ–Ⅳ 级。

---

## 4. 操作步骤

### 步骤 0：盘点现状并备份（先报告，再动手）

```bash
mkdir -p ../urban_agent_backup && cp -r outputs/grid ../urban_agent_backup/outputs_grid   # 备份放在仓库外，名字不带日期
python - <<'EOF'
import json
from urban_resilience.data import default_beijing_bundle
b = default_beijing_bundle()
print("panels:", b.mobility.available_panels())
for n in b.mobility.available_panels():
    p = b.load_panel(n); print(n, p.timestamps[0], "->", p.timestamps[-1], "units", len(p.unit_ids))
print("precip products by year:", b.precipitation.products())
reg = json.load(open("data/beijing_sources/grid_events.json", encoding="utf-8"))
print("registry:", [(r["event_id"], r["flags"]["eligible"]) for r in reg["events"]])
import pandas as pd
for f in ("static_cells.csv", "osm_cells.csv", "euluc_cells.csv"):
    try: print(f, len(pd.read_csv(f"outputs/grid/features/{f}", usecols=[0])))
    except FileNotFoundError: print(f, "missing")
EOF
```

把输出原样报告出来。如果面板布局不符合第 3 节 D 的要求，先停在这里。

### 步骤 1：降水产品（B）

按第 3 节下载。然后检查：`b.load_precip(2026).times` 的起止时间是否覆盖 2026 年面板时段。

### 步骤 2：1 km 面板（D）

按第 3 节拼接，再用第 6 节的检查确认 2023–24 年那一段逐字节一致。

### 步骤 3：事件注册表（A）

只对 2026 年时段重新筛选事件；校准事件会被原样保留：

```python
from urban_resilience.data import default_beijing_bundle
from urban_resilience.grid.build import load_registry
from urban_resilience.grid.targets import build_grid_event_registry
b = default_beijing_bundle()
build_grid_event_registry(
    b.load_panel("1000m"),                                  # 必须覆盖 2026 年时段
    b.load_precip(2026),
    load_registry(),                                        # 若 2026 年数据有自己的质量门槛，先设置 URBAN_BEIJING_REGISTRY 指向它
    holidays=b.calendar.calendar_exclusions(holiday_pad_days=0),
)
```

完成后检查：
- 4 个校准事件仍在，且合格标记不变；
- 新增的 2026 年事件 ID 没有重复（重复时代码会直接报错）；
- 合格事件的数量和日期与此前在服务器上看到的 6 个是否一致。**不一致就报告**，不要手工改注册表。

### 步骤 4：目标表（G）

只建 1 km，以免去找测试期并不存在的 500 m 和 2 km 面板：

```python
from urban_resilience.grid.targets import run_phase2
run_phase2(scales=(1000,), rebuild_registry=False, include_expanded=False)
```

这一步会重建**所有**合格事件（包括校准事件）的 1 km 目标表。

### 步骤 5：特征表（H）与静态缓存（F）

```python
from urban_resilience.grid.features import run_phase3
run_phase3(panel_names=("1000m",))
```

缺少的静态缓存会先在全量 500 m 格网上建好，然后所有特征都通过数据接口读取。

### 步骤 6：文本台账（J，可选）

把 CSV 放到 `data/beijing_sources/text/`，然后确认 `b.text_evidence.load_text_evidence()` 能加载、没有报错。

---

## 5. 自检脚本（必须全部通过）

```python
import numpy as np, pandas as pd
from urban_resilience.data import default_beijing_bundle
from urban_resilience.grid.test_run import CALIBRATION_EVENTS, CALIBRATION_SYNTHETIC

b = default_beijing_bundle()
events = b.events.load_events(eligible_only=False)        # 有重复事件 ID 时会报错
test = b.test_event_ids()
print("test events:", test); assert test, "no eligible test event"
panel = b.load_panel("1000m", validate=True)
tz = panel.timestamps.tz
for e in [s for s in events if s.event_id in (*CALIBRATION_EVENTS, *test)]:
    rows = panel.timestamps.get_indexer(e.window(tz))
    assert (rows >= 0).all(), f"{e.event_id}: window outside the 1000m panel"
b.blocked_dates(events)                                   # 缺降水产品或日历缺年份时会报错
static = b.load_static("1000m", panel.unit_ids, validate=True)   # 单元 ID 对不上时会报错
for e in [*CALIBRATION_EVENTS, *test]:
    f = pd.read_csv(f"outputs/grid/features/{e}/1000m/features.csv", index_col="unit_id")
    t = pd.read_csv(f"outputs/grid/targets/{e}/1000m/units.csv", index_col="unit_id")
    print(e, "units", len(t), "rain finite share", round(float(np.isfinite(f["e_rain_total_mm"]).mean()), 3),
          "static NaN share", round(float(f.filter(like="b_").isna().mean().mean()), 3))
    assert np.isfinite(f["e_rain_total_mm"]).mean() > 0.99, f"{e}: rain features missing"
for name in ("truth.csv", "tool_features.csv.gz"):
    assert (CALIBRATION_SYNTHETIC / name).is_file(), f"missing {name}"
text = b.text_evidence.load_text_evidence()
print("text connected:", text.connected, "warnings", len(text.warnings), "impacts", len(text.impacts))
print("ALL CHECKS PASSED")
```

然后运行不带 `--yes` 的 dry run，确认测试事件列表和 LLM 成本估算：

```bash
python prepare_beijing_data.py run-test
```

---

## 6. 与已有结果对比（必须报告）

2026 年不含 LLM 的测试结果此前已经算过。重建之后，请把下面三项与备份逐一对比：

1. **校准事件**的 `features.csv` 和 `units.csv` 应与备份一致：特征表逐字节一致；目标表只允许一种差异，即"没有事件
   指标的单元，p 值现在为 NaN"（这是已登记的修正）。
2. **测试事件**的特征表和目标表，列出每个有差异的列，以及差异有多大。
3. 拼接后 1 km 面板的 2023–24 年那一段与旧面板逐字节一致：
   ```python
   import numpy as np
   from urban_resilience.core.panel import GridPanel
   old = GridPanel.load("../urban_agent_backup/outputs_grid/inflow_1000m"); new = GridPanel.load("outputs/grid/inflow_1000m")
   n = len(old.timestamps)
   assert new.timestamps[0] == old.timestamps[0] and list(new.unit_ids) == list(old.unit_ids)
   assert np.array_equal(np.asarray(new.values[:n]), np.asarray(old.values), equal_nan=True)
   assert np.array_equal(new.valid_hour[:n], old.valid_hour)
   ```

任何一项不一致都不要"修正"数据去凑结果，原样报告即可。

---

## 7. 报告格式（完成或停下时都要报告）

```
状态：完成 / 停在步骤 N
代码版本：<git rev-parse HEAD>
步骤 0 盘点输出：<原样粘贴>
注册表：合格测试事件 <列表>；与此前的 6 个是否一致
自检脚本：通过 / 失败（附完整报错）
与备份对比：校准事件 <一致/差异>；测试事件 <每个差异列与幅度>；面板 2023–24 年段 <一致/差异>
文本台账：是否接入；无法解析的时间条数
需要本地决定的问题：<例如 2026 年格子对不上 1 km 块 ID>
要提交的文件：仅 data/beijing_sources/grid_events.json（附 git diff）
```

注册表的改动请提交到单独的分支并推送，**不要**直接推送到 `main`，由本地审核后再合并。

---

## 8. 常见报错及含义

| 报错包含 | 含义 | 处理 |
|---|---|---|
| `Precipitation product ... covers ..., not ...` | 降水产品没有覆盖这段时间 | 补齐或延长 `gridded_hourly_precip_2026.npz` |
| `no holiday period in [YYYY]` | 节假日日历缺这一年 | 补充日历并在报告中说明 |
| `lists these event ids more than once` | 注册表里有重复事件 ID | 不要手工删除，报告即可 |
| `window ... is outside the panel` | 面板没有覆盖这个事件窗口 | 检查第 3 节 D 的拼接 |
| `lacks N of the panel's cells` / `not built on the full 500 m lattice` | 静态缓存不是建在全量格网上 | 备份后删除缓存，再重建 |
| `units of panel ... have no static feature` / `unit ids do not match` | 面板单元 ID 与静态特征对不上 | 检查 1 km 单元 ID（第 3 节 D） |
| `units have no coordinates in the panel's cell table` | 目标表里的单元不在面板格子表中 | 面板和目标表不是同一套单元，需要重建 |
| `needs a crs column` / `unknown system` | 灾情台账缺坐标系，或坐标系不认识 | 补上 `crs` 列 |
| `Static feature caches [...] are missing` | 静态缓存还没建 | 先运行步骤 5 |

---

## 9. 第二阶段：配置 API Key 并正式运行测试

### 9.1 开始前必须满足的条件（缺一项都不要开始）

1. 研究负责人已审阅第一阶段的报告，并**明确批准**开始正式测试运行。
2. 预注册 addendum 已由研究负责人并入预注册文档（这一步在本地完成，你只需要确认得到了答复）。
3. 第一阶段提交的注册表改动已在本地审核并合并进 `main`。服务器检出的是这个 `main` 提交，并且
   `git status --porcelain --untracked-files=no` 为空。
4. 第 5 节的自检脚本在这个提交上再跑一遍，仍然全部通过。

### 9.2 配置 API Key（只放在当前 shell 的环境变量里）

密钥由研究负责人提供。**不要写进任何文件**（包括 `.env`、脚本和日志），不要回显，也不要出现在报告里。

```bash
read -rs URBAN_LLM_API_KEY && export URBAN_LLM_API_KEY      # 输入时不显示，也不会进 shell 历史
export URBAN_LLM_BASE_URL=<研究负责人给的 OpenAI 兼容地址，例如 https://api.deepseek.com>
export URBAN_LLM_MODEL=<研究负责人给的模型名，例如 deepseek-chat>
```

三个变量都必须显式设置：不设 `URBAN_LLM_BASE_URL` 时，客户端默认连 OpenAI，和默认模型名对不上。`manifest.json`
会记录模型名和服务地址的主机名，但不会记录密钥。**续跑时这两项必须和启动时完全相同**，否则续跑会被拒绝。

用 `tmux`（或 `screen`）开一个会话，在里面完成后面所有步骤。正式运行要跑很长时间，断开 SSH 不能中断它；而且密钥
只存在于这个会话的环境里。

### 9.3 先用真实 LLM 做一次小规模演练

```bash
python prepare_beijing_data.py run-test --rehearsal
```

这一步在校准事件上用很小的样本调用真实 LLM，花费很少，用来确认密钥、地址和模型都正常。检查最新的
`outputs/grid/rehearsal/<时间>/manifest.json`：
- `status` 为 `finished`，`unresolved_errors` 为空；
- `served_models` 是预期的模型；
- `hard_cases/report.json` 里的 `llm_rejections_by_type` 中，`unparseable_reply` 只占很小比例。

任何一项不对，就停下来报告，不要开始正式运行。

### 9.4 预演，确认事件和成本

```bash
python prepare_beijing_data.py run-test
```

把打印出的测试事件和 LLM 成本估算报告给研究负责人。只有在负责人确认这一结果之后，才进入下一步。

### 9.5 正式运行（只运行一次）

```bash
python prepare_beijing_data.py run-test --yes 2>&1 | tee ../urban_agent_backup/run_test.log
```

- **不要**加 `--per-stratum` 或 `--areas`：正式运行只接受预注册的样本量，加了会被拒绝。
- **中断了**（断网、断电、Ctrl-C）：在同一个提交、同样的环境变量下，重新运行同一条命令即可从断点续跑。代码、输入、
  设置或包版本只要有一处变化，续跑都会被拒绝，并列出哪里不同。
- **结束时如果报告还有 LLM 案例没有答案**（`unresolved_errors`），说明这些案例在客户端重试后仍然失败：稍后再运行
  同一条命令重试即可。只有研究负责人明确同意后，才能加 `--accept-errors` 结束运行；结束后这些案例按 LLM 失败计分。
- 运行成功结束后，`manifest.json` 的 `status` 为 `finished`，之后**不能再运行**。

### 9.6 运行后的分析（不需要 LLM）

```bash
python prepare_beijing_data.py measure
python prepare_beijing_data.py survival-table --run-dir outputs/grid/test_run --measurement outputs/grid/measurement/test
```

### 9.7 第二阶段的报告

```
代码版本：<git rev-parse HEAD>
manifest：status、started_at、finished_at、resumed_at、unresolved_errors、accepted_unresolved_errors（若有）
served_models：<原样粘贴>
token 用量：e3/report.json 中各 runs 的 tokens 合计，与 manifest 的 estimate 对比
results.json：原样粘贴
生存表：survival-table 的完整输出
异常：中断次数、续跑次数、任何报错
```

`outputs/` 下的所有结果都留在服务器上，**不要提交，也不要上传**。运行结束后，提醒研究负责人轮换（作废）这次使用的
API 密钥，然后执行 `unset URBAN_LLM_API_KEY` 并关闭 tmux 会话。

