# hok-bp-analytics

macOS CPU 离线管线，实测 Python 3.13。数据源为 [Fire-Phoenixs/kpl-bp-dataset](https://github.com/Fire-Phoenixs/kpl-bp-dataset/tree/814e124b58b468b1d3839ba2df86d4b358914860)，非官方整理，数据截至 2026-10-22。使用原始数据请参阅源仓库 NOTICE、LICENSE。项目目录已有本地数据，精简包未含原始仓库。

## 运行

在项目根目录执行，安装和首次下载需要网络。以后可离线重跑。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
test -f data/raw/kpl-bp-dataset/data/battles.jsonl || sh download.sh
pytest tests/test_no_leakage.py
python run_pipeline.py --smoke-test
python run_pipeline.py
pytest tests/test_exports.py
```

快速模式只对最近五项赛事重算 Elo 和建模，结果在 reports/smoke，正式结果在 web/data 和 reports。读入时均审计全量数据。可选安装 lightgbm，缺失或动态库不可用则跳过 M2b。未安装时不会生成其分数。

## 可复核口径

- reports/schema.json 含表头、缺失计数和样例。读取 matches.csv 的系列赛日期、battles.jsonl 的嵌套 draft、players.jsonl 的分路及选手、heroes.json 的 ID 字典。draft-actions.csv 用于审计，不叠加计数。英雄名按 hid 统一，队名按 team_id 合并。部分历史队名、技能标签和缺少记录的默认分路为人工初始配置。CSV 多值以 | 分隔，已有文件优先。案例分路取最后验证窗之前最常用位置，次分路占比至少 15%。角色不进入 M0 至 M3 的主模型特征，M2b 仅使用静态机制标签、Elo 和历史平滑统计。
- 原始队名可能固定在系列赛一侧。按选手过去十场系列赛中最近一次仅涉及两支当前队伍之一的记录投票，蓝红归属净票绝对值不足 3 则放弃。只用更早日期，当前局选手身份视为赛前已知，来源为赛后名单，临时替补和重名可能误配。只调换队伍信息，保留 camp 和胜方。reports/series_check.csv 对账只作诊断。两场不符均在 2019 年且不入模。
- reports/audit.csv 逐局记录筛选、先前锁定、阵营投票和赛前 Elo。仅纳入两种主要顺序（8 或 10 Ban、10 Pick）。Bo7 第七局镜像或非常规顺序视为盲选。原始数据无明确弃权标志，胜方缺失、时长不足 300 秒或阶段注明弃权仅标作疑似。Bo3/5/7/9 假设本队跨局锁定，按战队 ID 跟踪，不锁对手。前局异常的系列赛后续局不用于案例。赛制差异可能导致误筛。
- 日期只有天。按日先读取所有赛前评分，再累计常规小局的 K=24 更新。每个新 league_id 开始时将所有 Elo 偏差乘以 0.78，基准 1500。latest_elo 为最后参赛季末快照。验证日可用更早验证日已揭晓的赛果更新 Elo，模型参数和经验统计固定。赛季汇总、战队时间线用于事后描述。
- 扩展窗按赛事验证。2025 挑战者杯 143 局预热 Platt，后续四窗共 1441 局共同评估。校准只使用更早窗口的 M2a OOF logits。详见 reports/oof.csv、metrics.csv 和 calibration.csv。最终模型用 2020-03-18 至 2026-09-12 共 9504 局训练，保留最近 158 局回放。模型 eval 汇总四窗，蓝方基线为这些窗口实际胜率。
- M0/M1/M2a 采用 365 天半衰期、带权损失求和，英雄参数 L2=22，截距和 Elo 系数不惩罚。Elo 项为 beta_elo × elo_diff / elo_scale。M2a 秩 6，跨队矩阵 PQᵀ − QPᵀ。首次 L2=40 时交互向量接近零，保留 metrics_l2_40.csv。调整时已查看验证表现，结果为探索性时序比较，无独立调参后测试集。整体 M1 最佳，按需求导出 M2a。
- 配对统计只拟合最终训练窗，双向样本总体胜率作先验，等价于 (wins+10)/(games+20)。model_lift 是单项交互在中性 logit 处的概率变化。每类最多十条。赛季 match_count 按小局计，delta_p 为原始胜率减 0.5，ban_win_divergence 为禁用率减原始胜率，未上场时两项为 null。
- 最近赛事按系列赛各取最大正差，再取前十。以当手前缀计分，剔除当手实际英雄、此前已禁选及本队跨局锁定，候选须在训练期末 180 天内上场。未来手不参与筛选。phase 为连续动作段号，pure_bp_delta 是蓝方概率相邻差，Ban 不直接改变分数。摘要概率从决策方看，gain_pp 为百分点，第一项即 Draft Blunder Gap。只评估候选至少三名且实际英雄也在近期池内的手。模型用完整阵容训练，前缀概率未单独校准，未模拟对方后续反应、版本禁用和选手熟练度。差值是模型估计，不能解释成真实因果收益。
