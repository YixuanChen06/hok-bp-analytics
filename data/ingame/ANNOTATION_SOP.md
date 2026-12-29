# 局内节点采集与复核

## 第一批 10 局

先运行 `python -m src.ingame.check_pilot`，对齐原始小局、赛果、时长和 36 个锚点。[终局核对表](pilot_end_reference.csv)中的 end_* 仅用于复核金币单位和累计计数。严禁将终局数字回填到中途节点。raw_team_order_matches 为 False 的 5 局须优先对照转播阵营与选手，确认前保持 is_verified=0。

1. 在 [试标工作表](pilot_10.csv) 的副本填写。已从 2026 夏季赛季后赛的 10 个不同系列赛各取一局，36 个固定时点，局内栏全部留空。勿直接改试标文件，重跑 Sprint 1 会重建它。[空模板](ingame_milestones_template.csv) 只含表头，便于程序读取。
2. 对照 [小局索引](games.csv) 核验日期、赛事、蓝红队、局号、胜负和时长。按文本导入 ID。这里的 match_id 对应原表 battle_id，series_id 对应原表 match_id。仅纳入有独立 M1 窗外预测的 1,441 局。转播左右与游戏阵营不一致时按游戏阵营填写。若来源矛盾，先排除待核实。
3. 按**局内时钟**填写 t_sec，按小局和时间升序排列。填 0、240、600、900、1200 秒，对应 start、snapshot_4m、snapshot_10m、snapshot_15m、snapshot_20m。只记录比赛结束前的节点。另可记录 first_blood、first_tower、tyrant、overlord、storm_dragon、high_ground、end。终局行不进模型。
4. blue_ 和 red_ 均需填整数。gold 为金币总量，kills 为累计击杀，towers 为已推敌塔数 0–9，alive 为存活人数 0–5，dragons 为累计控龙数。看不清时回看，不用零代替未知。outcome_y_blue 取自索引，蓝胜为 1。
5. 资源决策出现前记录 pre_decision，优先在恰好 120 秒后记 post_decision。若选择 60–119 秒记录结果，两分钟经济变化仅在另有恰好 +120 秒的真实节点时计算，否则缺失。两行沿用同一局内唯一 decision_id、行动方 decision_side（blue/red）与 decision_action。行动方为做出应对的一方。接团争龙填 contest_dragon，放龙换塔填 trade_tower，放龙止损填 concede_reset，强开逼团填 force_baron_push。按行动定义分类，勿按是否成功倒推。其他节点三列留空。
6. 逐行二次回看经济单位、阵营、资源计数、阵亡人数和时间，复核后将 is_verified 从 0 改为 1。仅把字段齐全的记录另存为 UTF-8 的 ingame_milestones.csv，草稿中的空白行不要复制。首批核验后补足夏季赛季后赛及年度总决赛 60–80 局，尽量整系列采集。现有年度总决赛数据截止突围赛，不含年度总决赛冠军战。

在项目根目录运行

```sh
python -m src.ingame.validate_milestones
python -m src.ingame.dynamic_wp
python -m src.ingame.build_replay_json
npm --prefix web run build
```

有效小局需有经核实的 start 及至少一个非终局后续节点。至少 20 局、5 个系列赛、两种赛果才计算分组交叉验证。未达标时输出空表，避免将测试数据当成证据。模型中经济、推塔、龙、存活差分别除以 3000、3、2、2。0 分钟强制复用 M1，γ 在 0–20 分钟线性过渡到拟合的 [0,1] 终值，再保持不变。单调性是先验约束。WPA 采用 OOF 概率，红方取反，经济变化也按行动方对齐。分层以决策事件为单位，95% 区间按系列赛重采样。有效事件至少 80 且存在多种行动时，另以金币差、存活差和时间拟合多分类倾向概率，下限 0.05。IPW 区间使用固定权重，不能消除视野与技能冷却等混杂。

## 本地 HUD 原型

待 60–80 局采集并拟合完成后，优先选取 1–2 场画质清晰、关键决策已标注的回放。

每份视频只截一小局，使用获准处理的本地文件。运行以下示例时将视频名和时间换成实际值。ROI 配置为相对坐标 [左, 上, 右, 下]，初值仅用于找框。先预览，再按版式修正。左右阵营交换时加 --mirror。预览模式无需 OCR 引擎。

```sh
python -m pip install opencv-python-headless
python -m src.ingame.extract_hud_ocr game.mp4 1222656528_5_1787826916 --blue 上海EDG.M --red 杭州LGD.NBW --at 90 --save-preview
python -m pip install rapidocr-onnxruntime
python -m src.ingame.extract_hud_ocr game.mp4 1222656528_5_1787826916 --blue 上海EDG.M --red 杭州LGD.NBW --at 90 --skip-sec 10 --engine rapidocr
```

也可安装 easyocr 并改用 --engine easyocr。输出在 replays/。保留原始 *_ocr_raw.csv，复制为同 ID 的 *_reviewed.csv。删除回放、切镜和无 HUD 误识别，逐行核实 outlier 与 issues，修正读数，人工补齐双方存活及不可见龙数。确认后 outlier 和 needs_review 均置 false。脚本不自动插值。再次运行 build_replay_json 和前端构建。曲线使用全量已标节点拟合的展示系数，决策标记来自同 ID 的窗外估计，两者可能有差异。视频、截图与快审文件均不入库。
