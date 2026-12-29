# 王者荣耀 KPL 去混杂 BP 决策与胜率归因系统

Node 22 环境。进入 web 目录后运行以下命令。

```sh
npm ci
npm test
npm run build
npm run preview
```

日常开发可用 `npm run dev`。生产包仅需将 dist 里的 index.html、assets 和 data 一起放在 GitHub Pages 发布目录根部。Vite 使用相对路径，支持仓库子路径。请通过 HTTP 访问，直接双击 HTML 可能触发本地文件读取限制。未使用外链图片、外部字体或后端接口。

## 数据更新

六个 JSON 由上级 Python 管线写入 web/data，构建时复制到 dist/data。若缺失、无法解析或模型标记为演示，整组切换到 25 名英雄、3 个赛季、2 个案例的示意数据。仅演示期间每 15 秒自动重试。首屏只请求六个 BP JSON。Ban 与残差、局内复盘按需加载另外三个本地 JSON，缺失时单独提示。原始数据来自 [KPL BP Dataset](https://github.com/Fire-Phoenixs/kpl-bp-dataset)，对外发布前请核对数据来源的 NOTICE。

案例 JSON 未携带前几局锁定记录。现有 10 场按 case_id 关联预生成的 src/data/caseLocks.ts。更新 Python 数据后可在 web 目录运行 `python3 sync_case_locks.py` 读取上级 reports/audit.csv 再构建。没有记录的非首局会提示手动补录，不影响六个 JSON 的独立加载。

## 解读

- 首屏选用年度总决赛 2026101102 第一局双方各四选的前缀。随机对局同样保留双方各四选。复盘回填停在失误手之前，使用原始赛前 Elo 差。一般模拟使用最近赛季末 Elo。实际 Elo 差按导出 elo_scale 归一化，再乘 beta_elo。纯 BP 开关只关闭 Elo，蓝方先验保留。瀑布图正负均从蓝方看，推荐增益则按决策方计算，单位为百分点。
- 推荐使用全部同主分路可用英雄，理由显示最大正向交互，缺失时显示单英雄强度。复盘页保留离线导出的历史候选池（训练期末 180 天），可能与实时排名不同。部分阵容预测未单独校准，不能解释为因果收益。
- 赛季 delta_p 字段实际为观察胜率减 50%。另设模型净效应视角，控制战队和选边后按中性基准计算 sigmoid(w) − 0.5，单个全局模型不代表每季重新拟合。汇总按出场次数重新计算胜率。图中仅纳入有出场的英雄，以当前分路平均热度和零变化分区，Ban 高低按平均 Ban 率筛选。
- 图谱来自训练窗的平滑统计，n 小于 15 可隐藏。分路色由界面统一映射，不依赖外部头像。
