# 发布与展示

已配置 [.github/workflows/deploy.yml](../.github/workflows/deploy.yml)。本地工作目录没有绑定远程仓库，未执行推送、开通 Pages 或公网验收。

1. 在获准发布的仓库中保留项目目录结构，工作流放在仓库根目录的 .github/workflows 下。检查上游数据使用范围。提交 web/package-lock.json、web/data 下九份 JSON、前端源码和工作流，不提交 node_modules 或原始数据仓库。
2. 在 Settings → Pages → Build and deployment 的 Source 选择 GitHub Actions。向 main 推送 web 或工作流变更，或手动触发。构建使用 Node 22、npm ci、Vitest 和 Vite，逐一检查九份静态文件并拒绝演示权重。
3. 部署后打开 Actions 返回的真实网址。切换至 Ban 与残差、局内复盘后，在 Network 中确认九份 JSON 都返回 200、顶部显示真实数据。局内节点未达标时该页单独提示等待复核。试载入 2026-10-16 北京 WB 对南通 Hero 久竞 G3，检查 M2a 模式第 17 手前红方 51.9%，选女娲后为 59.7%。确认后再将地址加入简历与 README。

[主图](dashboard.png) 和 [夏季赛筛选](meta-summer.png) 为 1440 × 900 的浏览器实拍。[15 秒 GIF](demo.gif) 由实测画面按分镜拼接并加框指示，依次展示 Elo 切换、女娲填槽和夏季赛筛选。模拟器增量参照当前空槽，复盘增量参照实际选手选择。看板的高 Ban 筛选以平均 Ban 率为界，专项报告另有至少 30 局的门槛。
