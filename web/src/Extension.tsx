import { useEffect, useState } from "react";
import {
  Chart,
  HeroBadge,
  axis,
  tip,
  useData,
  pct,
  signed,
  escapeText,
} from "./ui";
type CI = [number, number];
type Score = {
  n: number;
  logloss: number;
  brier: number;
  delta_ll: number;
  delta_ll_ci: CI;
  delta_brier: number;
  prior: number;
};
type Team = {
  team: string;
  team_id: string;
  season: string;
  bp: number;
  shrunk: number;
  n: number;
  ci: CI;
  bp_ci: CI;
};
type Pick = {
  id: string;
  gain: number;
  value: number;
  affinity: number;
  n: number;
  picks: number;
};
type Ban = {
  opponent: string;
  date: string;
  ban_team: string;
  game: number;
  phase: number;
  actual: string;
  step: number;
  prior: string[];
  M1: Pick[];
  M2a: Pick[];
};
type Curve = { n: number; wr: number | null; ci: CI | null };
type S1 = {
  review?: {
    simultaneous_ci: CI;
    nested: Score;
    gate_vs_m1: Score;
    ban_hit: Record<string, { n: number; hits: number; rate: number; ci: CI }>;
  };
  calibration_gate_summary: { overall: Record<string, Score> };
  side_prior_summary: {
    windows: { scores: Record<string, Score>; actual: number }[];
    overall: Record<string, Score>;
  };
  team_residuals: Team[];
  ban_examples: Ban[];
  duration_curves: {
    groups: Record<string, Curve[]>;
    tags: Record<string, string[]>;
  };
};
type Event = {
  match_id: string;
  action: string;
  wpa: number;
  t: number;
  end: number;
  gold: number;
  side: string;
};
type WP = {
  meta: { games: number; series: number; nodes: number; is_demo: boolean };
  gamma_decay: { minute: number; gamma: number; ci: CI }[];
  model_eval_by_bucket: {
    bucket: string;
    games: number;
    n: number;
    fused: Score;
    state: Score;
    M1: Score;
    low_sample: boolean;
  }[];
  wpa_events: Event[];
  decision_stratified_table: {
    action: string;
    bucket: string;
    alive: number;
    n: number;
    low_sample: boolean;
    wpa: { mean: number; ci: CI };
    gold_after: { n: number; mean?: number };
  }[];
};
type Frame = {
  t_sec: number;
  blue_gold: number;
  red_gold: number;
  blue_towers: number;
  red_towers: number;
  blue_dragons: number;
  red_dragons: number;
  prob: number;
};
type Replay = {
  cases: { id: string; blue: string; red: string; frames: Frame[] }[];
};
const ci = (x: CI, m = 1) =>
  x.map((v) => (v * m).toFixed(m === 1 ? 5 : 2)).join(" ~ ");
const pp = (v: number) => signed(100 * v) + " pp";
const actions: Record<string, string> = {
  contest_dragon: "接团争龙",
  trade_tower: "放龙换塔",
  concede_reset: "放龙止损",
  force_baron_push: "强开逼团",
};
const grid = { left: 50, right: 28, top: 38, bottom: 36 };
const chart = {
  grid,
  tooltip: { ...tip, trigger: "axis" },
  yAxis: { ...axis, type: "value" },
};
async function get<T>(name: string): Promise<T> {
  const r = await fetch("./data/" + name + ".json", { cache: "no-store" });
  if (!r.ok) throw Error(name);
  return r.json();
}
export function Extension({ ingame }: { ingame: boolean }) {
  const { data } = useData();
  const [a, A] = useState<S1>(),
    [b, B] = useState<[WP, Replay]>(),
    [err, E] = useState(false);
  useEffect(() => {
    if (ingame)
      Promise.all([get<WP>("ingame_wpa"), get<Replay>("replay_timeline")])
        .then(B)
        .catch(() => E(true));
    else
      get<S1>("ban_and_residual")
        .then(A)
        .catch(() => E(true));
  }, [ingame]);
  if (data.model_weights.meta.is_demo || err)
    return (
      <div className="card p-6">扩展数据尚未就绪。此处不使用模拟结果。</div>
    );
  return (
    <div className="labs">
      {a ? (
        <Diagnostics a={a} />
      ) : b ? (
        <Ingame wp={b[0]} replay={b[1]} />
      ) : (
        "读取中…"
      )}
    </div>
  );
}
function Diagnostics({ a }: { a: S1 }) {
  const { by, data } = useData();
  const [season, S] = useState("all"),
    [opp, O] = useState(a.ban_examples[0].opponent),
    [idx, I] = useState(0),
    [model, M] = useState<"M1" | "M2a">("M1"),
    [group, G] = useState("前期");
  const review = a.review,
    hit =
      review?.ban_hit[
        model +
          "/" +
          a.ban_examples.filter((x) => x.opponent === opp)[idx].phase
      ];
  const teams = a.team_residuals.filter((t) => t.season === season);
  const bans = a.ban_examples.filter((x) => x.opponent === opp),
    b = bans[idx];
  const gate = a.calibration_gate_summary.overall.n200,
    side = a.side_prior_summary,
    win = side.windows.at(-1)!,
    curve = a.duration_curves.groups[group];
  return (
    <>
      <section className="card">
        <h2>校准门槛 · n ≥ 200</h2>
        <strong>{gate.logloss.toFixed(6)}</strong> 合并 Log-Loss · n={gate.n}
        <p>
          相对 M2a ΔLL {signed(gate.delta_ll, 6)}，95% [{ci(gate.delta_ll_ci)}
          ]。跳过首窗，暂不替换线上模型。
          {review && (
            <>
              相对 M1 的 ΔLL {signed(review.gate_vs_m1.delta_ll, 6)}，95% [
              {ci(review.gate_vs_m1.delta_ll_ci)}]。
            </>
          )}
        </p>
      </section>
      <section className="card">
        <h2>年度总决赛 · 蓝方先验</h2>
        <strong>
          {pct(win.scores[365].prior, 2)} → {pct(win.scores[30].prior, 2)}
        </strong>{" "}
        实测 {pct(win.actual, 2)} · n={win.scores[30].n}
        <p>
          M1 截距按赛事冻结，365 → 30 天。四窗 ΔLL{" "}
          {signed(side.overall[30].delta_ll, 6)}，
          {review ? "多重比较后 95%" : "单档 95%"} [
          {ci(review?.simultaneous_ci ?? side.overall[30].delta_ll_ci)}]。
          {review && (
            <>
              嵌套选档 Log-Loss {review.nested.logloss.toFixed(6)}，n=
              {review.nested.n}。
            </>
          )}
        </p>
      </section>
      <section className="card lg:row-span-2">
        <h2>阵容增量 × 执行残差</h2>
        <select value={season} onChange={(e) => S(e.target.value)}>
          <option value="all">全部 OOF 赛事</option>
          {data.meta_by_season.seasons
            .filter((s) =>
              a.team_residuals.some((t) => t.season === s.season_id),
            )
            .map((s) => (
              <option key={s.season_id} value={s.season_id}>
                {s.label}
              </option>
            ))}
        </select>
        <p>
          横轴为 M1 阵容增量，纵轴为收缩残差，单位
          pp。右上双强，左下双弱，左上执行占优，右下阵容占优。
        </p>
        <Chart
          height={400}
          option={{
            grid,
            tooltip: {
              ...tip,
              formatter: ({ dataIndex: i }: { dataIndex: number }) => {
                const t = teams[i];
                return (
                  escapeText(t.team) +
                  " · n=" +
                  t.n +
                  "<br>BP " +
                  pp(t.bp) +
                  " [" +
                  ci(t.bp_ci, 100) +
                  "]<br>残差 " +
                  pp(t.shrunk) +
                  " [" +
                  ci(t.ci, 100) +
                  "]"
                );
              },
            },
            xAxis: { ...axis, type: "value" },
            yAxis: { ...axis, type: "value" },
            series: [
              {
                type: "scatter",
                label: {
                  show: true,
                  position: "top",
                  formatter: "{b}",
                  color: "#879bbb",
                },
                labelLayout: { hideOverlap: true },
                markLine: {
                  silent: true,
                  symbol: "none",
                  label: { show: false },
                  data: [{ xAxis: 0 }, { yAxis: 0 }],
                },
                data: teams.map((t) => ({
                  name: t.team,
                  value: [100 * t.bp, 100 * t.shrunk],
                  symbolSize: 8 + Math.sqrt(t.n),
                  itemStyle: {
                    color:
                      t.n < 10
                        ? "#8795a8"
                        : t.shrunk > 0
                          ? "#10b981"
                          : "#f59e0b",
                  },
                })),
              },
            ],
          }}
        />
        <p>
          系列赛 Bootstrap 95% 区间 · 收缩 25
          局。残差也包含版本、选手状态和模型误差。
        </p>
        <div className="overflow-auto max-h-64">
          <table>
            <thead>
              <tr>
                <th>战队</th>
                <th>n</th>
                <th>阵容</th>
                <th>残差</th>
                <th>95% 区间 (pp)</th>
              </tr>
            </thead>
            <tbody>
              {teams
                .slice()
                .sort((a, b) => b.shrunk - a.shrunk)
                .map((t) => (
                  <tr key={t.team_id} className={t.n < 10 ? "weak" : ""}>
                    <td>{t.team}</td>
                    <td>{t.n}</td>
                    <td>{pp(t.bp)}</td>
                    <td>{pp(t.shrunk)}</td>
                    <td>{ci(t.ci, 100)}</td>
                  </tr>
                ))}
            </tbody>
          </table>
        </div>
      </section>
      <section className="card">
        <h2>历史 Ban 位 · 对手下一手威胁</h2>
        <select
          aria-label="对手"
          value={opp}
          onChange={(e) => {
            O(e.target.value);
            I(0);
          }}
        >
          {[...new Set(a.ban_examples.map((x) => x.opponent))].map((t) => (
            <option key={t}>{t}</option>
          ))}
        </select>
        <select
          aria-label="局势"
          value={idx}
          onChange={(e) => I(+e.target.value)}
        >
          {bans.map((x, i) => (
            <option key={i} value={i}>
              {x.date} · {x.ban_team} G{x.game} · 第{x.phase}轮
            </option>
          ))}
        </select>
        <select value={model} onChange={() => M(model === "M1" ? "M2a" : "M1")}>
          <option>M1</option>
          <option>M2a</option>
        </select>
        <p>
          第 {b.step} 手实禁 {by[b.actual].name} · 此前选禁{" "}
          {b.prior.map((h) => by[h].name).join("、") || "无"}
        </p>
        {b[model].map((x) => (
          <div key={x.id} className="flex items-center gap-2 my-2 flex-wrap">
            <HeroBadge id={x.id} size={32} />
            <b>{by[x.id].name}</b>
            <small>
              {pp(x.gain)} × 偏好 {pct(x.affinity)}（{x.picks}/{x.n}）
            </small>
            <b className="ml-auto text-emerald-500">{pp(x.value)}</b>
          </div>
        ))}
        <p>
          {hit && (
            <>
              同轮实际 Ban 进入 {model} Top-3 的比例为 {hit.hits}/{hit.n}（
              {pct(hit.rate, 2)}），95% [{ci(hit.ci, 100)}]%。
            </>
          )}
          训练窗末 90 天 · 偏好向联赛均值收缩。分值仅供排序，未模拟后续抢选。
        </p>
      </section>
      <section className="card">
        <h2>阵容发力期与局长 · 描述胜率</h2>
        {curve ? (
          <>
            <select value={group} onChange={(e) => G(e.target.value)}>
              {Object.keys(a.duration_curves.groups)
                .sort()
                .map((k) => (
                  <option key={k}>{k}</option>
                ))}
            </select>
            <p>
              {a.duration_curves.tags[group]?.join("、") || "单英雄"} ·
              分期按预设标签计数，时长为赛后变量。
            </p>
            <Chart
              height={200}
              option={{
                ...chart,
                tooltip: {
                  ...tip,
                  formatter: ({ dataIndex: i }: { dataIndex: number }) => {
                    const c = curve[i];
                    return c.ci
                      ? "n=" + c.n + " · Wilson 95% [" + ci(c.ci, 100) + "]%"
                      : "无样本";
                  },
                },
                xAxis: {
                  ...axis,
                  type: "category",
                  data: ["<12", "12–16", "16–20", "20+ 分"],
                },
                series: [
                  {
                    type: "line",
                    label: { show: true, formatter: "{c}%" },
                    data: curve.map((x) => ({
                      value: x.wr === null ? null : +(100 * x.wr).toFixed(1),
                      itemStyle: { color: x.n < 10 ? "#8897a9" : "#3b82f6" },
                    })),
                  },
                ],
              }}
            />
            <div className="flex justify-around">
              {curve.map((x, i) => (
                <small key={i} className={x.n < 10 ? "weak" : ""}>
                  n={x.n}
                </small>
              ))}
            </div>
          </>
        ) : (
          "无时长数据"
        )}
      </section>
    </>
  );
}
function Ingame({ wp, replay }: { wp: WP; replay: Replay }) {
  const { meta: m, gamma_decay: g, decision_stratified_table: rows } = wp;
  const [idx, I] = useState(0),
    [pos, P] = useState(0);
  const c = replay.cases[idx],
    f = c?.frames[pos];
  const decision = wp.wpa_events.find(
    (e) => e.match_id === c?.id && f.t_sec >= e.t && f.t_sec <= e.end,
  );
  function timeline(gold: boolean) {
    const points = c.frames;
    const series = {
      type: "line",
      showSymbol: false,
      markLine: {
        symbol: "none",
        label: { show: false },
        data: [{ xAxis: f.t_sec }],
      },
      data: points.map((x) => [
        x.t_sec,
        gold ? x.blue_gold - x.red_gold : 100 * x.prob,
      ]),
    };
    return (
      <Chart
        height={225}
        option={{
          ...chart,
          animation: false,
          xAxis: { ...axis, type: "value", name: "秒" },
          series: gold
            ? [
                series,
                ...(["towers", "dragons"] as const).map((k, j) => ({
                  type: "scatter",
                  name: j ? "控龙" : "推塔",
                  symbol: j ? "triangle" : "diamond",
                  symbolSize: 13,
                  data: points
                    .filter(
                      (p, i) =>
                        i &&
                        p[`blue_${k}`] + p[`red_${k}`] >
                          points[i - 1][`blue_${k}`] +
                            points[i - 1][`red_${k}`],
                    )
                    .map((x) => [x.t_sec, x.blue_gold - x.red_gold]),
                })),
              ]
            : [series],
        }}
      />
    );
  }
  return (
    <>
      <section className="card lg:col-span-2">
        <h2>局内决策 · {m.is_demo ? "等待人工复核" : "系列赛分组验证"}</h2>
        <strong>{m.games} 局</strong> {m.series} 个系列赛 · {m.nodes} 个有效节点
        {m.is_demo ? (
          <>
            <h3 className="mt-4 font-semibold">Beta · 采集框架预览</h3>
            <p>
              复盘问题：经济落后时，接团争龙、放龙换塔和放龙止损，哪种选择后局势变化更大？
            </p>
            <p>
              流程验证模式 · 至少 20 局、5
              个系列赛且覆盖双方胜局才展示模型。建议先标 10 局，再扩至 60–80
              局。
            </p>
            <div className="grid sm:grid-cols-3 gap-4 mt-4">
              {[
                "01　赛前 · 以独立预测的 M1 胜率为起点",
                "02　局中 · 复核 0 / 4 / 10 / 15 / 20 分钟的经济与资源",
                "03　复盘 · 按经济和存活差分层，比较行动方胜率变化与两分钟经济差变化",
              ].map((t) => (
                <b className="p-4 rounded-lg bg-slate-500/10" key={t}>
                  {t}
                </b>
              ))}
            </div>
          </>
        ) : (
          <p>
            Δ 相对赛前 M1，负数表示损失下降。决策 WPA
            从行动方视角计算，视野、技能冷却等混杂未控制。
          </p>
        )}
      </section>
      {!m.is_demo && (
        <>
          <section className="card">
            <h2>赛前先验权重 γ(t)</h2>
            <p>约束单调衰减 · 分钟 / 系列赛重采样 95% 区间</p>
            <Chart
              option={{
                ...chart,
                xAxis: {
                  ...axis,
                  type: "category",
                  data: g.map((x) => x.minute),
                },
                series: ["下界", "估计", "上界"].map((name, i) => ({
                  name,
                  type: "line",
                  showSymbol: false,
                  lineStyle: { type: i === 1 ? "solid" : "dashed" },
                  data: g.map((x) => (i === 1 ? x.gamma : x.ci[i / 2])),
                })),
              }}
            />
          </section>
          <section className="card overflow-auto">
            <h2>时间桶 · Δ Log-Loss / Δ Brier</h2>
            <table>
              <thead>
                <tr>
                  <th>分钟</th>
                  <th>局 / 节点</th>
                  <th>即时状态</th>
                  <th>融合</th>
                </tr>
              </thead>
              <tbody>
                {wp.model_eval_by_bucket.map((x) => (
                  <tr className={x.low_sample ? "weak" : ""} key={x.bucket}>
                    <td>{x.bucket}</td>
                    <td>
                      {x.games} / {x.n}
                    </td>
                    {[x.state, x.fused].map((s, i) => (
                      <td key={i} title={"ΔLL 95% " + ci(s.delta_ll_ci)}>
                        {signed(s.delta_ll, 4)} / {signed(s.delta_brier, 4)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
            <p>灰色为不足 10 局。悬停查看 ΔLL 区间。</p>
          </section>
          <section className="card">
            <h2>决策前经济差 × WPA (pp)</h2>
            <Chart
              option={{
                ...chart,
                tooltip: tip,
                xAxis: { ...axis, type: "value" },
                series: Object.entries(actions).map(([k, name]) => ({
                  type: "scatter",
                  name,
                  data: wp.wpa_events
                    .filter((x) => x.action === k)
                    .map((x) => [x.gold, x.wpa * 100]),
                })),
              }}
            />
          </section>
          <section className="card overflow-auto max-h-96">
            <h2>经济 / 存活人数差 · WPA 均值</h2>
            <p>
              灰色为 n &lt; 10，仅供参考。悬停查看 95% 区间和两分钟经济变化。
            </p>
            {rows.length ? (
              <Chart
                height={Math.max(240, rows.length * 39)}
                option={{
                  grid: { left: 205, right: 80, top: 15, bottom: 30 },
                  tooltip: {
                    ...tip,
                    formatter: ({ dataIndex: i }: { dataIndex: number }) => {
                      const x = rows[i];
                      return (
                        "95% [" +
                        ci(x.wpa.ci, 100) +
                        "] pp<br>Δ金币 " +
                        (x.gold_after.mean?.toFixed(0) ?? "—") +
                        " · n=" +
                        x.gold_after.n
                      );
                    },
                  },
                  xAxis: { ...axis, type: "value" },
                  yAxis: {
                    type: "category",
                    data: rows.map(
                      (x) =>
                        x.bucket +
                        " / " +
                        signed(x.alive, 0) +
                        " " +
                        actions[x.action] +
                        " n=" +
                        x.n,
                    ),
                  },
                  series: [
                    {
                      type: "bar",
                      label: { show: true, position: "right" },
                      data: rows.map((x) => ({
                        value: +(x.wpa.mean * 100).toFixed(2),
                        itemStyle: {
                          color: x.low_sample ? "#8591a5" : "#10b981",
                        },
                      })),
                    },
                  ],
                }}
              />
            ) : (
              "暂无成对决策"
            )}
          </section>
        </>
      )}
      <section className="card lg:col-span-2">
        <h2>HUD 回放 · 演示原型</h2>
        <p className="weak">
          已复核 {replay.cases.length} 场 · 目标 1–2 场 · 仅供案例展示，OCR
          数据不参与训练。
        </p>
        {c && f && (
          <>
            <select
              value={idx}
              onChange={(e) => {
                I(+e.target.value);
                P(0);
              }}
            >
              {replay.cases.map((x, i) => (
                <option value={i} key={x.id}>
                  {x.blue} vs {x.red} · {x.id}
                </option>
              ))}
            </select>
            <p>蓝方经济差 · 菱形推塔 / 三角控龙</p>
            {timeline(true)}
            <p>蓝方动态胜率 (%)</p>
            {timeline(false)}
            <input
              type="range"
              aria-label="回放时间"
              className="w-full"
              min={0}
              max={c.frames.length - 1}
              value={pos}
              onChange={(e) => P(+e.target.value)}
            />
            <b>
              {f.t_sec} 秒 · 经济差 {f.blue_gold - f.red_gold} · 推塔{" "}
              {f.blue_towers}/{f.red_towers} · 控龙 {f.blue_dragons}/
              {f.red_dragons} · 蓝方 {pct(f.prob)}
            </b>
            {decision && (
              <p>
                {decision.side === "blue" ? "蓝" : "红"}方 ·{" "}
                {actions[decision.action]} · OOF WPA {pp(decision.wpa)}
              </p>
            )}
          </>
        )}
      </section>
    </>
  );
}
