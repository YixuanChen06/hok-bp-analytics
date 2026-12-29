import { useState } from "react";
import {
  ArrowUpDown,
  ChartScatter,
  History,
  MoveRight,
  Network,
  TrendingUp,
  ArrowRight,
  Filter,
} from "lucide-react";
import {
  Chart,
  HeroBadge,
  SearchBar,
  RoleSelect,
  axis,
  tip,
  pct,
  signed,
  useData,
  roles,
  team,
  escapeText,
} from "./ui";
import type { Role, Case, Pairs, Stat, Season } from "./types/schema";
function aggregate(seasons: Season[]) {
  const n = seasons.reduce((a, x) => a + x.match_count, 0),
    pool: Record<string, Stat> = {};
  for (const season of seasons)
    for (const row of season.heroes) {
      const r = (pool[row.id] ??= {
        ...row,
        games: 0,
        wins: 0,
        picks: 0,
        bans: 0,
      });
      r.games += row.games;
      r.wins += row.wins;
      r.picks += row.picks;
      r.bans += row.bans;
    }
  return Object.values(pool).map((x) => ({
    ...x,
    pick_rate: x.picks / n,
    ban_rate: x.bans / n,
    raw_win_rate: x.games ? x.wins / x.games : null,
    delta_p: x.games ? x.wins / x.games - 0.5 : null,
  }));
}
const cols = {
  heat: "BP 热度",
  games: "出场数",
  ban_rate: "Ban 率",
  pick_rate: "Pick 率",
  raw_win_rate: "原始胜率",
  delta: "净变化",
};
type Sort = keyof typeof cols;
export function Meta() {
  const { data, by } = useData(),
    seasons = data.meta_by_season.seasons;
  const [i, I] = useState(seasons.length - 1),
    [role, R] = useState<Role | "">(""),
    [mode, M] = useState(0),
    [sort, S] = useState<Sort>("heat"),
    [desc, D] = useState(true),
    [adjusted, A] = useState(false);
  const all = i === seasons.length,
    season = seasons[i],
    rows = all ? aggregate(seasons) : season.heroes;
  const options = rows
    .filter((x) => x.games && (!role || by[x.id].primary_role === role))
    .map((x) => ({
      ...x,
      heat: x.ban_rate + x.pick_rate,
      delta: adjusted
        ? 1 / (1 + Math.exp(-data.model_weights.params.hero_w[x.id])) - 0.5
        : x.delta_p!,
    }));
  const mean = (key: "heat" | "ban_rate") =>
    options.reduce((s, x) => s + x[key], 0) / (options.length || 1);
  const mid = mean("heat"),
    threshold = mean("ban_rate");
  const items = options
    .filter((x) =>
      mode === 1
        ? x.ban_rate >= threshold && x.delta < 0
        : mode === 2
          ? x.ban_rate < threshold && x.delta > 0
          : true,
    )
    .sort((x, y) => (x[sort]! - y[sort]!) * (desc ? -1 : 1));
  const max = Math.max(...options.map((x) => x.games), 1);
  const zones = ["隐藏黑马", "版本答案", "弱势冷门", "恐慌陷阱"];
  const colors = ["#3B82F6", "#10B981", "#8a98b1", "#F59E0B"];
  return (
    <>
      <div className="toolbar">
        <h1>版本生态四象限</h1>
        <div className="seg">
          <button className={!adjusted ? "on" : ""} onClick={() => A(false)}>
            赛季 Δp
          </button>
          <button className={adjusted ? "on" : ""} onClick={() => A(true)}>
            去混杂 · 模型净效应
          </button>
        </div>
      </div>
      <section className="card content">
        <div className="flex flex-wrap gap-4 items-center">
          <h2>
            <ChartScatter />
            {all ? "全部赛季汇总" : season.label}
          </h2>
          <input
            aria-label="赛季滑块"
            type="range"
            min={0}
            max={seasons.length}
            value={i}
            className="grow"
            onChange={(e) => I(+e.target.value)}
          />
          <button className="btn" onClick={() => I(seasons.length)}>
            全部赛季
          </button>
          <RoleSelect value={role} set={R} />
        </div>
        <div className="flex gap-2 flex-wrap my-4">
          {["全部英雄", "只看高 Ban 低胜陷阱", "只看低 Ban 高胜黑马"].map(
            (t, j) => (
              <button
                className={"btn " + (mode === j ? "on" : "")}
                key={j}
                onClick={() => M(j)}
              >
                {t}
              </button>
            ),
          )}
        </div>
        <p>
          {adjusted
            ? "固定 M2a 单英雄效应 σ(wᵢ) − 50%，控制 Elo 后在中性基准计算。赛季切换仅改变热度与样本。"
            : "赛季 Δp = 原始胜率 − 50%，未校正战队实力。"}
          　虚线为平均 BP 热度与零增益，Ban 筛选阈值 {pct(threshold)}
          ，气泡面积随出场数增加。
        </p>
        <Chart
          height={385}
          option={{
            grid: { top: 42, bottom: 54, right: 25, left: 60 },
            tooltip: {
              ...tip,
              formatter: ({ dataIndex: j }: { dataIndex: number }) => {
                const x = items[j];
                return (
                  escapeText(by[x.id].name) +
                  " · " +
                  x.games +
                  " 局<br>热度 " +
                  pct(x.heat) +
                  "<br>净变化 " +
                  signed(x.delta * 100) +
                  " pp"
                );
              },
            },
            xAxis: {
              ...axis,
              type: "value",
              name: "Ban + Pick 热度",
              nameLocation: "middle",
              nameGap: 30,
              min: 0,
              max: Math.max(0.2, ...options.map((x) => x.heat)) * 1.04,
              axisLabel: { formatter: (v: number) => pct(v, 0) },
            },
            yAxis: {
              ...axis,
              type: "value",
              name: adjusted ? "模型净效应 (pp)" : "Δp (pp)",
              min: (x: { min: number }) =>
                Math.floor(Math.min(-2, x.min * 1.15)),
              max: (x: { max: number }) => Math.ceil(Math.max(2, x.max * 1.15)),
            },
            series: [
              {
                type: "scatter",
                labelLayout: { hideOverlap: true },
                data: items.map((x) => ({
                  value: [x.heat, x.delta * 100],
                  symbolSize: 7 + 29 * Math.sqrt(x.games / max),
                  itemStyle: {
                    color:
                      colors[(x.delta < 0 ? 2 : 0) + (x.heat >= mid ? 1 : 0)],
                    opacity: 0.72,
                  },
                  label: {
                    show: x.games >= 0.77 * max || items.length < 7,
                    position: "top",
                    color: "#8d9db9",
                    textBorderWidth: 0,
                    formatter: by[x.id].name,
                    fontSize: 11,
                  },
                })),
                markLine: {
                  silent: true,
                  symbol: "none",
                  label: { show: false },
                  lineStyle: { type: "dashed", color: "#7c91ac" },
                  data: [{ xAxis: mid }, { yAxis: 0 }],
                },
                markArea: {
                  silent: true,
                  data: zones.map((name, j) => [
                    {
                      name,
                      xAxis: j % 2 ? mid : "min",
                      yAxis: j < 2 ? 0 : "min",
                      itemStyle: { color: colors[j] + "09" },
                      label: {
                        position: j < 2 ? "insideTop" : "insideBottom",
                        color: colors[j],
                        opacity: 0.65,
                        fontWeight: "bold",
                      },
                    },
                    { xAxis: j % 2 ? "max" : mid, yAxis: j < 2 ? "max" : 0 },
                  ]),
                },
              },
            ],
          }}
        />
        {all && (
          <>
            <h2>
              <TrendingUp />
              蓝方胜率趋势
            </h2>
            <Chart
              height={170}
              option={{
                tooltip: { ...tip, trigger: "axis" },
                grid: { top: 12, bottom: 35, left: 50, right: 27 },
                xAxis: {
                  type: "category",
                  data: seasons.map((s) => s.label),
                  axisLabel: { hideOverlap: true },
                },
                yAxis: {
                  ...axis,
                  type: "value",
                  scale: true,
                  axisLabel: { formatter: "{value}%" },
                },
                series: [
                  {
                    type: "line",
                    data: seasons.map(
                      (s) => +(s.blue_win_rate * 100).toFixed(2),
                    ),
                    color: "#3b82f6",
                  },
                ],
              }}
            />
          </>
        )}
      </section>
      <section className="card content mt-4">
        <h2>英雄明细 · {items.length}</h2>
        <div className="overflow-auto">
          <table>
            <thead>
              <tr>
                <th>英雄</th>
                {(Object.keys(cols) as Sort[]).map((k) => (
                  <th key={k}>
                    <button
                      onClick={() => {
                        D(k === sort ? !desc : true);
                        S(k);
                      }}
                    >
                      {cols[k]}{" "}
                      {sort === k ? (
                        desc ? (
                          "↓"
                        ) : (
                          "↑"
                        )
                      ) : (
                        <ArrowUpDown size={12} />
                      )}
                    </button>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {items.map((x) => (
                <tr key={x.id}>
                  <td>
                    <HeroBadge id={x.id} size={30} /> {by[x.id].name}
                  </td>
                  <td>{pct(x.heat)}</td>
                  <td>{x.games}</td>
                  <td>{pct(x.ban_rate)}</td>
                  <td>{pct(x.pick_rate)}</td>
                  <td>{pct(x.raw_win_rate!)}</td>
                  <td className={x.delta > 0 ? "good" : "bad"}>
                    {signed(x.delta * 100)} pp
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </>
  );
}
export function Graph() {
  const { data, by } = useData(),
    heroes = data.heroes_meta.heroes;
  const [q, Q] = useState(""),
    [role, R] = useState<Role | "">(""),
    [id, I] = useState(heroes[0].id),
    [filter, F] = useState(false);
  const h = by[id];
  const cards: [keyof Pairs, string, string][] = [
    ["best_against", "最克制", "Best Against"],
    ["worst_against", "最怕对位", "Worst Against"],
    ["best_with", "最佳搭档", "Best With"],
  ];
  return (
    <>
      <div className="toolbar">
        <h1>英雄克制与协同图谱</h1>
        <button
          className={"btn " + (filter ? "on" : "")}
          aria-pressed={filter}
          onClick={() => F(!filter)}
        >
          <Filter />
          过滤小样本 {filter ? "· 开" : "· 关"}
        </button>
      </div>
      <div className="split">
        <aside className="card content">
          <SearchBar value={q} set={Q} />
          <div className="my-3">
            <RoleSelect value={role} set={R} />
          </div>
          <div className="scroll">
            {heroes
              .filter(
                (x) =>
                  (!role || x.primary_role === role) &&
                  x.name.includes(q.trim()),
              )
              .map((x) => (
                <button
                  className={"list-item " + (id === x.id ? "on" : "")}
                  key={x.id}
                  onClick={() => I(x.id)}
                >
                  <HeroBadge id={x.id} size={32} />
                  {x.name}
                  <small className="ml-auto">{roles[x.primary_role]}</small>
                </button>
              ))}
          </div>
        </aside>
        <div>
          <div className="card content flex items-center gap-3 mb-4">
            <HeroBadge id={id} size={48} />
            <div>
              <h2>
                {h.name}
                <small>{roles[h.primary_role]}</small>
              </h2>
              <p>训练窗平滑胜率 · 先验 20 局 · n &lt; 15 为小样本</p>
            </div>
          </div>
          <div className="pairgrid">
            {cards.map(([k, title, en], i) => {
              const list = (data.pairwise_lookup.by_hero[id]?.[k] ?? []).filter(
                (x) => !filter || !x.low_sample,
              );
              return (
                <section className="card content" key={k}>
                  <h2>
                    <Network />
                    {title}
                  </h2>
                  <small>{en}</small>
                  {list.map((x) => (
                    <div
                      key={x.target_id}
                      className={"pair " + (x.low_sample ? "faded" : "")}
                    >
                      <div className="flex gap-2 items-center">
                        <HeroBadge id={x.target_id} size={30} />
                        {by[x.target_id].name}
                        <b className="ml-auto">{pct(x.smoothed_wr)}</b>
                      </div>
                      <div className="track">
                        <div
                          style={{
                            width: pct(x.smoothed_wr),
                            background: ["#10b981", "#ef5565", "#438aff"][i],
                          }}
                        />
                      </div>
                      <small>
                        n = {x.games}　{x.low_sample && <span>小样本参考</span>}
                      </small>
                    </div>
                  ))}
                  {!list.length && <p className="py-5">暂无符合条件的记录</p>}
                </section>
              );
            })}
          </div>
        </div>
      </div>
    </>
  );
}
export function Replay({ resume }: { resume: (c: Case) => void }) {
  const { data, by } = useData(),
    cases = data.blunder_cases.cases;
  const [i, I] = useState(0),
    c = cases[i],
    summary = c.blunder_summary,
    step = c.steps.find((x) => x.is_blunder)!,
    actual = summary.actual_hero_id;
  return (
    <>
      <div className="toolbar">
        <h1>经典 BP 失误复盘室</h1>
        <button className="btn primary" onClick={() => resume(c)}>
          载入到模拟器继续推演
          <ArrowRight />
        </button>
      </div>
      <div className="split replay">
        <aside className="card content">
          <h2>
            <History />
            精选对局 · {cases.length}
          </h2>
          <div className="scroll mt-3">
            {cases.map((x, j) => (
              <button
                className={"case " + (i === j ? "on" : "")}
                key={x.case_id}
                onClick={() => I(j)}
              >
                <small>
                  {x.tournament} · {x.match_date.slice(5)}
                </small>
                <b>
                  <span>{x.blue_team}</span> vs <span>{x.red_team}</span>
                </b>
                <small>
                  {team[x.winner]}胜　最大落差{" "}
                  <strong>
                    {x.blunder_summary.alternatives[0].gain_pp.toFixed(2)} pp
                  </strong>
                </small>
              </button>
            ))}
          </div>
        </aside>
        <div className="min-w-0">
          <section className="card content">
            <h2>
              <TrendingUp />
              逐手蓝方胜率
            </h2>
            <p>
              {c.match_date} · {c.series_info} · 蓝红赛前 Elo 差{" "}
              {signed(c.elo_diff, 0)}
            </p>
            <Chart
              height={315}
              option={{
                tooltip: {
                  ...tip,
                  trigger: "axis",
                  formatter: (a: { dataIndex: number }[]) => {
                    const x = c.steps[a[0].dataIndex],
                      h = by[x.hero_id];
                    return (
                      "第 " +
                      x.step_idx +
                      " 手 · " +
                      team[x.side] +
                      " " +
                      x.action.toUpperCase() +
                      '<br/><span class="badge ' +
                      h.primary_role +
                      '" style="--size:30px">' +
                      escapeText(h.name[0]) +
                      "</span> " +
                      escapeText(h.name) +
                      "<br/>蓝方胜率 " +
                      pct(x.blue_win_prob, 2) +
                      "<br/>纯 BP 增量 " +
                      signed(x.pure_bp_delta * 100) +
                      " pp"
                    );
                  },
                },
                grid: { top: 40, left: 49, right: 20, bottom: 35 },
                xAxis: {
                  ...axis,
                  type: "category",
                  splitLine: { show: false },
                  data: c.steps.map((s) => s.step_idx),
                },
                yAxis: {
                  ...axis,
                  type: "value",
                  axisLabel: { formatter: "{value}%" },
                  min: (v: { min: number }) =>
                    Math.max(0, Math.floor(v.min - 6)),
                  max: (v: { max: number }) =>
                    Math.min(100, Math.ceil(v.max + 6)),
                },
                series: [
                  {
                    type: "line",
                    symbol: "circle",
                    symbolSize: 7,
                    color: "#3b82f6",
                    areaStyle: { color: "#3b82f61f" },
                    data: c.steps.map((s) => ({
                      value: s.blue_win_prob * 100,
                      itemStyle: {
                        color: s.side === "blue" ? "#3b82f6" : "#ef4444",
                      },
                    })),
                    markLine: {
                      symbol: "none",
                      lineStyle: { color: "#f59e0b" },
                      label: { formatter: "失误手 " + step.step_idx },
                      data: [{ xAxis: step.step_idx - 1 }],
                    },
                    markPoint: {
                      symbol: "circle",
                      symbolSize: 15,
                      itemStyle: { color: "#f59e0b" },
                      data: [
                        {
                          coord: [step.step_idx - 1, step.blue_win_prob * 100],
                        },
                      ],
                    },
                  },
                ],
              }}
            />
          </section>
          <section className="card content mt-4">
            <h2>
              What-If · 第 {step.step_idx} 手{" "}
              <small>{team[step.side]}视角</small>
            </h2>
            <div className="compare">
              <div>
                <small>实际选择</small>
                <HeroBadge id={actual} />
                <b>{by[actual].name}</b>
                <strong>{pct(summary.actual_win_prob, 2)}</strong>
              </div>
              <MoveRight />
              {summary.alternatives.map((x, j) => (
                <div key={x.hero_id}>
                  <small>替代 {j + 1}</small>
                  <HeroBadge id={x.hero_id} />
                  <b>{by[x.hero_id].name}</b>
                  <strong>{pct(x.predicted_win_prob, 2)}</strong>
                  <b className="good">{signed(x.gain_pp)} pp</b>
                  <small>{x.reason_tag}</small>
                </div>
              ))}
            </div>
            <p>
              仅比较当手可选方案，不含后续应对。模型估计的差值不代表真实因果收益。
            </p>
          </section>
        </div>
      </div>
    </>
  );
}
