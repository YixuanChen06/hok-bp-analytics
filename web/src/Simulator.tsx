import { caseLocks } from "./data/caseLocks";
import { useState, useEffect } from "react";
import {
  Plus,
  LockKeyhole,
  Shuffle,
  RotateCcw,
  X,
  ChevronDown,
  ChartNoAxesColumn,
  Target,
  Zap,
  Shield,
  Info,
  ArrowUpRight,
  Check,
  ChevronRight,
} from "lucide-react";
import {
  useData,
  team,
  lanes,
  sides,
  pct,
  signed,
  HeroBadge,
  Chart,
  roles,
  axis,
  roleIcon,
  RoleSelect,
  SearchBar,
  tip,
} from "./ui";
import type { Case, Side, Role, Action } from "./types/schema";
import {
  infer,
  other,
  recommendNextPicks,
  unavailable,
  type Draft,
} from "./lib/inference";

type Slot = { s: Side; action: Action; i: number };
type Board = Draft & {
  names: Record<Side, string>;
  source?: Case;
  historical?: boolean;
};
const empty = () => ({
  blue: Array<string>(5).fill(""),
  red: Array<string>(5).fill(""),
});
function Waterfall({ result: r }: { result: ReturnType<typeof infer> }) {
  const { light } = useData();
  const labels = [
    "蓝方选边先验",
    "战队 Elo 差",
    "单英雄净强度",
    "队内协同",
    "跨队克制",
  ];
  const vals = [
    r.blue_side_term,
    r.elo_term,
    r.hero_diff,
    r.synergy_diff,
    r.counter_diff,
  ];
  let sum = 0;
  const bars = vals.map((v, i) => [i, sum, (sum += v), v]);
  const ticks = [0, ...bars.map((x) => x[2])],
    min = Math.min(...ticks),
    max = Math.max(...ticks),
    margin = Math.max(0.02, (max - min) * 0.24);
  return (
    <Chart
      height={223}
      option={{
        grid: { top: 16, left: 47, right: 8, bottom: 37 },
        tooltip: {
          ...tip,
          formatter: (p: { dataIndex: number }) =>
            labels[p.dataIndex] +
            "　" +
            signed(vals[p.dataIndex], 4) +
            " logit",
        },
        xAxis: {
          type: "category",
          ...axis,
          splitLine: { show: false },
          data: labels,
          axisLabel: {
            fontSize: 11,
            interval: 0,
            formatter: (v: string) =>
              v
                .replace("蓝方选边先验", "蓝方选边\n先验")
                .replace("单英雄净强度", "单英雄\n净强度"),
            lineHeight: 14,
          },
        },
        yAxis: {
          type: "value",
          ...axis,
          min: min - margin,
          max: max + margin,
          splitNumber: 4,
          axisLabel: { fontSize: 10, formatter: (v: number) => v.toFixed(2) },
        },
        series: [
          {
            type: "custom",
            data: bars,
            encode: { x: 0, y: [1, 2] },
            renderItem: (
              _: unknown,
              api: {
                value: (i: number) => number;
                coord: (v: number[]) => number[];
                size: (v: number[]) => number[];
              },
            ) => {
              const i = api.value(0),
                v = api.value(3),
                [x, y] = api.coord([i, api.value(1)]),
                z = api.coord([i, api.value(2)])[1],
                gap = api.size([1, 0])[0],
                w = gap * 0.53,
                color = v > 0 ? "#10b981" : v < 0 ? "#f25f71" : "#8294ad";
              return {
                type: "group",
                children: [
                  ...(i < 4
                    ? [
                        {
                          type: "line",
                          shape: {
                            x1: x + w / 2,
                            x2: x + gap - w / 2,
                            y1: z,
                            y2: z,
                          },
                          style: { stroke: "#8595ac", lineDash: [3, 3] },
                        },
                      ]
                    : []),
                  {
                    type: "rect",
                    shape: {
                      x: x - w / 2,
                      y: Math.min(y, z),
                      width: w,
                      height: Math.max(2, Math.abs(z - y)),
                      r: 3,
                    },
                    style: { fill: color },
                  },
                  {
                    type: "text",
                    style: {
                      x,
                      y: v < 0 ? z + 11 : z - 10,
                      text: signed(v, 3),
                      font: "bold 11px monospace",
                      fill: light
                        ? v > 0
                          ? "#078862"
                          : v < 0
                            ? "#cb3346"
                            : "#61748c"
                        : color,
                      align: "center",
                      verticalAlign: "middle",
                    },
                  },
                ],
              };
            },
          },
        ],
      }}
    />
  );
}

export function Simulator({ resume }: { resume?: { c: Case } }) {
  const { data, by } = useData(),
    teams = data.team_elo_timeline.teams,
    cases = data.blunder_cases.cases;
  function sample(c: Case, review = false): Board {
    const picks = empty(),
      bans = empty();
    const steps = review
      ? c.steps.filter((x) => x.step_idx < c.blunder_summary.step_idx)
      : c.steps;
    for (const x of steps) {
      const a = (x.action === "pick" ? picks : bans)[x.side];
      if (!review && x.action === "pick" && a.filter(Boolean).length >= 4)
        continue;
      const i = x.action === "pick" ? lanes.indexOf(x.role) : -1;
      a[i >= 0 && !a[i] ? i : a.indexOf("")] = x.hero_id;
    }
    const names = { blue: c.blue_team, red: c.red_team };
    const elo = (s: Side) =>
      teams.find((t) => t.team_name === names[s])?.latest_elo ?? 1500;
    return {
      names,
      heroes: data.heroes_meta.heroes,
      params: data.model_weights.params,
      picks,
      bans,
      locked: caseLocks[c.case_id] ?? { blue: [], red: [] },
      blueElo: elo("blue"),
      redElo: elo("red"),
      pure: !review,
      source: c,
      historical: review,
    };
  }
  const [b, B] = useState(() => sample(cases[4] ?? cases[0])),
    [baseline, setBaseline] = useState(false),
    [allowSecondary, setSecondary] = useState(false),
    [slot, S] = useState<Slot>(),
    [lock, L] = useState<Side>(),
    [q, Q] = useState(""),
    [filter, F] = useState<Role | "">(""),
    [side, A] = useState<Side>("blue"),
    [role, H] = useState<Role>(lanes[b.picks.blue.indexOf("")] ?? "top");
  const visible = !!slot || !!lock;
  function close() {
    S(undefined);
    L(undefined);
    Q("");
    F("");
  }
  useEffect(() => {
    if (!visible) return;
    const handle = (e: KeyboardEvent) => {
      if (e.key === "Escape") close();
    };
    window.addEventListener("keydown", handle);
    return () => window.removeEventListener("keydown", handle);
  }, [visible]);
  function restore(c: Case, review = false) {
    const board = sample(c, review);
    B(board);
    setBaseline(false);
    setSecondary(false);
    const x = c.steps.find((x) => x.is_blunder)!;
    A(review ? x.side : "blue");
    H(review ? x.role : (lanes[board.picks.blue.indexOf("")] ?? "top"));
    close();
  }
  useEffect(() => {
    if (resume) restore(resume.c, true);
  }, [resume]);
  const boardState = b.historical
    ? { ...b, blueElo: 1500 + b.source!.elo_diff, redElo: 1500 }
    : b;
  const state = { ...boardState, baseline, allowSecondary };
  const result = infer(state),
    p = result.win_prob;
  const rec = recommendNextPicks(state, side, role);
  function fill({ s, action, i }: Slot, id: string) {
    const key = action === "ban" ? "bans" : "picks",
      arr = b[key][s].slice();
    arr[i] = id;
    const next = { ...b, [key]: { ...b[key], [s]: arr } };
    B(next);
    close();
    if (action === "pick") {
      const focus = arr.includes("") ? s : other(s);
      A(focus);
      H(lanes[next.picks[focus].indexOf("")] ?? role);
    }
  }
  function selectSide(s: Side) {
    A(s);
    H(lanes[b.picks[s].indexOf("")] ?? role);
  }
  function panel(s: Side) {
    const picks = b.picks[s],
      bans = b.bans[s];
    return (
      <section className={"card team " + s}>
        <div className="team-head">
          <div className="crest">
            <Shield size={26} strokeWidth={2.2} />
            <b>{s === "blue" ? "B" : "R"}</b>
          </div>
          <div className="grow min-w-0">
            <div className="flex items-center gap-3">
              <b className="side-label">{team[s]}</b>
              <span className="tiny">
                Elo{" "}
                {b.historical
                  ? s === "blue"
                    ? "Δ " + signed(b.source!.elo_diff, 0)
                    : "赛前基准"
                  : Math.round(s === "blue" ? b.blueElo : b.redElo)}
              </span>
            </div>
            <div className="team-select">
              <select
                aria-label={team[s] + "战队"}
                value={b.names[s]}
                onChange={(e) => {
                  const names = { ...b.names, [s]: e.target.value };
                  const rating = (k: Side) =>
                    teams.find((x) => x.team_name === names[k])!.latest_elo;
                  B({
                    ...b,
                    names,
                    locked: { ...b.locked, [s]: [] },
                    blueElo: rating("blue"),
                    redElo: rating("red"),
                    historical: false,
                    source: undefined,
                  });
                }}
              >
                {teams.map((x) => (
                  <option
                    disabled={x.team_name === b.names[other(s)]}
                    key={x.team_id}
                  >
                    {x.team_name}
                  </option>
                ))}
              </select>
              <ChevronDown size={16} />
            </div>
          </div>
        </div>
        <div className="team-body">
          <div className="cap">
            BAN <span>{bans.filter(Boolean).length} / 5</span>
          </div>
          <div className="bans">
            {bans.map((id, i) => (
              <button
                key={i}
                title={id ? by[id].name : "禁用英雄"}
                aria-label={team[s] + " Ban " + (i + 1)}
                onClick={() => S({ s, action: "ban", i })}
              >
                {id ? (
                  <>
                    <HeroBadge id={id} size={34} />
                    <span>{by[id].name}</span>
                  </>
                ) : (
                  <Plus size={17} />
                )}
              </button>
            ))}
          </div>
          <div className="cap">
            PICK <span>{picks.filter(Boolean).length} / 5</span>
          </div>
          <div className="flex flex-col gap-2">
            {picks.map((id, i) => {
              const k =
                  id && !by[id].secondary_roles.includes(lanes[i])
                    ? by[id].primary_role
                    : lanes[i],
                Icon = roleIcon[k];
              return (
                <div
                  className={
                    "pick " +
                    (!id ? "empty " : "") +
                    (!id && s === side && i === target ? "focus" : "")
                  }
                  key={i}
                >
                  <button
                    aria-label={
                      team[s] + roles[k] + " " + (id ? by[id].name : "选择英雄")
                    }
                    onClick={() => {
                      S({ s, action: "pick", i });
                      F(k);
                      A(s);
                      H(k);
                    }}
                  >
                    <span className="index">0{i + 1}</span>
                    {id ? (
                      <HeroBadge id={id} />
                    ) : (
                      <span className="add">
                        <Plus size={18} />
                      </span>
                    )}
                    <b>{id ? by[id].name : "选择英雄"}</b>
                    <span className={"lane " + k}>
                      <Icon size={14} />
                      {roles[k]}
                    </span>
                  </button>
                  {id ? (
                    <button
                      aria-label={"移除" + by[id].name}
                      onClick={() => fill({ s, action: "pick", i }, "")}
                    >
                      <X size={14} />
                    </button>
                  ) : (
                    <ChevronRight size={15} />
                  )}
                </div>
              );
            })}
          </div>
        </div>
      </section>
    );
  }
  const target = b.picks[side][lanes.indexOf(role)]
    ? b.picks[side].indexOf("")
    : lanes.indexOf(role);
  const current =
    slot && (slot.action === "ban" ? b.bans : b.picks)[slot.s][slot.i];
  const count = b.locked.blue.length + b.locked.red.length;
  return (
    <>
      <div className="toolbar">
        <div className="flex items-center gap-3 flex-wrap">
          <h1>实时 BP 决策模拟器</h1>
          <div className="seg">
            <button
              className={b.pure ? "on" : ""}
              title="剥离战队实力，保留蓝方选边先验"
              onClick={() => B({ ...b, pure: true })}
            >
              纯 BP 视角
            </button>
            <button
              className={!b.pure ? "on" : ""}
              onClick={() => B({ ...b, pure: false })}
            >
              代入战队 Elo
            </button>
          </div>
        </div>
        <div className="flex gap-2 flex-wrap">
          <button className="btn" onClick={() => L("blue")}>
            <LockKeyhole />
            全局 BP 已锁 <span>{count}</span>
          </button>
          <button
            className="btn"
            onClick={() => {
              const list = cases.filter((c) => c !== b.source);
              restore(
                list[Math.floor(Math.random() * list.length)] ?? cases[0],
              );
            }}
          >
            <Shuffle />
            随机对局
          </button>
          <button
            className="btn"
            onClick={() => {
              B({
                ...b,
                source: undefined,
                historical: false,
                picks: empty(),
                bans: empty(),
                locked: { blue: [], red: [] },
              });
              A("blue");
              H("top");
            }}
          >
            <RotateCcw />
            清空
          </button>
        </div>
      </div>
      <div className="arena">
        {panel("blue")}
        <div className="middle">
          <section className="card probability">
            <h2>
              <Target />
              实时胜率预测
              {b.params.m1_model && (
                <select
                  aria-label="推理模型"
                  className="model-select ml-auto"
                  value={baseline ? "M1" : "M2a"}
                  onChange={(e) => setBaseline(e.target.value === "M1")}
                >
                  <option value="M1">M1 稳健基线</option>
                  <option value="M2a">M2a 交互拆解</option>
                </select>
              )}
            </h2>
            <div className="percent">
              <div>
                <small>蓝方胜率</small>
                {pct(p)}
              </div>
              <em>VS</em>
              <div>
                <small>红方胜率</small>
                {pct(1 - p)}
              </div>
            </div>
            <div className="meter">
              <div style={{ width: p * 100 + "%" }} />
              <div />
            </div>
            <div className="note">
              <Info size={13} />
              {b.pure
                ? "已剥离战队实力，仅保留选边先验与 BP 效应"
                : b.historical
                  ? "使用该场赛前 Elo 差"
                  : "使用战队最近赛季末 Elo"}
            </div>
          </section>
          <section className="card waterfall">
            <h2>
              <ChartNoAxesColumn />
              胜率归因<span className="tiny">Logit</span>
              <div className="legend ml-auto">
                <i />
                正向
                <i />
                负向
              </div>
            </h2>
            <Waterfall result={result} />
            <div className="totals">
              <span>
                纯 BP 净贡献 <b>{signed(result.pure_bp_logit, 3)}</b>
              </span>
              <span>
                总 Logit <b>{signed(result.total_logit, 3)}</b>
              </span>
            </div>
          </section>
        </div>
        {panel("red")}
      </div>
      <section className="card recommendations">
        <div className="flex items-center gap-3 flex-wrap">
          <h2>
            <Zap />
            下一手推荐 <span className="top3">TOP 3</span>
          </h2>
          <div className="flex ml-auto gap-2 flex-wrap">
            <div className="seg">
              {sides.map((s) => (
                <button
                  key={s}
                  className={side === s ? "on " + s : ""}
                  onClick={() => selectSide(s)}
                >
                  {team[s]}
                </button>
              ))}
            </div>
            <select
              aria-label="分路范围"
              value={allowSecondary ? "flex" : "strict"}
              onChange={(e) => setSecondary(e.target.value === "flex")}
            >
              <option value="strict">仅同主分路</option>
              <option value="flex">允许副分路摇摆</option>
            </select>
            <RoleSelect all={false} value={role} set={(r) => r && H(r)} />
          </div>
        </div>
        <div className="recs">
          {rec.map(({ hero: h, gain_pp: g, reason }, i) => (
            <button
              key={h.id}
              onClick={() => fill({ s: side, action: "pick", i: target }, h.id)}
            >
              <em>0{i + 1}</em>
              <HeroBadge id={h.id} size={44} />
              <div>
                <b>{h.name}</b>
                <small>
                  {h.primary_role !== role ? "摇摆 · " : ""}
                  {reason}
                </small>
              </div>
              <strong className={g >= 0 ? "good" : "bad"}>
                {signed(g)} <small>pp</small>
              </strong>
              <ArrowUpRight size={16} />
            </button>
          ))}
        </div>
        {!rec.length && (
          <p>
            {target < 0
              ? "该方阵容已满，请切换阵营或移除英雄"
              : "当前分路没有可用英雄"}
          </p>
        )}
      </section>
      <div className="foot">
        M2a · 训练区间 {data.model_weights.meta.train_window.join(" — ")}　
        /　增益为当前决策方胜率变化（百分点）
        {b.source && (
          <>
            　 /　{b.source.tournament} · {b.source.series_info} 推演
            {!caseLocks[b.source.case_id] &&
              !b.source.series_info.endsWith("G1") &&
              " · 跨局锁定需手动补录"}
          </>
        )}
      </div>
      {visible && (
        <div className={"overlay " + (lock ? "drawer" : "")} onClick={close}>
          <section
            className="card modal"
            role="dialog"
            aria-modal
            onClick={(e) => e.stopPropagation()}
          >
            <h2>
              {lock
                ? "全局 BP 已锁英雄"
                : team[slot!.s] +
                  (slot!.action === "pick" ? " · 选择英雄" : " · 禁用英雄")}
              <button onClick={close} className="ml-auto" aria-label="关闭">
                <X />
              </button>
            </h2>
            {lock && (
              <>
                <p>勾选本队前几局已使用的英雄。双方锁定独立生效。</p>
                <div className="seg">
                  {sides.map((s) => (
                    <button
                      key={s}
                      className={lock === s ? "on " + s : ""}
                      onClick={() => L(s)}
                    >
                      {team[s]} · {b.locked[s].length}
                    </button>
                  ))}
                </div>
                <button
                  className="btn ml-3"
                  onClick={() =>
                    B({ ...b, locked: { ...b.locked, [lock]: [] } })
                  }
                >
                  清除本方
                </button>
              </>
            )}
            <div className="flex gap-2 my-4">
              <SearchBar value={q} set={Q} />
              <RoleSelect value={filter} set={F} />
              {current && (
                <button className="btn" onClick={() => fill(slot!, "")}>
                  移除
                </button>
              )}
            </div>
            <div className="pool">
              {b.heroes
                .filter(
                  (h) =>
                    (!filter ||
                      h.primary_role === filter ||
                      (allowSecondary && h.secondary_roles.includes(filter))) &&
                    h.name.toLowerCase().includes(q.trim().toLowerCase()),
                )
                .map((h) => {
                  const active = lock && b.locked[lock].includes(h.id);
                  const reason = lock
                    ? b.picks[lock].includes(h.id)
                      ? "已 Pick"
                      : ""
                    : unavailable(b, slot!.s, h.id);
                  return (
                    <button
                      key={h.id}
                      disabled={!!reason}
                      className={active ? "checked" : ""}
                      onClick={() =>
                        lock
                          ? B({
                              ...b,
                              locked: {
                                ...b.locked,
                                [lock]: active
                                  ? b.locked[lock].filter((x) => x !== h.id)
                                  : [...b.locked[lock], h.id],
                              },
                            })
                          : fill(slot!, h.id)
                      }
                    >
                      <HeroBadge id={h.id} />
                      <span>{h.name}</span>
                      <small>{reason || roles[h.primary_role]}</small>
                      {active && <Check size={14} />}
                    </button>
                  );
                })}
            </div>
          </section>
        </div>
      )}
    </>
  );
}
