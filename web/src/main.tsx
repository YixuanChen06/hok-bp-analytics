import { useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Swords,
  ChartScatter,
  Network,
  History,
  Activity,
  Shield,
  Moon,
  Sun,
} from "lucide-react";
import { ctx } from "./ui";
import type { Data, Case } from "./types/schema";
import { Simulator } from "./Simulator";
import { Meta, Graph, Replay } from "./Views";
import "./style.css";
import { Extension } from "./Extension";
const tabs = [
  "BP 模拟器",
  "版本生态",
  "克制图谱",
  "失误复盘",
  "Ban 与残差",
  "局内复盘",
];
const icons = [Swords, ChartScatter, Network, History, Shield, Activity];
const files: (keyof Data)[] = [
  "heroes_meta",
  "model_weights",
  "meta_by_season",
  "pairwise_lookup",
  "team_elo_timeline",
  "blunder_cases",
];
async function load() {
  const data = Object.fromEntries(
    await Promise.all(
      files.map(async (k) => {
        const r = await fetch("./data/" + k + ".json", { cache: "no-store" });
        if (!r.ok) throw Error(k);
        return [k, await r.json()];
      }),
    ),
  ) as Data;
  if (
    data.model_weights.meta.is_demo !== false ||
    !data.heroes_meta.heroes.length ||
    !data.blunder_cases.cases.length ||
    !data.meta_by_season.seasons.length ||
    !data.team_elo_timeline.teams.length ||
    !data.pairwise_lookup.by_hero
  )
    throw Error("demo");
  return data;
}
function App() {
  const [light, L] = useState(localStorage.theme === "light"),
    [tab, T] = useState(0),
    [data, D] = useState<Data>(),
    [resume, R] = useState<{ c: Case }>();
  useEffect(() => {
    let done = false;
    let timer: number;
    async function refresh() {
      try {
        const d = await load();
        if (!done) {
          R(undefined);
          D(d);
        }
      } catch {
        const { mockData } = await import("./data/mockData");
        if (!done) {
          D(mockData);
          timer = window.setTimeout(refresh, 15000);
        }
      }
    }
    refresh();
    return () => {
      done = true;
      clearTimeout(timer);
    };
  }, []);
  if (!data)
    return <div className="p-10 text-slate-400">正在读取 BP 数据…</div>;
  const model = data.model_weights;
  return (
    <ctx.Provider
      value={{
        data,
        light,
        by: Object.fromEntries(data.heroes_meta.heroes.map((h) => [h.id, h])),
      }}
    >
      <div className={light ? "app light" : "app"}>
        <header>
          <div className="wrap nav">
            <div className="flex items-center gap-3">
              <svg width="37" height="38" viewBox="0 0 38 38" aria-hidden>
                <path
                  fill="#3885ff"
                  d="M2 3h9v16l14-16h11L19 22l10 13H18L11 25v10H2z"
                />
                <path fill="#8cbfff" d="M25 22l6-7 5 7-6 7z" />
              </svg>
              <div>
                <strong
                  className="brand"
                  title="王者荣耀 KPL 去混杂 BP 决策与胜率归因系统"
                >
                  KPL <em>BP</em> 决策系统
                </strong>
                <div className="metrics">
                  Log-Loss · M1 <b>{model.eval.m1_logloss.toFixed(4)}</b>{" "}
                  <span /> M2a <b>{model.eval.m2a_logloss.toFixed(4)}</b>{" "}
                  <span className="metric-extra" />{" "}
                  <div className="metric-extra">
                    Brier <b>{model.eval.brier_score.toFixed(4)}</b>
                  </div>
                </div>
              </div>
            </div>
            <nav>
              {tabs.map((t, i) => {
                const Icon = icons[i];
                return (
                  <button
                    className={i === tab ? "active" : ""}
                    key={t}
                    onClick={() => T(i)}
                  >
                    <Icon size={17} />
                    {t}
                    {i === 5 && (
                      <span className="ml-1 text-[10px] font-semibold tracking-wide text-amber-500">
                        BETA
                      </span>
                    )}
                  </button>
                );
              })}
            </nav>
            <div className="flex gap-3 items-center">
              <span
                className={"source " + (model.meta.is_demo ? "demo" : "")}
                title={model.meta.train_window.join(" ~ ")}
              >
                <i />
                {model.meta.is_demo ? "演示数据模式" : "真实数据"}
              </span>
              <button
                className="btn square"
                aria-label={light ? "深色" : "浅色"}
                title={light ? "深色" : "浅色"}
                onClick={() => {
                  localStorage.theme = light ? "dark" : "light";
                  L(!light);
                }}
              >
                {light ? <Moon /> : <Sun />}
              </button>
            </div>
          </div>
        </header>
        <main className="wrap" key={String(model.meta.is_demo)}>
          <div hidden={tab !== 0}>
            <Simulator resume={resume} />
          </div>
          {tab === 1 && <Meta />}
          {tab === 2 && <Graph />}
          {tab === 3 && (
            <Replay
              resume={(c) => {
                R({ c });
                T(0);
                window.scrollTo(0, 0);
              }}
            />
          )}
          {tab >= 4 && <Extension key={tab} ingame={tab === 5} />}
        </main>
      </div>
    </ctx.Provider>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
