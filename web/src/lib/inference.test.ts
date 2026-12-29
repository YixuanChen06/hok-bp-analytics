import { it, expect } from "vitest";
import { infer, recommendNextPicks, type Draft } from "./inference";
import { mockData } from "../data/mockData";
import { readFileSync, existsSync } from "node:fs";
import type { Data } from "../types/schema";
const base: Draft = {
  params: mockData.model_weights.params,
  heroes: mockData.heroes_meta.heroes,
  pure: false,
  blueElo: 1530,
  redElo: 1500,
  picks: { blue: ["1", "6", "16"], red: ["7", "11", "21"] },
  bans: { blue: ["2"], red: ["3"] },
  locked: { blue: ["4"], red: ["5"] },
};
it("counter sign reverses exactly", () => {
  const x = infer(base),
    y = infer({
      ...base,
      picks: { red: base.picks.blue, blue: base.picks.red },
    });
  expect(x.counter_diff).not.toBe(0);
  expect(y.counter_diff).toBe(-x.counter_diff);
  expect(infer({ ...base, pure: true }).elo_term).toBe(0);
});
it("excludes bans, picks and own locks only", () => {
  expect(recommendNextPicks(base, "blue", "top").map((r) => r.hero.id)).toEqual(
    ["5"],
  );
  expect(recommendNextPicks(base, "red", "top").map((r) => r.hero.id)).toEqual([
    "4",
  ]);
});
it("demo has three same-role alternatives", () => {
  for (const c of mockData.blunder_cases.cases)
    expect(c.blunder_summary.alternatives).toHaveLength(3);
});
it.skipIf(!existsSync("data/blunder_cases.json"))(
  "matches Python probabilities at every real step",
  () => {
    const read = (key: keyof Data) =>
      JSON.parse(readFileSync("data/" + key + ".json", "utf8"));
    const params = read("model_weights").params;
    for (const c of read("blunder_cases")
      .cases as Data["blunder_cases"]["cases"]) {
      const s: Draft = {
        ...base,
        params,
        blueElo: 1500 + c.elo_diff,
        redElo: 1500,
        picks: { blue: [], red: [] },
      };
      for (const step of c.steps) {
        if (step.action === "pick") s.picks[step.side].push(step.hero_id);
        expect(infer(s).win_prob).toBeCloseTo(step.blue_win_prob, 12);
      }
    }
  },
);
it("flex roles are opt-in and respect the same locks", () => {
  const heroes = base.heroes.map((h) => ({
    ...h,
    secondary_roles: ["top" as const],
  }));
  const state = {
    ...base,
    heroes: heroes.filter((h) => ["2", "3", "4", "8"].includes(h.id)),
    allowSecondary: false,
  };
  expect(recommendNextPicks(state, "blue", "top")).toHaveLength(0);
  expect(
    recommendNextPicks({ ...state, allowSecondary: true }, "blue", "top").map(
      (x) => x.hero.id,
    ),
  ).toEqual(["8"]);
});
it("M1 drops interactions and uses its own coefficients", () => {
  const params = {
    ...base.params,
    m1_model: { beta_0: 0.3, beta_elo: 0, hero_w: base.params.hero_w },
  };
  const result = infer({ ...base, params, baseline: true });
  expect(result.elo_term).toBe(0);
  expect(result.blue_side_term).toBe(0.3);
  expect(result.counter_diff).toBe(0);
  expect(result.synergy_diff).toBe(0);
});
it.skipIf(!existsSync('data/model_weights.json'))('replays the real hand with M1 when the optional weights are present',()=>{
 const read=(key:keyof Data)=>JSON.parse(readFileSync('data/'+key+'.json','utf8'))
 const params=read('model_weights').params
 if(!params.m1_model)return
 const c=(read('blunder_cases').cases as Data['blunder_cases']['cases']).find(c=>c.case_id==='1054884368_27_1792145373')
 if(!c)return
 const state:Draft={...base,params,baseline:true,picks:{blue:[],red:[]},blueElo:1500+c.elo_diff,redElo:1500}
 for(const x of c.steps.slice(0,16))if(x.action==='pick')state.picks[x.side].push(x.hero_id)
 const red=(id:string)=>1-infer({...state,picks:{...state.picks,red:[...state.picks.red,id]}}).win_prob
 const m=params.m1_model
 const logit=(p:number)=>Math.log(p/(1-p))
 expect(logit(red('179'))-logit(red('142'))).toBeCloseTo(m.hero_w['179']-m.hero_w['142'],12)
})
