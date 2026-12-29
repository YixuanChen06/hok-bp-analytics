import type {
  Data,
  Hero,
  Role,
  Case,
  PairItem,
  Side,
  StepItem,
} from "../types/schema";
import { infer, recommendNextPicks, type Draft } from "../lib/inference";
const roles: Role[] = ["top", "jungle", "mid", "adc", "support"];
const heroes: Hero[] =
  "关羽 马超 狂铁 吕布 廉颇 镜 赵云 澜 铠 韩信 海月 西施 小乔 沈梦溪 弈星 公孙离 孙尚香 伽罗 后羿 敖隐 张飞 牛魔 孙膑 大乔 少司缘"
    .split(" ")
    .map((name, i) => ({
      id: String(i + 1),
      name,
      short_name: name,
      primary_role: roles[Math.floor(i / 5)],
      secondary_roles: [],
      tags: [],
      role_color: ["#f59e0b", "#ef4444", "#818cf8", "#10b981", "#7898ac"][
        Math.floor(i / 5)
      ],
    }));
const map = <T>(fn: (i: number) => T): Record<string, T> =>
  Object.fromEntries(heroes.map((h, i) => [h.id, fn(i)]));
const vector = (n: number) =>
  map((i) =>
    Array.from({ length: 6 }, (_, k) => 0.12 * Math.sin((i + n) * (k + 1))),
  );
const params = {
  beta_0: 0.04,
  beta_elo: 1.8,
  elo_scale: 400,
  hero_w: map((i) => 0.12 * Math.sin(i * 4)),
  synergy_u: vector(1),
  counter_p: vector(2),
  counter_q: vector(4),
};
const seasons = ["春季赛", "夏季赛", "年度总决赛"].map((label, i) => ({
  season_id: String(i),
  label: "示意 · " + label,
  match_count: 100,
  blue_win_rate: 0.51 + i * 0.01,
  heroes: heroes.map(({ id }, j) => {
    const games = 8 + ((13 * j + i) % 60),
      wins = Math.round(games * (0.5 + 0.16 * Math.cos(j + i))),
      bans = (j * 7 + i) % 30;
    return {
      id,
      games,
      wins,
      picks: games,
      bans,
      pick_rate: games / 100,
      ban_rate: bans / 100,
      raw_win_rate: wins / games,
      delta_p: wins / games - 0.5,
      ban_win_divergence: bans / 100 - wins / games,
    };
  }),
}));
const teams = ["星河", "赤焰", "青岚", "远山"].map((team_name, i) => ({
  team_id: String(i),
  team_name,
  aliases: [],
  latest_elo: 1550 - 25 * i,
  season_history: seasons.map(({ season_id }) => ({
    season_id,
    elo: 1550 - 25 * i,
    games: 20,
    wins: 10,
  })),
}));
function demo(n: number): Case {
  const state: Draft = {
    heroes,
    params,
    blueElo: teams[n].latest_elo,
    redElo: teams[n + 1].latest_elo,
    pure: false,
    picks: { blue: [], red: [] },
    bans: { blue: [], red: [] },
    locked: { blue: [], red: [] },
  };
  let best: Case["blunder_summary"] | undefined;
  const steps: StepItem[] = [
    3, 4, 8, 9, 13, 14, 18, 19, 1, 2, 6, 7, 11, 12, 16, 17, 21, 22,
  ].map((v, i) => {
    const side: Side = i % 2 ? "red" : "blue",
      action = i < 8 ? "ban" : "pick",
      hero_id = String(v),
      role = heroes[v - 1].primary_role;
    const before = infer(state).win_prob;
    const rec =
      action === "pick"
        ? recommendNextPicks(
            { ...state, locked: { ...state.locked, [side]: [hero_id] } },
            side,
            role,
          )
        : [];
    state[action === "pick" ? "picks" : "bans"][side].push(hero_id);
    const p = infer(state).win_prob,
      actual = side === "blue" ? p : 1 - p;
    if (
      rec.length &&
      (!best ||
        rec[0].gain_pp +
          100 * ((side === "blue" ? before : 1 - before) - actual) >
          best.alternatives[0].gain_pp)
    ) {
      best = {
        step_idx: i + 1,
        actual_hero_id: hero_id,
        actual_win_prob: actual,
        alternatives: rec.map((r) => {
          const prob =
            (side === "blue" ? before : 1 - before) + r.gain_pp / 100;
          return {
            hero_id: r.hero.id,
            predicted_win_prob: prob,
            gain_pp: (prob - actual) * 100,
            reason_tag: r.reason,
          };
        }),
      };
    }
    return {
      step_idx: i + 1,
      phase: i < 8 ? 1 : 2,
      side,
      action,
      hero_id,
      role,
      blue_win_prob: p,
      pure_bp_delta: p - before,
      is_blunder: false,
    };
  });
  steps[best!.step_idx - 1].is_blunder = true;
  return {
    case_id: String(n),
    season_id: "2",
    tournament: "示意 · 年度总决赛",
    match_date: "2025-10-0" + (n + 1),
    series_info: "示意 Bo5 G1",
    blue_team: teams[n].team_name,
    red_team: teams[n + 1].team_name,
    winner: n ? "red" : "blue",
    elo_diff: 25,
    is_global_bp_game: true,
    steps,
    blunder_summary: best!,
  };
}
export const mockData: Data = {
  heroes_meta: { heroes },
  model_weights: {
    meta: {
      trained_at: "2025-10-01",
      train_window: ["2025-01-01", "2025-09-30"],
      rank_d: 6,
      decay_half_life_days: 365,
      is_demo: true,
    },
    eval: {
      m0_logloss: 0.69,
      m1_logloss: 0.68,
      m2a_logloss: 0.67,
      brier_score: 0.24,
      auc: 0.62,
      baseline_blue_win_rate: 0.52,
    },
    params,
  },
  meta_by_season: { seasons },
  team_elo_timeline: { teams },
  pairwise_lookup: {
    by_hero: map((i) => {
      function pairs(seed: number): PairItem[] {
        return Array.from({ length: 8 }, (_, k) => {
          const games = 8 + k * 6,
            wins = Math.round(
              games * (seed === 1 ? 0.33 + 0.02 * k : 0.67 - 0.02 * k),
            );
          return {
            target_id: heroes[(i + 1 + k + seed * 8) % 25].id,
            games,
            wins,
            smoothed_wr: (wins + 10) / (games + 20),
            model_lift: 0,
            low_sample: games < 15,
          };
        });
      }
      return {
        best_against: pairs(0),
        worst_against: pairs(1),
        best_with: pairs(2),
      };
    }),
  },
  blunder_cases: { cases: [demo(0), demo(2)] },
};
