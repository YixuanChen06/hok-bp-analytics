import type { Hero, Side, Role, Params } from "../types/schema";
export type Draft = {
  baseline?: boolean;
  allowSecondary?: boolean;
  picks: Record<Side, string[]>;
  bans: Record<Side, string[]>;
  locked: Record<Side, string[]>;
  blueElo: number;
  redElo: number;
  pure: boolean;
  heroes: Hero[];
  params: Params;
};
export const other = (s: Side) => (s === "blue" ? "red" : "blue");
const dot = (x: number[], y: number[]) =>
  x.reduce((a, n, i) => a + n * y[i], 0);
function counter(m: Params, i: string, j: string) {
  return (
    dot(m.counter_p[i], m.counter_q[j]) - dot(m.counter_p[j], m.counter_q[i])
  );
}
export function infer(s: Draft) {
  const m = s.params,
    linear = s.baseline ? m.m1_model : undefined,
    weights = linear ?? m,
    b = s.picks.blue.filter(Boolean),
    r = s.picks.red.filter(Boolean);
  const strength = (ids: string[]) =>
    ids.reduce((a, h) => a + weights.hero_w[h], 0);
  const synergy = (ids: string[]) =>
    ids.reduce(
      (a, h, i) =>
        a +
        ids
          .slice(i + 1)
          .reduce((v, k) => v + dot(m.synergy_u[h], m.synergy_u[k]), 0),
      0,
    );
  const hero_diff = strength(b) - strength(r),
    synergy_diff = linear ? 0 : synergy(b) - synergy(r);
  // Canonical traversal keeps the sign flip exact even for floating-point sums.
  const terms = b.flatMap((i) =>
    r.map((j) => ({ key: [i, j].sort().join("/"), v: counter(m, i, j) })),
  );
  const counter_diff = linear
    ? 0
    : terms
        .sort((a, b) => a.key.localeCompare(b.key))
        .reduce((a, t) => a + t.v, 0);
  const elo_term = s.pure
      ? 0
      : (weights.beta_elo * (s.blueElo - s.redElo)) / m.elo_scale,
    blue_side_term = weights.beta_0;
  const pure_bp_logit = hero_diff + synergy_diff + counter_diff,
    total_logit = blue_side_term + elo_term + pure_bp_logit;
  return {
    hero_diff,
    synergy_diff,
    counter_diff,
    elo_term,
    blue_side_term,
    total_logit,
    pure_bp_logit,
    win_prob: 1 / (1 + Math.exp(-total_logit)),
  };
}
export function unavailable(s: Draft, side: Side, id: string) {
  if ([...s.bans.blue, ...s.bans.red].includes(id)) return "已 Ban";
  if ([...s.picks.blue, ...s.picks.red].includes(id)) return "已 Pick";
  return s.locked[side].includes(id) ? "全局锁死" : "";
}
export function recommendNextPicks(s: Draft, side: Side, role: Role) {
  const own = s.picks[side].filter(Boolean),
    opp = s.picks[other(side)].filter(Boolean),
    m = s.params;
  if (own.length >= 5) return [];
  const base = infer(s).win_prob;
  return s.heroes
    .filter(
      (h) =>
        (h.primary_role === role ||
          (s.allowSecondary && h.secondary_roles.includes(role))) &&
        !unavailable(s, side, h.id),
    )
    .map((hero) => {
      const id = hero.id;
      const p = infer({
        ...s,
        picks: { ...s.picks, [side]: [...own, id] },
      }).win_prob;
      const drivers = [
        ...own.map((k) => ({
          v: dot(m.synergy_u[id], m.synergy_u[k]),
          k,
          label: "强协同",
        })),
        ...opp.map((k) => ({ v: counter(m, id, k), k, label: "强克制" })),
      ].sort((a, b) => b.v - a.v);
      const d = drivers[0];
      return {
        hero,
        gain_pp: (p - base) * (side === "blue" ? 100 : -100),
        reason:
          !(s.baseline && m.m1_model) && d?.v > 0
            ? d.label + " " + s.heroes.find((x) => x.id === d.k)?.name
            : "单英雄强度",
      };
    })
    .sort((a, b) => b.gain_pp - a.gain_pp)
    .slice(0, 3);
}
