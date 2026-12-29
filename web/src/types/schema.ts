export type Role = "top" | "jungle" | "mid" | "adc" | "support";
export type Side = "blue" | "red";
export type Action = "pick" | "ban";
export interface Hero {
  id: string;
  name: string;
  short_name: string;
  primary_role: Role;
  secondary_roles: Role[];
  tags: string[];
  role_color: string;
}
export interface Params {
  m1_model?: {
    beta_0: number;
    beta_elo: number;
    hero_w: Record<string, number>;
  };
  beta_0: number;
  beta_elo: number;
  elo_scale: number;
  hero_w: Record<string, number>;
  synergy_u: Record<string, number[]>;
  counter_p: Record<string, number[]>;
  counter_q: Record<string, number[]>;
}
export interface Model {
  meta: {
    trained_at: string;
    train_window: [string, string];
    rank_d: number;
    decay_half_life_days: number;
    is_demo: boolean;
  };
  eval: {
    m0_logloss: number;
    m1_logloss: number;
    m2a_logloss: number;
    brier_score: number;
    auc: number;
    baseline_blue_win_rate: number;
  };
  params: Params;
}
export interface Stat {
  id: string;
  games: number;
  wins: number;
  picks: number;
  bans: number;
  pick_rate: number;
  ban_rate: number;
  raw_win_rate: number | null;
  delta_p: number | null;
  ban_win_divergence: number | null;
}
export interface Season {
  season_id: string;
  label: string;
  match_count: number;
  blue_win_rate: number;
  heroes: Stat[];
}
export interface PairItem {
  target_id: string;
  games: number;
  wins: number;
  smoothed_wr: number;
  model_lift: number;
  low_sample: boolean;
}
export interface Pairs {
  best_against: PairItem[];
  worst_against: PairItem[];
  best_with: PairItem[];
}
export interface Team {
  team_id: string;
  team_name: string;
  aliases: string[];
  latest_elo: number;
  season_history: {
    season_id: string;
    elo: number;
    games: number;
    wins: number;
  }[];
}
export interface StepItem {
  step_idx: number;
  phase: number;
  side: Side;
  action: Action;
  hero_id: string;
  role: Role;
  blue_win_prob: number;
  pure_bp_delta: number;
  is_blunder: boolean;
}
export interface Case {
  case_id: string;
  season_id: string;
  tournament: string;
  match_date: string;
  series_info: string;
  blue_team: string;
  red_team: string;
  winner: Side;
  elo_diff: number;
  is_global_bp_game: boolean;
  steps: StepItem[];
  blunder_summary: {
    step_idx: number;
    actual_hero_id: string;
    actual_win_prob: number;
    alternatives: {
      hero_id: string;
      predicted_win_prob: number;
      gain_pp: number;
      reason_tag: string;
    }[];
  };
}
export interface Data {
  heroes_meta: { heroes: Hero[] };
  model_weights: Model;
  meta_by_season: { seasons: Season[] };
  pairwise_lookup: { by_hero: Record<string, Pairs> };
  team_elo_timeline: { teams: Team[] };
  blunder_cases: { cases: Case[] };
}
