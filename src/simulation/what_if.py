from datetime import date
from scipy.special import expit
from src.config import SCALE, SIDES


def candidates(heroes, role, banned, picked, locked, *, allow_secondary=False):
    excluded = set(banned) | set(picked) | set(locked)
    return sorted(
        h
        for h, row in heroes.items()
        if h not in excluded
        and (
            row["primary_role"] == role
            or (allow_secondary and role in row.get("secondary_roles", []))
        )
    )


def replay(
    g,
    model,
    heroes,
    pool,
    *,
    trace=None,
    allow_secondary=False,
    target_roles=None,
    comparisons=None,
):
    if g["status"] != "regular" or not g["history_ok"]:
        return None
    banned = set()
    chosen = {s: [] for s in SIDES}
    z = model.theta[0] + model.theta[1] * g["diff"] / SCALE
    if trace is not None:
        trace.update(
            blue_side_term=model.theta[0],
            elo_term=model.theta[1] * g["diff"] / SCALE,
            hero_diff=0.0,
            synergy_diff=0.0,
            counter_diff=0.0,
        )
    steps = []
    best = None
    phase = 0
    last = None
    for a in g["draft"]:
        side, h, action = a["side"], a["id"], a["action"]
        role = heroes[h]["primary_role"]
        if target_roles and a["n"] in target_roles:
            requested = target_roles[a["n"]]
            if requested != role and (
                not allow_secondary or requested not in heroes[h]["secondary_roles"]
            ):
                raise ValueError("Requested lane is not supported by this hero")
            role = requested
        if last != action:
            phase += 1
        last = action
        old = expit(z)
        if action == "ban":
            banned.add(h)
        else:
            sign = 1 if side == "blue" else -1
            own, opp = chosen[side], chosen["red" if side == "blue" else "blue"]

            def change(hero, record=False):
                i = model.idx[hero]
                parts = (
                    model.w[i],
                    sum(model.within[i, model.idx[k]] for k in own),
                    sum(model.against[i, model.idx[k]] for k in opp),
                )
                if record and trace is not None:
                    for key, term in zip(
                        ("hero_diff", "synergy_diff", "counter_diff"), parts
                    ):
                        trace[key] += sign * term
                return sign * sum(parts)

            actual = change(h, record=True)

            def prob(delta):
                return expit(sign * (z + delta))

            options = candidates(
                pool,
                role,
                banned,
                own + opp + [h],
                g["locked"][side],
                allow_secondary=allow_secondary,
            )
            if h in pool and len(options) >= 3:
                top = sorted(((prob(change(k)), k) for k in options), reverse=True)[:3]
                gain = top[0][0] - prob(actual)
                if comparisons is not None:
                    comparisons[a["n"]] = dict(role=role, actual=prob(actual), top=top)
                if gain > 0 and (not best or gain > best[0]):
                    best = (
                        gain,
                        dict(
                            step_idx=a["n"],
                            actual_hero_id=h,
                            actual_win_prob=prob(actual),
                            alternatives=[
                                dict(
                                    hero_id=k,
                                    predicted_win_prob=p,
                                    gain_pp=100 * (p - prob(actual)),
                                    reason_tag="同分路·当前阵容评分",
                                )
                                for p, k in top
                            ],
                        ),
                    )
            z += actual
            own.append(h)
        steps.append(
            dict(
                step_idx=a["n"],
                phase=phase,
                side=side,
                action=action,
                hero_id=h,
                role=role,
                blue_win_prob=expit(z),
                pure_bp_delta=expit(z) - old,
                is_blunder=False,
            )
        )
    if trace is not None:
        trace["win_prob"] = expit(z)
    if best is None:
        return None
    summary = best[1]
    steps[summary["step_idx"] - 1]["is_blunder"] = True
    return dict(
        case_id=g["battle_id"],
        season_id=g["season"],
        tournament=g["league"],
        match_date=g["date"],
        series_info=f"{g['match_id']} {g['stage']} Bo{g['bo']} G{g['game_no']}",
        blue_team=g["blue"]["team"],
        red_team=g["red"]["team"],
        winner=g["winner_side"],
        elo_diff=g["diff"],
        is_global_bp_game=g["global"],
        steps=steps,
        blunder_summary=summary,
    )


def cases(train, val, model, heroes):
    end = date.fromisoformat(train[-1]["date"])
    pool = {
        h: heroes[h]
        for g in train
        if (end - date.fromisoformat(g["date"])).days <= 180
        for s in SIDES
        for h in g["picks"][s]
    }
    series = {}
    for g in val:
        c = replay(g, model, heroes, pool)
        if c:
            gap = c["blunder_summary"]["alternatives"][0]["gain_pp"]
            if gap > series.get(g["match_id"], (0,))[0]:
                series[g["match_id"]] = (gap, c)
    return [c for _, c in sorted(series.values(), key=lambda x: -x[0])[:10]]
