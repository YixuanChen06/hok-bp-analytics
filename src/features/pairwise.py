from collections import defaultdict
from itertools import product, permutations
from scipy.special import expit
from src.config import PRIOR, SIDES


class Pairs:
    def __init__(self):
        self.counts = defaultdict(lambda: [0, 0])
        self.total = [0, 0]

    def update(self, g):
        for s, other in (SIDES, SIDES[::-1]):
            win = int(g["winner_side"] == s)
            own = g["picks"][s]
            for kind, pairs in [
                ("with", permutations(own, 2)),
                ("against", product(own, g["picks"][other])),
            ]:
                for h, k in pairs:
                    row = self.counts[kind, h, k]
                    row[0] += 1
                    row[1] += win
                    self.total[0] += 1
                    self.total[1] += win

    def fit(self, train):
        for g in train:
            self.update(g)
        return self

    def smooth(self, key):
        games, wins = self.counts.get(key, (0, 0))
        prior = self.total[1] / self.total[0] if self.total[0] else 0.5
        return (wins + PRIOR * prior) / (games + PRIOR)

    def lookup(self, model):
        out = {
            h: dict(best_against=[], worst_against=[], best_with=[]) for h in model.ids
        }
        for key, (games, wins) in self.counts.items():
            kind, h, k = key
            mat = model.within if kind == "with" else model.against
            lift = expit(mat[model.idx[h], model.idx[k]]) - 0.5
            out[h]["best_" + kind].append(
                dict(
                    target_id=k,
                    games=games,
                    wins=wins,
                    smoothed_wr=self.smooth(key),
                    model_lift=lift,
                    low_sample=games < 15,
                )
            )
        for row in out.values():
            for name in ["best_against", "best_with"]:
                items = sorted(row[name], key=lambda x: x["smoothed_wr"], reverse=True)
                row[name] = items[:10]
                if name == "best_against":
                    row["worst_against"] = items[::-1][:10]
        return out
