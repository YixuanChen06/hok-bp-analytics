import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import expit
from src.config import D, HALF_LIFE, L2, SCALE


class Model:
    def __init__(self, ids, level=2, *, d=D, l2_w=L2, l2_latent=L2, interaction="full"):
        self.d, self.l2_w, self.l2_latent = d, l2_w, l2_latent
        self.interaction = interaction
        assert interaction in {"syn", "cnt", "full"}
        self.ids = list(ids)
        self.idx = {h: i for i, h in enumerate(ids)}
        self.level = level
        self.n = len(ids)
        width = (0, 1, 1 + 3 * d)[level]
        self.theta = np.zeros(2 + self.n * width)
        if level == 2:
            self.theta[2 + self.n :] = np.random.default_rng(17).normal(
                0, 0.025, 3 * d * self.n
            )

            w, u, p, q = self.unpack(self.theta)
            if interaction == "syn":
                p.fill(0)
                q.fill(0)
            elif interaction == "cnt":
                u.fill(0)

    def design(self, games):
        elo = np.array([g["diff"] / SCALE for g in games])

        def matrix(s):
            pairs = [
                (i, self.idx[h]) for i, g in enumerate(games) for h in g["picks"][s]
            ]
            return csr_matrix(
                (np.ones(len(pairs)), tuple(zip(*pairs))), shape=(len(games), self.n)
            )

        return elo, matrix("blue"), matrix("red")

    def unpack(self, t):
        D = self.d
        w, u, p, q = np.split(t[2:], [self.n, self.n * (1 + D), self.n * (1 + 2 * D)])
        return w, u.reshape(-1, D), p.reshape(-1, D), q.reshape(-1, D)

    def compute(self, t, X, target=None):
        elo, B, R = X
        z = t[0] + t[1] * elo
        A = B - R
        if self.level:
            w = t[2 : 2 + self.n]
            z += A @ w
        if self.level == 2:
            w, u, p, q = self.unpack(t)
            ub, ur, pb, pr, qb, qr = B @ u, R @ u, B @ p, R @ p, B @ q, R @ q
            if self.interaction != "cnt":
                z += 0.5 * ((ub**2 - ur**2).sum(1) - A @ (u * u).sum(1))
            if self.interaction != "syn":
                z += (pb * qr - pr * qb).sum(1)
        if target is None:
            return z
        y, weights = target
        e = (expit(z) - y) * weights
        grad = [np.array([e.sum(), e @ elo])]
        if self.level:
            grad.append(A.T @ e)
        if self.level == 2:

            def back(b, r):
                return B.T @ (e[:, None] * b) - R.T @ (e[:, None] * r)

            grad.extend(
                [
                    (
                        back(ub, ur) - grad[1][:, None] * u
                        if self.interaction != "cnt"
                        else np.zeros_like(u)
                    ),
                    back(qr, qb) if self.interaction != "syn" else np.zeros_like(p),
                    back(-pr, -pb) if self.interaction != "syn" else np.zeros_like(q),
                ]
            )
        reg = self.l2_w * t.copy()
        if self.level == 2:
            reg[2 + self.n :] = self.l2_latent * t[2 + self.n :]
        reg[:2] = 0
        loss = weights @ (np.logaddexp(0, z) - y * z) + 0.5 * (reg @ t)
        return loss, np.concatenate([v.ravel() for v in grad]) + reg

    def fit(self, games, *, prepared=None, frequency=None):
        dates = np.array([g["date"] for g in games], dtype="datetime64[D]")
        weights = np.exp2(-(dates.max() - dates).astype(float) / HALF_LIFE)
        y = np.array([g["y"] for g in games])
        if frequency is not None:
            weights *= frequency
        result = minimize(
            self.compute,
            self.theta,
            args=(
                prepared if prepared is not None else self.design(games),
                (y, weights),
            ),
            method="L-BFGS-B",
            jac=True,
            options=dict(
                maxiter=4000,
                ftol=1e-9 if prepared is not None and self.l2_latent < 5 else 1e-10,
            ),
        )
        if not result.success:
            raise RuntimeError(result.message)
        self.theta = result.x
        if self.level == 2:
            w, u, p, q = self.unpack(self.theta)
            self.w = w
            self.within = u @ u.T
            cross = p @ q.T
            self.against = cross - cross.T
        return self

    def logits(self, games):
        return self.compute(self.theta, self.design(games))

    def params(self):
        def keyed(arr):
            return dict(zip(self.ids, arr.tolist()))

        w, u, p, q = self.unpack(self.theta)
        return dict(
            beta_0=self.theta[0],
            beta_elo=self.theta[1],
            elo_scale=SCALE,
            hero_w=keyed(w),
            synergy_u=keyed(u),
            counter_p=keyed(p),
            counter_q=keyed(q),
        )
