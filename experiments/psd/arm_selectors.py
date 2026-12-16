"""Arm selectors. An arm is (provider tag, domain). Decisions are made per block of rounds; after each
block the student is evaluated on the selection subsample, and `update` receives the accuracies
before and after the block and what the block cost.

Selectors never see pool ground truth: their only labelled signal is selection-set accuracy, and the
providers' selection-set majority accuracy M_k,d (headroom selector).
"""

import math
import random


class Selector:
    name = "base"

    def __init__(self, arms, prices, seed=0, **_):
        self.arms, self.prices = list(arms), prices
        self.rng = random.Random(seed)

    def choose(self, affordable, acc):
        raise NotImplementedError

    def update(self, arm, acc_before, acc_after, cost, **_):
        pass

    def state(self):
        return {}


class FixedArm(Selector):
    """Always the same arm (branch sweep)."""
    name = "fixed"

    def __init__(self, arms, prices, arm=None, **kw):
        super().__init__(arms, prices, **kw)
        self.arm = arm

    def choose(self, affordable, acc):
        return self.arm if self.arm in affordable else None


class Uniform(Selector):
    """Round-robin over arms in a seeded order: equal number of blocks per arm."""
    name = "uniform"

    def __init__(self, arms, prices, **kw):
        super().__init__(arms, prices, **kw)
        self.order = self.arms[:]
        self.rng.shuffle(self.order)
        self.i = 0

    def choose(self, affordable, acc):
        for _ in range(len(self.order)):
            arm = self.order[self.i % len(self.order)]
            self.i += 1
            if arm in affordable:
                return arm
        return None


class StaticProvider(Uniform):
    """One provider, domains round-robin (the single-provider static baselines)."""
    name = "static"

    def __init__(self, arms, prices, provider=None, **kw):
        super().__init__([a for a in arms if a[0] == provider], prices, **kw)


class Headroom(Selector):
    """D3 method: value(k, d) = max(M_k,d - acc_d, 0) / c_k, epsilon-greedy.
    M_k,d is the provider's majority-vote accuracy on the selection split (its ceiling under an
    agreement reward); acc_d is the student's latest greedy selection accuracy on domain d."""
    name = "headroom"

    def __init__(self, arms, prices, ceilings=None, epsilon=0.1, **kw):
        super().__init__(arms, prices, **kw)
        self.M, self.eps = ceilings, epsilon

    def value(self, arm, acc):
        k, d = arm
        return max(self.M[arm] - acc[d], 0.0) / self.prices[k]

    def choose(self, affordable, acc):
        if not affordable:
            return None
        if self.rng.random() < self.eps:
            return self.rng.choice(affordable)
        best = max(self.value(a, acc) for a in affordable)
        return self.rng.choice([a for a in affordable if self.value(a, acc) >= best - 1e-12])


class DiscountedTS(Selector):
    """Model-free comparison: Gaussian Thompson sampling on discounted, cost-normalised learning
    progress (mean selection-accuracy gain over all domains per unit of budget). The discount gamma
    tracks non-stationary arm values (H2)."""
    name = "dts"

    def __init__(self, arms, prices, gamma=0.9, prior_n=1.0, **kw):
        super().__init__(arms, prices, **kw)
        self.gamma, self.prior_n = gamma, prior_n
        self.n = {a: 0.0 for a in self.arms}
        self.s = {a: 0.0 for a in self.arms}
        self.s2 = {a: 0.0 for a in self.arms}

    def choose(self, affordable, acc):
        if not affordable:
            return None
        allr = [x for a in self.arms if self.n[a] > 0 for x in [self.s[a] / self.n[a]]]
        sigma = (max(allr) - min(allr)) if len(allr) > 1 else 1e-3  # scale of observed rewards
        sigma = max(sigma, 1e-4)

        def sample(a):
            n = self.n[a] + self.prior_n
            mu = self.s[a] / n
            return self.rng.gauss(mu, sigma / math.sqrt(n))
        draws = {a: sample(a) for a in affordable}
        return max(draws, key=draws.get)

    def update(self, arm, acc_before, acc_after, cost, **_):
        r = sum(acc_after[d] - acc_before[d] for d in acc_after) / len(acc_after) / max(cost, 1e-9)
        for a in self.arms:
            self.n[a] *= self.gamma
            self.s[a] *= self.gamma
            self.s2[a] *= self.gamma
        self.n[arm] += 1
        self.s[arm] += r
        self.s2[arm] += r * r

    def state(self):
        return {f"{k}:{d}": dict(n=round(self.n[(k, d)], 3), mean=self.s[(k, d)] / self.n[(k, d)] if self.n[(k, d)] else None)
                for k, d in self.arms}


class HeadroomLearned(Headroom):
    """Revised method after the pilot: value(k, d) = g_hat(k, d) * max(M_k,d - acc_d, 0) / c_k.

    The pilot showed that progress is not proportional to headroom alone: MATH kept large headroom
    but no learnability, and the plain headroom selector spent 80% of its rounds there. Here the
    efficiency g (accuracy gained per round per unit of headroom) is learned from realised gains.
    Evidence is pooled per domain first, because learnability was mostly a property of the domain,
    and each arm's estimate is shrunk towards its domain's:
        obs     = (acc_after_d - acc_before_d) / (rounds * max(headroom_before, h_min))
        g_d     = (n0 * g0 + sum obs over arms of d) / (n0 + count_d)
        g_(k,d) = (m0 * g_d + sum obs of (k, d)) / (m0 + count_(k,d))
    All sums and counts are discounted by gamma per block, since learnability changes as the student
    learns (H2). Estimates are clipped at zero; epsilon-greedy exploration keeps every arm in play.
    Headroom is floored at h_min (in obs and value), because the student can pass a provider's nominal
    ceiling by generalising across prompts (seen on Countdown in the pilot)."""
    name = "headroom_learned"

    def __init__(self, arms, prices, ceilings=None, epsilon=0.1, g0=0.01, n0=2.0, m0=2.0, gamma=0.95,
                 h_min=0.05, **kw):
        super().__init__(arms, prices, ceilings=ceilings, epsilon=epsilon, **kw)
        self.g0, self.n0, self.m0, self.gamma, self.h_min = g0, n0, m0, gamma, h_min
        domains = sorted({d for _, d in self.arms})
        self.dn = {d: 0.0 for d in domains}
        self.ds = {d: 0.0 for d in domains}
        self.an = {a: 0.0 for a in self.arms}
        self.as_ = {a: 0.0 for a in self.arms}

    def g_hat(self, arm):
        d = arm[1]
        g_d = (self.n0 * self.g0 + self.ds[d]) / (self.n0 + self.dn[d])
        g = (self.m0 * g_d + self.as_[arm]) / (self.m0 + self.an[arm])
        return max(g, 0.0)

    def value(self, arm, acc):
        # Headroom is floored at h_min rather than 0: in the pilot the student passed two providers'
        # nominal ceilings on Countdown, so the learned efficiency, not the ceiling, decides there.
        k, d = arm
        return self.g_hat(arm) * max(self.M[arm] - acc[d], self.h_min) / self.prices[k]

    def update(self, arm, acc_before, acc_after, cost, rounds=0, **_):
        if not rounds:
            return
        d = arm[1]
        h = max(self.M[arm] - acc_before[d], self.h_min)
        obs = (acc_after[d] - acc_before[d]) / (rounds * h)
        for table in (self.dn, self.ds, self.an, self.as_):
            for key in table:
                table[key] *= self.gamma
        self.dn[d] += 1
        self.ds[d] += obs
        self.an[arm] += 1
        self.as_[arm] += obs

    def state(self):
        return {f"{k}:{d}": round(self.g_hat((k, d)), 5) for k, d in self.arms}


class CostAwareTS(Selector):
    """Revised model-free comparison after the pilot. The pilot's Thompson sampling divided each
    block's noisy gain by its cost, which magnified the noise of cheap arms and shrank that of
    expensive ones, biasing it towards expensive arms. Here the posterior is over the gain PER ROUND
    (mean accuracy change over all domains divided by rounds), on a common noise scale estimated
    from the observations, and the price enters only at decision time: play argmax theta_a / c_k with
    theta_a drawn from arm a's posterior, as in budgeted Thompson sampling. Observations are
    discounted by gamma per block (H2)."""
    name = "dts_cost"

    def __init__(self, arms, prices, gamma=0.95, prior_n=1.0, sigma_floor=0.001, **kw):
        super().__init__(arms, prices, **kw)
        self.gamma, self.prior_n, self.sigma_floor = gamma, prior_n, sigma_floor
        self.n = {a: 0.0 for a in self.arms}
        self.s = {a: 0.0 for a in self.arms}
        self.s2 = {a: 0.0 for a in self.arms}

    def sigma(self):
        """Pooled within-arm standard deviation of per-round gains (discounted). Until some arm
        has been observed more than once, a weak default of 5 x sigma_floor is used."""
        num = den = 0.0
        k = 0
        for a in self.arms:
            if self.n[a] > 1e-9:
                k += 1
                mean = self.s[a] / self.n[a]
                num += max(self.s2[a] - self.n[a] * mean * mean, 0.0)
                den += self.n[a]
        if den - k <= 0.5:
            return 5 * self.sigma_floor
        return max(math.sqrt(num / (den - k)), self.sigma_floor)

    def choose(self, affordable, acc):
        if not affordable:
            return None
        sd = self.sigma()
        draws = {}
        for a in affordable:
            n = self.n[a] + self.prior_n
            theta = self.rng.gauss(self.s[a] / n, sd / math.sqrt(n))
            draws[a] = theta / self.prices[a[0]]
        return max(draws, key=draws.get)

    def update(self, arm, acc_before, acc_after, cost, rounds=0, **_):
        if not rounds:
            return
        r = sum(acc_after[d] - acc_before[d] for d in acc_after) / len(acc_after) / rounds
        for a in self.arms:
            self.n[a] *= self.gamma
            self.s[a] *= self.gamma
            self.s2[a] *= self.gamma
        self.n[arm] += 1
        self.s[arm] += r
        self.s2[arm] += r * r

    def state(self):
        return {f"{k}:{d}": dict(n=round(self.n[(k, d)], 3), mean=self.s[(k, d)] / (self.n[(k, d)] + self.prior_n))
                for k, d in self.arms}


class Efficiency(Selector):
    """Budget-free rule (2026-11): value(k, d) = g_hat(k, d), the learned accuracy gain per round.

    No headroom factor and no price. Headroom was a prior on where gains would come from; the main
    runs showed it was a poor one (MATH: large headroom, no gain; Countdown: the student passed
    ceilings), and the realised gain already contains whatever headroom contributes, so multiplying
    by it counts the same thing twice. Without a budget the price has nothing to trade against.
        obs     = (acc_after_d - acc_before_d) / rounds        (own domain only: less noise)
        g_d     = (n0 * g0 + sum obs over arms of d) / (n0 + count_d)
        g_(k,d) = (m0 * g_d + sum obs of (k, d)) / (m0 + count_(k,d))
    Sums and counts are discounted by gamma per block. g0 is optimistic (0.002 per round = 0.2 per
    100-round block), so untried domains are tried before the rule settles; epsilon-greedy keeps
    every arm in play. Meant for long blocks (>= 100 rounds), where a block's gain exceeds the
    evaluation noise."""
    name = "efficiency"

    def __init__(self, arms, prices, epsilon=0.1, g0=0.002, n0=1.0, m0=1.0, gamma=0.9, **kw):
        super().__init__(arms, prices, **kw)
        self.eps, self.g0, self.n0, self.m0, self.gamma = epsilon, g0, n0, m0, gamma
        domains = sorted({d for _, d in self.arms})
        self.dn = {d: 0.0 for d in domains}
        self.ds = {d: 0.0 for d in domains}
        self.an = {a: 0.0 for a in self.arms}
        self.as_ = {a: 0.0 for a in self.arms}

    def g_hat(self, arm):
        d = arm[1]
        g_d = (self.n0 * self.g0 + self.ds[d]) / (self.n0 + self.dn[d])
        return (self.m0 * g_d + self.as_[arm]) / (self.m0 + self.an[arm])

    def choose(self, affordable, acc):
        if not affordable:
            return None
        if self.rng.random() < self.eps:
            return self.rng.choice(affordable)
        best = max(self.g_hat(a) for a in affordable)
        return self.rng.choice([a for a in affordable if self.g_hat(a) >= best - 1e-12])

    def update(self, arm, acc_before, acc_after, cost, rounds=0, **_):
        if not rounds:
            return
        d = arm[1]
        obs = (acc_after[d] - acc_before[d]) / rounds
        for table in (self.dn, self.ds, self.an, self.as_):
            for key in table:
                table[key] *= self.gamma
        self.dn[d] += 1
        self.ds[d] += obs
        self.an[arm] += 1
        self.as_[arm] += obs

    def state(self):
        return {f"{k}:{d}": round(self.g_hat((k, d)), 5) for k, d in self.arms}


SELECTORS = {c.name: c for c in (FixedArm, Uniform, StaticProvider, Headroom, DiscountedTS,
                                 HeadroomLearned, CostAwareTS, Efficiency)}
