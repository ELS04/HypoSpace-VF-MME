"""Validity-filtered, globally aware missing mass and budget scheduling.

No access to the ground truth, total number of solutions or evaluator.
"""
from collections import Counter
import math
import random

METHODS = ('uniform', 'ucb', 'local_gt', 'good_ucb', 'vfmme', 'vfmme_no_pool', 'vfmme_no_global')

class Controller:
    def __init__(self, arms, method, seed=0, beta=.5, warmup=3, tau=8.):
        self.arms = tuple(arms)
        if not self.arms or len(set(self.arms)) != len(self.arms):
            raise ValueError('Arms must be nonempty and distinct')
        if method not in METHODS or warmup < 1 or beta < 0 or tau < 0:
            raise ValueError('Invalid controller configuration')
        self.method, self.beta, self.warmup, self.tau = method, beta, warmup, tau
        self.rng = random.Random(seed)
        self.counts = {a: Counter() for a in self.arms}
        self.n, self.rewards, self.global_counts = Counter(), Counter(), Counter()
        self.t = 0

    def update(self, arm, key):
        """key is an officially valid canonical key or None. All draws count."""
        if arm not in self.counts:
            raise KeyError(arm)
        novel = key is not None and key not in self.global_counts
        self.n[arm] += 1
        self.t += 1
        self.rewards[arm] += int(novel)
        if key is not None:
            self.counts[arm][key] += 1
            self.global_counts[key] += 1
        return novel

    def estimates(self, arm):
        """Returns (local GT, global GT, regularized global GT, ablations).

        Good-UCB's global singleton excludes items seen by other arms.
        VF-MME decomposes into validity and conditional unseen mass. A
        Jeffreys-style validity estimate and pooled pseudo-observations
        stabilize the conditional estimate. Pool uses valid observations from all arms; exclusivity is global.
        No claim that the proxy is an unbiased estimator or UCB bound.
        """
        n = self.n[arm]
        if n == 0:
            return dict(local_gt=1., good_ucb=1., vfmme=1., vfmme_no_pool=1., vfmme_no_global=1.)
        c = self.counts[arm]
        m = sum(c.values())
        f_local = sum(v == 1 for v in c.values())
        f_global = sum(v == 1 and self.global_counts[k] == 1 for k,v in c.items())
        # Pooled conditional rate uses only observed valid outputs, no oracle.
        # Includes all arms (empirical Bayes shrinkage, not independent prior).
        total_valid = sum(self.global_counts.values())
        pooled = sum(v == 1 for v in self.global_counts.values()) / max(1, total_valid)
        vhat = (m + .5) / (n + 1)
        denom = m + self.tau
        regularized = vhat * (f_global + self.tau * pooled) / denom if denom else 0.
        no_global = vhat * (f_local + self.tau * pooled) / denom if denom else 0.
        return dict(local_gt=f_local/n, good_ucb=f_global/n, vfmme=regularized,
                    vfmme_no_pool=vhat * f_global/m if m else 0., vfmme_no_global=no_global)

    def choose(self):
        if self.method == 'uniform':
            return self.arms[self.t % len(self.arms)]
        least = min(self.n[a] for a in self.arms)
        if least < self.warmup:
            return self.rng.choice([a for a in self.arms if self.n[a] == least])
        scores = {}
        for a in self.arms:
            n = self.n[a]
            p = self.rewards[a]/n if self.method == 'ucb' else self.estimates(a)[self.method]
            scores[a] = p + self.beta * math.sqrt(math.log(self.t+1)/n)
        best = max(scores.values())
        return self.rng.choice([a for a in self.arms if abs(scores[a]-best) < 1e-12])
