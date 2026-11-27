"""Oracle-free stopping diagnostics for fixed-prompt VF-MME generators.

Heuristic scores are not confidence bounds. The optional conservative rule
uses a fixed number of zero-hit draws in an epoch, with a union bound over
arms and at most budget+1 possible epochs. It assumes independent draws
from stationary arm distributions conditional on the fixed prompt.
"""
from dataclasses import dataclass, asdict
import math

TARGETS = ('vfmme', 'structure_vfmme')

@dataclass(frozen=True)
class StopConfig:
    patience: int = 30
    threshold: float = .05
    min_per_arm: int = 10
    min_since_novel: int = 2
    beta: float = .1
    max_unusable_rate: float = .2
    rule: str = 'heuristic'
    alpha: float = .05

    def __post_init__(self):
        if self.patience < 1 or self.min_per_arm < 1 or self.min_since_novel < 1:
            raise ValueError('Stopping sample counts must be positive')
        if not (0 < self.threshold < 1 and 0 < self.alpha < 1 and 0 <= self.max_unusable_rate <= 1 and math.isfinite(self.beta) and self.beta >= 0):
            raise ValueError('Invalid stopping threshold, alpha, beta or unusable rate')
        if self.rule not in ('heuristic','conservative'):
            raise ValueError('Unknown stopping rule')

    def as_dict(self): return asdict(self)

class StopTracker:
    def __init__(self, arms, budget, config):
        self.arms = tuple(arms)
        self.budget = budget
        self.config = config
        self.last_novel = 0
        self.since_novel = dict.fromkeys(self.arms,0)
        self.first_candidate = None
        self.latest = None
        # For each epoch/arm, the first m post-discovery draws must all
        # fail to discover a new valid canonical class. A fixed m avoids
        # repeated inspection of arbitrary binomial sample sizes.
        self.confirmation_draws = math.ceil(math.log(config.alpha/(len(self.arms)*(budget+1))) / math.log1p(-config.threshold))

    def observe(self, controller, rows):
        row=rows[-1]; t=len(rows); c=self.config
        if row['new_valid']:
            self.last_novel=t
            self.since_novel=dict.fromkeys(self.arms,0)
        else:
            self.since_novel[row['arm']]+=1
        per_arm={}
        for arm in self.arms:
            n=controller.n[arm]
            estimate=controller.estimates(arm)['vfmme']
            bonus=c.beta*math.sqrt(math.log(t+1)/n) if n else None
            proxy=min(1.,estimate+bonus) if bonus is not None else 1.
            per_arm[arm]={'n':n,'n_since_last_novel':self.since_novel[arm], 'missing_mass':estimate,'exploration_bonus':bonus,'upper_proxy':proxy}
        recent=rows[-c.patience:]
        unusable=sum(r.get('truncated',False) or not r.get('parsed',False) for r in recent)/len(recent)
        max_proxy=max(x['upper_proxy'] for x in per_arm.values())
        gates={'discovered_at_least_one':bool(controller.global_counts),
               'no_recent_discovery':t-self.last_novel>=c.patience,
               'min_total_per_arm':min(controller.n[a] for a in self.arms)>=max(c.min_per_arm,controller.warmup),
               'min_post_discovery_per_arm':min(self.since_novel.values())>=c.min_since_novel,
               'recent_output_health':unusable<=c.max_unusable_rate}
        if c.rule=='heuristic':
            gates['low_missing_mass_proxy']=max_proxy<=c.threshold
        else:
            gates['zero_hit_confirmation']=min(self.since_novel.values())>=self.confirmation_draws
        eligible=all(gates.values())
        if eligible and self.first_candidate is None:self.first_candidate=t
        self.latest={'step':t,'rule':c.rule,'eligible':eligible,'gates':gates,'last_new_valid_step':self.last_novel,
                     'no_new_steps':t-self.last_novel,'recent_unusable_rate':unusable,'max_missing_mass':max(x['missing_mass'] for x in per_arm.values()),
                     'max_upper_proxy':max_proxy,'threshold':c.threshold,'per_arm':per_arm,
                     'confirmation_draws_per_arm':self.confirmation_draws if c.rule=='conservative' else None,
                     'first_candidate':self.first_candidate}
        return self.latest
