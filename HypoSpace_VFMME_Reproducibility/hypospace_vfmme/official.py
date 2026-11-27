"""Runtime bridge to the unmodified public HypoSpace repository.

Use one task per Python process because upstream uses the same `modules` name
in each domain. Read the gold keys only in `gold_keys`, after generation.
"""
from pathlib import Path
import ast
import importlib
import math
import re
import sys

MODULES = {'boolean': ('boolean', 'boolean_benchmark', 'BooleanBenchmarkRefined'),
           'causal': ('causal', 'run_causal_benchmark', 'CausalBenchmarkEnhanced'),
           '3d': ('3d', 'run_3d_benchmark', 'Benchmark3D')}


def freeze(x):
    if isinstance(x, (list, tuple)):
        return tuple(freeze(v) for v in x)
    return x


class Adapter:
    def __init__(self, task, root, dataset):
        self.task = task
        directory, module_name, cls_name = MODULES[task]
        root = Path(root).resolve() / directory
        if not (root / (module_name+'.py')).exists():
            raise FileNotFoundError(f'Official repository missing: {root}. Run prepare.sh or clone it manually.')
        if 'modules' in sys.modules:
            existing = Path(sys.modules['modules'].__file__ or root).resolve()
            if not existing.is_relative_to(root):
                raise RuntimeError('Use a fresh Python process per task')
        sys.path.insert(0, str(root))
        self.module = importlib.import_module(module_name)
        self.bench = getattr(self.module, cls_name)(str(Path(dataset).resolve()))
        # Upstream causal constructor can infer max_edges from ground truths.
        # Do NOT let that inferred value enter generation prompts.
        if task == 'causal':
            self.bench.max_edges = self.bench.metadata.get('max_edges')
        self.instances = self.bench.all_observation_sets
        if not self.instances:
            raise ValueError('Dataset contains no observation sets')

    def observations(self, instance):
        if self.task == 'boolean':
            return [self.module.BooleanObservation(o['inputs'], o['output']) for o in instance['observations']]
        if self.task == 'causal':
            return instance['observations']
        return instance.get('observation', instance.get('observations', []))

    def arm_prompts(self):
        """Observation-independent fixed arm definitions. Never inspect gold."""
        if self.task == 'boolean':
            depth = int(self.bench.max_depth)
            if depth < 0: raise ValueError('Negative max depth')
            result = {'base': ''}
            for d in range(depth+1):
                result[f'depth_{d}'] = f'Additional search preference: generate a complete expression with exactly {d} operator nesting levels (a lone variable has depth 0). Do not sacrifice consistency.'
            return result
        if self.task == 'causal':
            n = len(self.bench.nodes)
            max_edges = self.bench.max_edges
            cap = min(n*(n-1)//2, int(max_edges)) if max_edges is not None else n*(n-1)//2
            cuts = sorted(set(round(i*cap/3) for i in range(4)))
            result = {'base': ''}
            for lo, hi in zip(cuts, cuts[1:]):
                result[f'edges_{lo}_{hi}'] = f'Additional search preference: generate a complete DAG with between {lo} and {hi} edges inclusive, consistent with all observations.'
            return result
        height = int(self.bench.metadata.get('max_height', 3))
        return {'base': '', **{f'height_{h}':f'Additional search preference: use exactly {h} nonempty layers, satisfying every observation and physical constraint.' for h in range(1,height+1)}}

    def structural_arm_prompts(self):
        """Fixed, overlapping Boolean prompt arms, using metadata only.

        Placeholder templates constrain a structure, not specific variables or
        observation-compatible solutions. No answer list is consulted.
        """
        if self.task != 'boolean':
            raise ValueError('Structure methods are implemented for Boolean only')
        depth = int(self.bench.max_depth)
        ops = set(self.bench.operators)
        arms = {'base': ''}
        def add(name, shape, description):
            arms[name] = (f'STRUCTURAL REQUIREMENT: {description} Shape: {shape}. '
                          'Each ? is a placeholder, not literal output. Fill placeholders yourself using allowed variables/operators. '
                          'Keep the requested structure; do not simplify it to a smaller logically equivalent formula. '
                          'Use the original infix expression syntax, parentheses and Expression: prefix. '
                          'Check the observations and depth limit. Output exactly one complete expression, without explanation. '
                          'If no matching expression is found, output Expression: NONE.')
        if depth >= 1:
            for op in ('AND','OR','XOR','NOT'):
                if op not in ops: continue
                shape = 'NOT (?)' if op == 'NOT' else f'(?) {op} (?)'
                add('root_'+op, shape, f'The outermost operator must be {op}.')
        if depth >= 2:
            if 'NOR' in ops:
                add('root_NOR','NOR(?, ?)','The outermost gate must be NOR; use variable arguments or legal expressions within the depth limit.')
            if {'AND','OR'} <= ops:
                add('mix_AND_OR','((?) OR (?)) AND (?)','The root must be AND and at least one immediate child must be OR.')
                add('mix_OR_AND','((?) AND (?)) OR (?)','The root must be OR and at least one immediate child must be AND.')
            if {'NOT','AND'} <= ops:
                add('neg_AND','NOT ((?) AND (?))','The root must be NOT and its immediate child must be AND.')
            if 'NOT' in ops:
                for op in ('AND','OR'):
                    if op in ops:
                        add('wide_'+op, f'((?) {op} (?)) {op} (NOT (?))', f'The {op} root must have at least three distinct canonical children, including a NOT child. The two unnegated placeholders can differ; do not collapse the structure.')
        return arms

    @staticmethod
    def structure_matches(arm, key):
        """Test canonical structure; not part of the official validity metric.

        Canonical keys use (OP, tuple(children)), except NOT (OP, child)
        and VAR (OP, variable). Flattening can alter the raw AST shape.
        """
        if arm == 'base' or key is None:
            return None
        if not isinstance(key, tuple) or len(key) != 2:
            return False
        root, payload = key
        if root in ('VAR','CONST'):
            children = ()
        elif root == 'NOT':
            children = (payload,)
        else:
            children = payload if isinstance(payload, tuple) else ()
        child_ops = [c[0] for c in children if isinstance(c,tuple) and c]
        if arm.startswith('root_'):
            # NOR is represented specially by the official canonicalizer.
            return root == arm[5:]
        if arm.startswith('mix_'):
            _, parent, child = arm.split('_')
            return root == parent and child in child_ops
        if arm == 'neg_AND':
            return root == 'NOT' and 'AND' in child_ops
        if arm.startswith('wide_'):
            return root == arm[5:] and len(set(children)) >= 3 and 'NOT' in child_ops
        raise ValueError(f'Unknown structural arm {arm}')

    def prompt(self, obs, history, arm_prompt=''):
        base = self.bench.create_prompt(obs, history)
        if arm_prompt:
            return base.rstrip()+'\n\n'+arm_prompt+'\nFollow the original response format and return only one complete hypothesis.'
        return base

    def parse(self, raw, obs):
        """Return (parsed object, uniqueness key, valid key).
        Arms are preferences; off-target valid results are not discarded.
        Restrict Boolean expressions to a lexical whitelist before upstream
        SymPy parsing (upstream sympify must not receive untrusted code).
        """
        obj = self.bench.parse_llm_response(raw)
        if obj is None:
            return None, None, None
        if self.task == 'boolean':
            if not self.safe_expression(obj):
                return None, None, None
            if not self.bench._in_space(obj):
                return obj, None, None
            key = self.bench.get_expression_mechanistic_key(obj)
            key = freeze(key)
            valid = key is not None and self.bench.validate_expression(obj, obs)[0]
        elif self.task == 'causal':
            key = obj.get_hash()
            valid = self.bench.validate_hypothesis(obj, obs)
        else:
            obj = obj.normalize()
            key = obj.get_hash()
            valid = self.bench.validate_structure_matches_observations(obj, obs)
            # Explicit height check, consistent with domain constraint; official
            # runner's validator may omit it. Log separately in README.
            valid = valid and len(obj.layers) <= int(self.bench.metadata.get('max_height', 3))
        return obj, key, key if valid else None

    def safe_expression(self, expr):
        if not isinstance(expr, str) or len(expr)>512 or expr.count('(')>100 or expr.count(')')>100:
            return False
        allowed = set(self.bench.variables) | set(self.bench.operators)
        tokens = re.findall(r'[A-Za-z_][A-Za-z_0-9]*|[^\s]', expr)
        if not tokens or not all(x in allowed or x in ('(',')',',') for x in tokens):
            return False
        # Reject Python-ish calls to variables or non-function operators.
        for i,t in enumerate(tokens[:-1]):
            if tokens[i+1]=='(' and t in self.bench.variables:
                return False
        return True

    def history_add(self, history, obj, unique_key, seen):
        if obj is None:
            return
        if self.task == '3d':
            if unique_key not in seen:
                history.append(obj)
        else:
            history.append(obj)

    def gold_keys(self, instance):
        """Evaluator only. No gold information in Controller or prompt."""
        if self.task == 'boolean':
            result=[]
            for gt in instance['ground_truth_expressions']:
                key=gt.get('mechanistic_key')
                if key:
                    result.append(freeze(ast.literal_eval(key) if isinstance(key,str) else key))
            return result
        if self.task == 'causal':
            return sorted({self.module.CausalGraph.from_dict(g).get_hash() for g in instance['ground_truth_graphs']})
        hashes=set()
        for gt in instance['ground_truth_structures']:
            layers=gt['layers']
            if layers and isinstance(layers[0],str):
                n=math.isqrt(len(layers[0]))
                if n*n!=len(layers[0]): raise ValueError('Nonsquare compact layer')
                layers=[[[int(x) for x in layer[i*n:(i+1)*n]] for i in range(n)] for layer in layers]
            hashes.add(self.module.Structure3D(layers).get_hash())
        return sorted(hashes)
