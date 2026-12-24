"""One reading of the stored results for the figures, the tables and the numbers of the text."""
import json, os
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
R_DIR = R
HS = (0.1, 0.25, 0.55, 0.75, 0.95)
MODELS = ('logistic', 'competition')
DEFAULT = dict(J=[33, 17, 0], ns=6)


def load(name):
    with open(os.path.join(R, name + '.json')) as f:
        return json.load(f)


def cost_rows(model, H):
    """Timing rows; for the two sampled methods the error criterion is the median over independent randomisations."""
    rows = load(f'cost_{model}_H{H}')['rows']
    for me in ('rqmc', 'wis'):
        med = {tuple(sorted(r['setting'].items())): r['median'] for r in load(f'random_{model}_H{H}_{me}')['rows']}
        for r in rows:
            if r['method'] == me:
                r['crit'] = med.get(tuple(sorted(r['setting'].items())))
    return [r for r in rows if r['crit'] is not None]


def fastest(model, H, method, tol=1.0):
    ok = [r for r in cost_rows(model, H) if r['method'] == method and r['crit'] < tol and r['mean'] < tol]
    return min(ok, key=lambda r: r['seconds']) if ok else None


def best_error(model, H, method):
    rows = [r for r in cost_rows(model, H) if r['method'] == method]
    return min(rows, key=lambda r: r['crit']) if rows else None


def default_row(model, H):
    return next(r for r in cost_rows(model, H) if r['method'] == 'straight' and r['setting'] == DEFAULT)


def accuracy():
    out = []
    for model in MODELS:
        for part in ('.1_.25', '.55_.75_.95'):
            out += load(f'accuracy_{model}_{part}')
    return out
