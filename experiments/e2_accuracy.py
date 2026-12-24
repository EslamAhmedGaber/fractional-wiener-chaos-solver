"""Accuracy of the straightened solver and of the direct solver against the references (no timing)."""
from common import *
out = []
for name, M in [(sys.argv[1], MODELS[sys.argv[1]])]:
    to = out_times(M)
    for H in map(float, sys.argv[2:]):
        for th in (0, 1):
            R = load(f'ref_{name}_H{H}_th{th}')
            m0, C0 = np.array(R['mean']), np.array(R['cov'])
            row = dict(model=name, H=H, theta=th, se=R['cov_se_pct'], grid=R['grid_change'][1])
            for tag, J in (('p1', (33, 0, 0)), ('p2_9', (9, 9, 0)), ('p2_17', (17, 17, 0)), ('p2', (33, 17, 0)), ('p3', (33, 17, 9))):
                a, b = errors(*straight(M, .05, H, J, th).solve(to, 8 if tag == 'p3' else 6).moments(), m0, C0)
                row[tag] = [a, b]
            for J in (17, 65):
                a, b = errors(*direct(M, .05, H, J, 2, th).solve(to, 24 if J == 65 else 12).moments(), m0, C0)
                row[f'direct_{J}'] = [a, b]
            out.append(row)
            print(name, H, th, ' '.join(f'{k}:{v[0]:.4f}/{v[1]:.3f}' for k, v in row.items() if isinstance(v, list)), 'se %.3f grid %.3f' % (row['se'], row['grid']), flush=True)
save(f'accuracy_{sys.argv[1]}_' + '_'.join(sys.argv[2:]), out)
