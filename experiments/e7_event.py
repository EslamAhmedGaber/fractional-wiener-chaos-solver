"""Reversal probability P(X1 > X2) at T = 16 in the competition model (Wick calculus), H = 0.55, 0.75, 0.95:
the surrogate W1 - W2 is a polynomial in xi (the common noise cancels), so 2^20 samples cost one polynomial evaluation."""
from common import *
out = {}
ref = json.load(open(os.path.join(HERE, '..', 'data', 'independent_competition.json')))
for H in (.55, .75, .95):
    row = dict(ref=ref[str(H)]['p_dom'], ref_se=ref[str(H)]['p_dom_se'])
    for tag, J in (('p2', (17, 17, 0)), ('p3', (17, 17, 9))):
        s = straight(LV, .05, H, J).solve([8., 16.], 24)
        x = np.random.default_rng(11).standard_normal((2 ** 20, J[0]))
        t0 = time.perf_counter()
        P = s.poly(s.Y[-1], x)
        row[tag] = float(np.mean(P[:, 0] > P[:, 1])); row[tag + '_sec'] = time.perf_counter() - t0
    out[str(H)] = row
    print(H, row, flush=True)
save('event', out)
