"""Strong convergence in the number of modes for the tanh neuron, separately in the first and the second chaos."""
from common import *
H = float(sys.argv[1])
P = dict(w=.8, I=1., sigma=.5, T=4.)
def neuron(J, H=H, sig=P['sigma'], th=1):
    w, I = P['w'], P['I']
    f = ExpDrift([I + w], Lin=[[-1.]], exact=lambda S: -S + w * np.tanh(S) + I, families=[saturating([0.], (0., [2.]), [-2 * w], .2, 1e-7)])
    return StraightSolver(f, [sig], [0.], H, P['T'], J, theta=1, geometric=[False])
if __name__ == '__main__':
    to = P['T'] * np.arange(1, 5) / 4
    Js, E = (5, 9, 17, 33), []
    R = neuron((129, 97, 0)).solve(to, 110)
    for J in Js:
        s = neuron((J, J, 0)).solve(to, 110)
        e = []
        for q in range(4):
            a, b = s.split(s.Y[q]), R.split(R.Y[q])
            d1, d2 = b[1][0].copy(), b[2][0].copy()
            d1[:J] -= a[1][0]; d2[:J, :J] -= a[2][0]
            e.append((np.linalg.norm(d1), math.sqrt(2) * np.linalg.norm(d2)))
        E.append(np.max(e, 0))
    E = np.array(E)
    loc = np.log2(E[:-1] / E[1:]) / np.log2(np.array(Js[1:]) / np.array(Js[:-1]))[:, None]
    save(f'strong_H{H}', dict(H=H, J=Js, first=E[:, 0], second=E[:, 1], rate_first=loc[-1, 0], rate_second=loc[-1, 1], theory=min(1 + H, .5 + 2 * H)))
    print(H, 'first', E[:, 0], loc[:, 0].round(2), 'second', E[:, 1], loc[:, 1].round(2), 'theory', min(1 + H, .5 + 2 * H), flush=True)
