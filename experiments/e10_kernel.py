"""Mean Malliavin derivative s -> E[D_s X_t] of the logistic solution (pathwise calculus) and of its correction W, by plain Monte Carlo."""
from common import *
H, lam, t = .1, .05, 5.
ps = PathSampler([H], t, 256)
_, B = ps(13, 3)
f = lambda S: .5 - .01 * np.exp(S)
n, h = 256, t / 256
U = np.full(B.shape[0], math.log(.5)); a = [f(U)]; S = [U]
D = [-.01 * np.exp(U)]
for i in range(0, n, 2):
    N = lam * B[:, :, 0]
    k1 = f(U + N[:, i]); k2 = f(U + h * k1 + N[:, i + 1]); k3 = f(U + h * k2 + N[:, i + 1]); k4 = f(U + 2 * h * k3 + N[:, i + 2])
    U = U + h / 3 * (k1 + 2 * k2 + 2 * k3 + k4)
    D.append(-.01 * np.exp(U + N[:, i + 2]))
D = np.array(D)                                    # f'(S) at the even nodes
I = np.vstack([np.zeros(B.shape[0]), np.cumsum(h * (D[1:] + D[:-1]), 0)])
X = np.exp(U + lam * B[:, -1, 0])
J = np.exp(I[-1] - I)                              # exp(int_s^t f')
save('kernel', dict(H=H, lam=lam, t=t, s=np.linspace(0, t, len(D)), full=lam * (X * J).mean(1) / X.mean(), corr=lam * (X * (J - 1)).mean(1) / X.mean()))
print('ok', (X * J).mean(1)[[0, -1]] / X.mean())
