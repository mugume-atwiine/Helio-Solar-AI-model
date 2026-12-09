"""ANFIS — Adaptive Neuro-Fuzzy Inference System (first-order Sugeno).

The five classical layers:
  1. Fuzzification    each input gets a membership in each fuzzy set (Gaussian)
  2. Rule firing      w_r = product of the memberships the rule refers to
  3. Normalisation    wbar_r = w_r / sum(w)
  4. Consequents      each rule outputs a linear function of the inputs
  5. Aggregation      output = sum(wbar_r * f_r)

Hybrid learning, as Jang proposed it:
  * the consequents enter the output LINEARLY, so they are solved exactly
    by least squares - no gradient descent needed;
  * the membership centres and widths enter non-linearly, so those are
    nudged by gradient descent.
Alternating the two converges much faster than gradients on everything.
"""
import numpy as np


class ANFIS:
    def __init__(self, n_inputs, n_mf=3):
        self.d, self.n_mf = n_inputs, n_mf
        self.n_rules = n_mf**n_inputs
        # every combination of (which fuzzy set for input 0, for input 1, ...)
        grid = np.meshgrid(*[np.arange(n_mf)]*n_inputs, indexing='ij')
        self.idx = np.array(grid).reshape(n_inputs, -1).T      # (n_rules, d)
        self.c = np.zeros((n_inputs, n_mf))                    # MF centres
        self.s = np.ones((n_inputs, n_mf))                     # MF widths
        self.P = None                                          # consequent coefficients

    # ---- layer 1: fuzzification ----
    def membership(self, X):
        """Gaussian membership: how strongly does each value belong to each set?"""
        z = (X[:, :, None] - self.c[None]) / self.s[None]
        return np.exp(-0.5*z**2)                               # (N, d, n_mf)

    def init_mf(self, X):
        """Spread the fuzzy sets evenly over the range each input actually takes."""
        for i in range(self.d):
            self.c[i] = np.quantile(X[:, i], np.linspace(0.1, 0.9, self.n_mf))
            spread = (X[:, i].max() - X[:, i].min()) / (2*self.n_mf)
            self.s[i] = max(spread, 1e-3)

    # ---- layers 2 and 3: firing strengths, normalised ----
    def _fire(self, X):
        mu = self.membership(X)
        w = np.ones((len(X), self.n_rules))
        for i in range(self.d):
            w *= mu[:, i, :][:, self.idx[:, i]]                # AND = product
        W = w.sum(1, keepdims=True) + 1e-12
        return w, W, w/W

    # ---- layers 4 and 5 ----
    def _design(self, X, wbar):
        Xe = np.hstack([X, np.ones((len(X), 1))])
        return (wbar[:, :, None]*Xe[:, None, :]).reshape(len(X), -1)

    def fit_consequents(self, X, y, lam=1e-3):
        """Exact least-squares solution for the linear part."""
        _, _, wbar = self._fire(X)
        A = self._design(X, wbar)
        G = A.T @ A + lam*np.eye(A.shape[1])
        self.P = np.linalg.solve(G, A.T @ y)

    def predict(self, X):
        _, _, wbar = self._fire(X)
        return self._design(X, wbar) @ self.P

    def _rule_outputs(self, X):
        Xe = np.hstack([X, np.ones((len(X), 1))])
        return Xe @ self.P.reshape(self.n_rules, self.d+1).T

    def fit(self, X, y, epochs=20, lr=0.02, batch=4096, seed=0, verbose=False,
            val=None):
        rng = np.random.default_rng(seed)
        self.init_mf(X)
        self.fit_consequents(X, y)
        hist = []
        for ep in range(epochs):
            for b in range(0, len(X), batch):
                sl = rng.permutation(len(X))[b:b+batch]
                xb, yb = X[sl], y[sl]
                w, W, wbar = self._fire(xb)
                f = self._rule_outputs(xb)
                out = (wbar*f).sum(1)
                e = out - yb
                # d(out)/d(mu) simplifies: the membership itself cancels
                coef = (f - out[:, None])/W * w
                gc = np.zeros_like(self.c); gs = np.zeros_like(self.s)
                for i in range(self.d):
                    for j in range(self.n_mf):
                        sel = self.idx[:, i] == j
                        ck = coef[:, sel].sum(1)
                        dv = xb[:, i] - self.c[i, j]
                        gc[i, j] = np.mean(e*ck*dv/self.s[i, j]**2)
                        gs[i, j] = np.mean(e*ck*dv**2/self.s[i, j]**3)
                self.c -= lr*gc
                self.s = np.clip(self.s - lr*gs, 0.05, 20.0)
            self.fit_consequents(X, y)
            tr = float(((self.predict(X)-y)**2).mean())
            row = dict(epoch=ep, train=tr)
            if val is not None:
                row['val'] = float(((self.predict(val[0])-val[1])**2).mean())
            hist.append(row)
            if verbose:
                print(f'   epoch {ep:2d}  train MSE {tr:.5f}'
                      + (f'  val {row["val"]:.5f}' if val is not None else ''))
        return hist
