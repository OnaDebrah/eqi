"""LSTM and dilated causal-convolution (TCN) baselines for C57-BASE-02.

Both are written from first principles in NumPy with hand-derived gradients so
that the chapter's comparison shares one optimiser, one early-stopping rule and
one information set. Each model takes the same ``(batch, length, channels)``
window as the attention encoder and returns a scalar prediction.

The gradients are checked against finite differences in ``self_test()``.
"""
from __future__ import annotations

import numpy as np

__all__ = ["LSTMForecaster", "TCNForecaster", "self_test"]


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class _Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.params = params
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads):
        self.t += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m[...] = self.b1 * m + (1 - self.b1) * g
            v[...] = self.b2 * v + (1 - self.b2) * g * g
            p -= self.lr * (m / (1 - self.b1 ** self.t)) / (
                np.sqrt(v / (1 - self.b2 ** self.t)) + self.eps)


class LSTMForecaster:
    """One-layer LSTM, last hidden state read out linearly, squared loss."""

    def __init__(self, n_channels: int, hidden: int = 8, weight_decay: float = 1e-3,
                 seed: int = 0):
        g = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(hidden)
        self.h = hidden
        self.f = n_channels
        self.wd = weight_decay
        self.params = [
            g.normal(0, 1 / np.sqrt(n_channels), (n_channels, 4 * hidden)),  # Wx
            g.normal(0, scale, (hidden, 4 * hidden)),                        # Wh
            np.zeros(4 * hidden),                                            # b
            g.normal(0, scale, (hidden, 1)),                                 # wo
            np.zeros(1),                                                     # bo
        ]

    # -- forward ---------------------------------------------------------- #
    def _forward(self, x, cache=False):
        Wx, Wh, b, wo, bo = self.params
        B, L, _ = x.shape
        H = self.h
        h = np.zeros((B, H))
        c = np.zeros((B, H))
        hs = np.zeros((B, L, H))
        cs_raw = np.zeros((B, L, H))   # raw cell state, needed by BPTT
        tc_s = np.zeros((B, L, H))     # tanh(cell state)
        gates = np.zeros((B, L, 4 * H))
        for t in range(L):
            z = x[:, t, :] @ Wx + h @ Wh + b
            i = _sigmoid(z[:, :H])
            f = _sigmoid(z[:, H:2 * H])
            o = _sigmoid(z[:, 2 * H:3 * H])
            g = np.tanh(z[:, 3 * H:])
            c = f * c + i * g
            tc = np.tanh(c)
            h = o * tc
            gates[:, t, :] = z
            hs[:, t, :] = h
            cs_raw[:, t, :] = c
            tc_s[:, t, :] = tc
        y = h @ wo + bo
        if cache:
            return y, (x, hs, cs_raw, tc_s, gates, h)
        return y

    def predict(self, x):
        return self._forward(x)[:, 0]

    # -- backward --------------------------------------------------------- #
    def _grads(self, x, target):
        Wx, Wh, b, wo, bo = self.params
        y, (x, hs, cs_raw, tc_s, gates, h) = self._forward(x, cache=True)
        B, L, _ = x.shape
        H = self.h
        dy = 2.0 * (y - target[:, None]) / B
        dwo = h.T @ dy
        dbo = dy.sum(axis=0)
        dh = dy @ wo.T
        dc = np.zeros((B, H))
        dx = np.zeros_like(x)
        dWx = np.zeros_like(Wx)
        dWh = np.zeros_like(Wh)
        db = np.zeros_like(b)
        dzt = np.zeros((B, 4 * H))
        for t in range(L - 1, -1, -1):
            z = gates[:, t, :]
            i = _sigmoid(z[:, :H])
            f = _sigmoid(z[:, H:2 * H])
            o = _sigmoid(z[:, 2 * H:3 * H])
            g = np.tanh(z[:, 3 * H:])
            tc = tc_s[:, t, :]
            c_prev = np.zeros((B, H)) if t == 0 else cs_raw[:, t - 1, :]
            dct = dc + dh * o * (1 - tc ** 2)
            dz = np.concatenate([
                dct * g * i * (1 - i),
                dct * c_prev * f * (1 - f),
                dh * tc * o * (1 - o),
                dct * i * (1 - g ** 2),
            ], axis=1)
            dWx += x[:, t, :].T @ dz
            dWh += hs[:, t - 1, :].T @ dz if t > 0 else np.zeros_like(Wh)
            db += dz.sum(axis=0)
            dx[:, t, :] = dz @ Wx.T
            dh = dz @ Wh.T
            dc = dct * f
            dzt = dz
        grads = [dWx + self.wd * Wx, dWh + self.wd * Wh, db,
                 dwo + self.wd * wo, dbo]
        return grads

    def fit(self, x, y, xv, yv, max_epochs=60, patience=7, batch=32, seed=0):
        opt = _Adam(self.params, lr=1e-3)
        rng = np.random.default_rng(seed + 17)
        best, best_loss, stale, curve = None, np.inf, 0, []
        for _ in range(max_epochs):
            order = rng.permutation(len(x))
            for s in range(0, len(order), batch):
                ix = order[s:s + batch]
                opt.step(self._grads(x[ix], y[ix]))
            loss = float(np.mean((self.predict(xv) - yv) ** 2))
            curve.append(loss)
            if loss < best_loss - 1e-8:
                best_loss, best = loss, [p.copy() for p in self.params]
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break
        self.params = best
        self.curve_ = curve            # validation trace, for diagnostics
        return self


class TCNForecaster:
    """Three causal dilated convolutions, ReLU, last-step linear readout."""

    def __init__(self, n_channels: int, hidden: int = 8, dilations=(1, 2, 4),
                 weight_decay: float = 1e-3, seed: int = 0):
        g = np.random.default_rng(seed)
        self.dilations = tuple(dilations)
        self.h = hidden
        self.wd = weight_decay
        shapes = []
        prev = n_channels
        for _ in self.dilations:
            shapes.append((2, prev, hidden))   # kernel size 2, causal
            prev = hidden
        self.params = [g.normal(0, 1 / np.sqrt(2 * s[1]), s) for s in shapes]
        # A small positive bias keeps every pre-activation away from the ReLU
        # kink at zero, so the subgradient used in training agrees with the
        # symmetric finite difference used in the gradient check.
        self.params += [np.full(hidden, 0.01) for _ in self.dilations]  # biases
        self.params += [g.normal(0, 1 / np.sqrt(hidden), (hidden, 1)), np.zeros(1)]

    def _forward(self, x, cache=False):
        n_layers = len(self.dilations)
        weights = self.params[:n_layers]
        biases = self.params[n_layers:2 * n_layers]
        wo, bo = self.params[-2], self.params[-1]
        acts = [x]
        pre = []
        a = x
        for k, (d, W, b) in enumerate(zip(self.dilations, weights, biases)):
            B, L, C = a.shape
            out = np.zeros((B, L, self.h))
            for j in range(2):
                shift = j * d
                if shift == 0:
                    out += a @ W[j]
                else:
                    out[:, shift:, :] += a[:, :-shift, :] @ W[j]
            out += b
            pre.append(out)
            a = np.maximum(out, 0.0)
            acts.append(a)
        y = a[:, -1, :] @ wo + bo
        if cache:
            return y, (acts, pre)
        return y

    def predict(self, x):
        return self._forward(x)[:, 0]

    def _grads(self, x, target):
        n_layers = len(self.dilations)
        weights = self.params[:n_layers]
        biases = self.params[n_layers:2 * n_layers]
        wo, bo = self.params[-2], self.params[-1]
        y, (acts, pre) = self._forward(x, cache=True)
        B = x.shape[0]
        dy = 2.0 * (y - target[:, None]) / B
        dwo = acts[-1][:, -1, :].T @ dy
        dbo = dy.sum(axis=0)
        da = np.zeros_like(acts[-1])
        da[:, -1, :] = dy @ wo.T
        gW = [np.zeros_like(W) for W in weights]
        gb = [np.zeros_like(b) for b in biases]
        for k in range(n_layers - 1, -1, -1):
            dz = da * (pre[k] > 0)
            d = self.dilations[k]
            a_in = acts[k]
            for j in range(2):
                shift = j * d
                if shift == 0:
                    gW[k][j] = a_in.reshape(-1, a_in.shape[-1]).T @ dz.reshape(-1, self.h)
                else:
                    gW[k][j] = a_in[:, :-shift, :].reshape(-1, a_in.shape[-1]).T @ \
                        dz[:, shift:, :].reshape(-1, self.h)
            gb[k] = dz.sum(axis=(0, 1))
            da = np.zeros_like(a_in)
            for j in range(2):
                shift = j * d
                if shift == 0:
                    da += dz @ weights[k][j].T
                else:
                    da[:, :-shift, :] += dz[:, shift:, :] @ weights[k][j].T
        grads = [g + self.wd * W for g, W in zip(gW, weights)]
        grads += gb
        grads += [dwo + self.wd * wo, dbo]
        return grads

    def fit(self, x, y, xv, yv, max_epochs=60, patience=7, batch=32, seed=0):
        opt = _Adam(self.params, lr=1e-3)
        rng = np.random.default_rng(seed + 17)
        best, best_loss, stale, curve = None, np.inf, 0, []
        for _ in range(max_epochs):
            order = rng.permutation(len(x))
            for s in range(0, len(order), batch):
                ix = order[s:s + batch]
                opt.step(self._grads(x[ix], y[ix]))
            loss = float(np.mean((self.predict(xv) - yv) ** 2))
            curve.append(loss)
            if loss < best_loss - 1e-8:
                best_loss, best = loss, [p.copy() for p in self.params]
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break
        self.params = best
        self.curve_ = curve            # validation trace, for diagnostics
        return self


def _numeric_grads(model, x, y, eps=1e-6):
    grads = []
    for p in model.params:
        g = np.zeros_like(p)
        it = np.nditer(p, flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            old = p[i]
            p[i] = old + eps
            up = float(np.mean((model.predict(x) - y) ** 2))
            p[i] = old - eps
            down = float(np.mean((model.predict(x) - y) ** 2))
            p[i] = old
            g[i] = (up - down) / (2 * eps)
        grads.append(g)
    return grads


def self_test(seed: int = 3, n_channels: int = 3, length: int = 12,
              batch: int = 4) -> dict:
    """Compare analytic and finite-difference gradients on a tiny problem.

    The length must cover the TCN's receptive field (1 + 1 + 2 + 4 = 8); with a
    shorter window some positions see only the bias, whose pre-activation is
    exactly zero at initialisation and whose ReLU subgradient then disagrees
    with the finite difference for a reason that is not an implementation bug.
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(batch, length, n_channels))
    y = rng.normal(size=batch)
    out = {}
    for name, cls in (("lstm", LSTMForecaster), ("tcn", TCNForecaster)):
        m = cls(n_channels, hidden=3, seed=seed)
        m.wd = 0.0                     # the finite difference uses the plain MSE
        m.params = [p.astype(float) for p in m.params]
        ana = m._grads(x, y)
        num = _numeric_grads(m, x, y)
        errs = []
        for a, n in zip(ana, num):
            denom = max(np.abs(a).max(), np.abs(n).max(), 1e-12)
            errs.append(float(np.abs(a - n).max() / denom))
        out[name] = max(errs)
    return out


if __name__ == "__main__":
    print(self_test())
