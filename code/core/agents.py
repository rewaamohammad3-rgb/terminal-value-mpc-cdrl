"""Policy-gradient agents: PPO, primal-dual PPO, FOCOPS and CPO, with Gaussian policies."""
import numpy as np
import torch
import torch.nn as nn

COST_LIMIT = 0.00376  # share of hours outside the voltage band
HIDDEN = (128, 128)
LOG2PI = float(np.log(2.0 * np.pi))
ON_POLICY = ("fpppo", "pdppo", "focops", "cpo")
ALGOS = ON_POLICY


def mlp(nin, nout, hidden=HIDDEN, act=nn.ReLU):
    sizes = [nin] + list(hidden) + [nout]
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(act())
    return nn.Sequential(*layers)


class Fast(object):
    """A numpy copy of an `mlp` for the single-sample forward pass made every hour of a rollout."""

    def __init__(self, module):
        self.sync(module)
        self.check(module)

    def sync(self, module):
        self.W = [mm.weight.detach().numpy().T.copy() for mm in module if isinstance(mm, nn.Linear)]
        self.b = [mm.bias.detach().numpy().copy() for mm in module if isinstance(mm, nn.Linear)]

    def __call__(self, x):
        for i in range(len(self.W) - 1):
            x = np.maximum(x @ self.W[i] + self.b[i], 0.0)
        return x @ self.W[-1] + self.b[-1]

    def check(self, module, n=16, tol=1e-5):
        """Compare the copy against the network on random inputs, relative to the output scale."""
        rng = np.random.default_rng(0)
        x = rng.standard_normal((n, self.W[0].shape[0])).astype(np.float32)
        with torch.no_grad():
            want = module(torch.as_tensor(x)).numpy()
        got = self(x)
        scale = max(float(np.max(np.abs(want))), 1.0)
        err = float(np.max(np.abs(want - got))) / scale
        if err > tol:
            raise AssertionError("numpy copy disagrees with the network by %.2e relative" % err)
        return err


class GaussianActor(nn.Module):
    """Gaussian policy with a state independent log standard deviation and a tanh squash."""

    def __init__(self, obs_dim, act_dim, hidden=HIDDEN, zero_init=False,
                 init_log_std=-0.5):
        super(GaussianActor, self).__init__()
        self.mu = mlp(obs_dim, act_dim, hidden)
        if zero_init:
            last = [m for m in self.mu if isinstance(m, nn.Linear)][-1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
        self.log_std = nn.Parameter(torch.zeros(act_dim) + float(init_log_std))

    def _logp(self, u, mu, a):
        lp = (-0.5 * (((u - mu) / (self.log_std.exp() + 1e-6)) ** 2
                      + 2.0 * self.log_std + LOG2PI)).sum(-1, keepdim=True)
        return lp - torch.log(1.0 - a.pow(2) + 1e-6).sum(-1, keepdim=True)

    def sample(self, s):
        mu = self.mu(s)
        u = mu + self.log_std.exp() * torch.randn_like(mu)
        a = torch.tanh(u)
        return a, self._logp(u, mu, a)

    def evaluate(self, s, a):
        mu = self.mu(s)
        ac = a.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        u = torch.atanh(ac)
        ent = (0.5 * (1.0 + LOG2PI) + self.log_std).sum()
        return self._logp(u, mu, ac), ent


class Rollout(object):
    """One on-policy batch, with a cost channel the constrained variant reads."""

    def __init__(self, size, obs_dim, act_dim):
        self.s = np.zeros((size, obs_dim), np.float32)
        self.a = np.zeros((size, act_dim), np.float32)
        self.lp = np.zeros(size, np.float32)
        self.r = np.zeros(size, np.float32)
        self.c = np.zeros(size, np.float32)
        self.v = np.zeros(size, np.float32)
        self.vc = np.zeros(size, np.float32)
        self.d = np.zeros(size, np.float32)
        self.n = 0

    def push(self, s, a, lp, r, c, v, vc, done):
        i = self.n
        self.s[i], self.a[i], self.lp[i] = s, a, lp
        self.r[i], self.c[i], self.v[i], self.vc[i], self.d[i] = r, c, v, vc, float(done)
        self.n += 1

    def clear(self):
        self.n = 0

    def gae(self, x, v, gamma, lam, last=0.0):
        n = self.n
        adv = np.zeros(n, np.float32)
        run = 0.0
        for i in range(n - 1, -1, -1):
            vn = last if i == n - 1 else v[i + 1]
            nt = 1.0 - self.d[i]
            delta = x[i] + gamma * vn * nt - v[i]
            run = delta + gamma * lam * nt * run
            adv[i] = run
        return adv, adv + v[:n]


class PPO(object):
    """Clipped PPO, and with `dual` the primal-dual constrained form."""

    def __init__(self, obs_dim, act_dim, dual=False, cost_limit=None, lr=3e-4,
                 gamma=0.99, lam=0.95, clip=0.2, epochs=8, mb=512, ent=0.01,
                 lam_lr=0.05, lam_max=50.0, seed=0, hidden=HIDDEN,
                 zero_init=False, init_log_std=-0.5):
        torch.manual_seed(seed)
        self.dual, self.gamma, self.lam = dual, gamma, lam
        self.d = COST_LIMIT if cost_limit is None else cost_limit
        self.clip, self.epochs, self.mb, self.ent = clip, epochs, mb, ent
        self.lam_lr, self.lam_max = lam_lr, lam_max
        self.mult = 0.0
        self.actor = GaussianActor(obs_dim, act_dim, hidden, zero_init=zero_init,
                                   init_log_std=init_log_std)
        self.v = mlp(obs_dim, 1, hidden)
        self.opt = torch.optim.Adam(list(self.actor.parameters()) + list(self.v.parameters()),
                                    lr=lr)
        self.vc = mlp(obs_dim, 1, hidden) if dual else None
        self.optc = torch.optim.Adam(self.vc.parameters(), lr=lr) if dual else None
        self.rng = np.random.default_rng(seed)
        self.act_dim = act_dim
        self._refresh()

    def _refresh(self):
        """Re-copy the networks for the rollout forward, after every update."""
        self.f_mu = Fast(self.actor.mu)
        self.f_v = Fast(self.v)
        self.f_vc = Fast(self.vc) if self.dual else None
        self._log_std = self.actor.log_std.detach().numpy().copy()
        self._std = np.exp(self._log_std)

    def act(self, obs, greedy=False):
        mu = self.f_mu(obs)
        if greedy:
            return np.tanh(mu).astype(np.float32), 0.0, 0.0, 0.0
        u = mu + self._std * self.rng.standard_normal(self.act_dim)
        a = np.tanh(u)
        lp = float(np.sum(-0.5 * (((u - mu) / (self._std + 1e-6)) ** 2
                                  + 2.0 * self._log_std + LOG2PI))
                   - np.sum(np.log(1.0 - a ** 2 + 1e-6)))
        return (a.astype(np.float32), lp, float(self.f_v(obs)[0]),
                float(self.f_vc(obs)[0]) if self.dual else 0.0)

    def update(self, buf):
        n = buf.n
        s = torch.as_tensor(buf.s[:n])
        a = torch.as_tensor(buf.a[:n])
        lp_old = torch.as_tensor(buf.lp[:n]).unsqueeze(1)
        adv_r, ret_r = buf.gae(buf.r[:n], buf.v[:n], self.gamma, self.lam)
        adv = torch.as_tensor(adv_r).unsqueeze(1)
        ret = torch.as_tensor(ret_r).unsqueeze(1)
        if self.dual:
            jc = float(buf.c[:n].mean())
            self.mult = float(np.clip(self.mult + self.lam_lr * (jc - self.d),
                                      0.0, self.lam_max))
            adv_c, ret_c = buf.gae(buf.c[:n], buf.vc[:n], self.gamma, self.lam)
            ac = torch.as_tensor(adv_c).unsqueeze(1)
            retc = torch.as_tensor(ret_c).unsqueeze(1)
            adv = (adv - self.mult * ac) / (1.0 + self.mult)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        idx = np.arange(n)
        for _ in range(self.epochs):
            np.random.shuffle(idx)
            for k in range(0, n, self.mb):
                j = idx[k:k + self.mb]
                lp, ent = self.actor.evaluate(s[j], a[j])
                ratio = torch.exp((lp - lp_old[j]).clamp(-10.0, 10.0))
                pg = -torch.min(ratio * adv[j],
                                ratio.clamp(1 - self.clip, 1 + self.clip) * adv[j]).mean()
                vl = ((self.v(s[j]) - ret[j]) ** 2).mean()
                loss = pg + 0.5 * vl - self.ent * ent
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(list(self.actor.parameters())
                                         + list(self.v.parameters()), 0.5)
                self.opt.step()
                if self.dual:
                    cl = ((self.vc(s[j]) - retc[j]) ** 2).mean()
                    self.optc.zero_grad()
                    cl.backward()
                    nn.utils.clip_grad_norm_(self.vc.parameters(), 0.5)
                    self.optc.step()
        self._refresh()
        buf.clear()

    def state(self):
        d = {"actor": self.actor.state_dict(), "v": self.v.state_dict(), "mult": self.mult}
        if self.dual:
            d["vc"] = self.vc.state_dict()
        return {k: (v if k == "mult" else {a: b.clone() for a, b in v.items()})
                for k, v in d.items()}

    def load(self, d):
        self.actor.load_state_dict(d["actor"])
        self.v.load_state_dict(d["v"])
        self.mult = d["mult"]
        if self.dual and "vc" in d:
            self.vc.load_state_dict(d["vc"])
        self._refresh()


def make(algo, obs_dim, act_dim, seed=0, cost_limit=None, **kw):
    cost_limit = COST_LIMIT if cost_limit is None else cost_limit
    if algo == "fpppo":
        return PPO(obs_dim, act_dim, dual=False, seed=seed, **kw)
    if algo == "pdppo":
        return PPO(obs_dim, act_dim, dual=True, cost_limit=cost_limit, seed=seed, **kw)
    if algo == "focops":
        kw.setdefault("lr", 1e-4)
        return FOCOPS(obs_dim, act_dim, cost_limit=cost_limit, seed=seed, **kw)
    if algo == "cpo":
        kw.setdefault("delta", 0.01)
        return CPO(obs_dim, act_dim, cost_limit=cost_limit, seed=seed, **kw)
    raise ValueError("unknown algorithm %r, expected one of %s" % (algo, ", ".join(ALGOS)))


def _flat(xs):
    return torch.cat([x.reshape(-1) for x in xs])


def _flat_grad(loss, params, retain=False, create=False):
    g = torch.autograd.grad(loss, params, retain_graph=retain, create_graph=create)
    return _flat(g)


def _get_flat(params):
    return _flat([p.data for p in params])


def _set_flat(params, flat):
    i = 0
    for p in params:
        n = p.numel()
        p.data.copy_(flat[i:i + n].view_as(p.data))
        i += n


def _cg(avp, b, iters=10, tol=1e-10):
    """Conjugate gradient for H x = b, with H supplied as the function `avp`."""
    x = torch.zeros_like(b)
    r = b.clone()
    p = b.clone()
    rr = torch.dot(r, r)
    for _ in range(iters):
        ap = avp(p)
        alpha = rr / (torch.dot(p, ap) + 1e-8)
        x = x + alpha * p
        r = r - alpha * ap
        rr2 = torch.dot(r, r)
        if float(rr2) < tol:
            break
        p = r + (rr2 / (rr + 1e-12)) * p
        rr = rr2
    return x


class TrustRegion(PPO):
    """Shared machinery for the two methods that update inside a KL trust region."""

    def __init__(self, obs_dim, act_dim, cost_limit=None, delta=0.02, vf_lr=1e-3,
                 vf_iters=40, seed=0, hidden=HIDDEN, **kw):
        cost_limit = COST_LIMIT if cost_limit is None else cost_limit
        kw.pop("dual", None)
        lr = kw.get("lr", 3e-4)
        super(TrustRegion, self).__init__(obs_dim, act_dim, dual=True, cost_limit=cost_limit,
                                          seed=seed, hidden=hidden, **kw)
        self.delta = delta
        self.vf_iters = vf_iters
        self.pi = list(self.actor.parameters())
        self.optpi = torch.optim.Adam(self.pi, lr=lr)
        self.optv = torch.optim.Adam(self.v.parameters(), lr=vf_lr)
        self.optvc = torch.optim.Adam(self.vc.parameters(), lr=vf_lr)

    def _advantages(self, buf):
        n = buf.n
        s = torch.as_tensor(buf.s[:n])
        a = torch.as_tensor(buf.a[:n])
        lp_old = torch.as_tensor(buf.lp[:n]).unsqueeze(1)
        adv_r, ret_r = buf.gae(buf.r[:n], buf.v[:n], self.gamma, self.lam)
        adv_c, ret_c = buf.gae(buf.c[:n], buf.vc[:n], self.gamma, self.lam)
        ar = torch.as_tensor(adv_r).unsqueeze(1)
        ac = torch.as_tensor(adv_c).unsqueeze(1)
        ar = (ar - ar.mean()) / (ar.std() + 1e-8)
        ac = ac - ac.mean()
        return (s, a, lp_old, ar, ac,
                torch.as_tensor(ret_r).unsqueeze(1), torch.as_tensor(ret_c).unsqueeze(1),
                float(buf.c[:n].mean()))

    def _old(self, s):
        with torch.no_grad():
            return self.actor.mu(s).detach(), self.actor.log_std.detach().clone()

    def _kl(self, s, mu_old, ls_old, mean=True):
        """KL(old || new) for the pre squash Gaussian, which is what the trust region bounds."""
        mu = self.actor.mu(s)
        ls = self.actor.log_std
        var = (2.0 * ls).exp()
        k = (ls - ls_old + ((2.0 * ls_old).exp() + (mu_old - mu) ** 2) / (2.0 * var) - 0.5)
        k = k.sum(-1, keepdim=True)
        return k.mean() if mean else k

    def _fvp(self, s, mu_old, ls_old, damping=0.1):
        def avp(x):
            kl = self._kl(s, mu_old, ls_old)
            g = _flat_grad(kl, self.pi, retain=True, create=True)
            gx = torch.dot(g, x)
            h = _flat_grad(gx, self.pi, retain=True)
            return h + damping * x
        return avp

    def _surrogate(self, s, a, lp_old, adv):
        lp, _ = self.actor.evaluate(s, a)
        return (torch.exp((lp - lp_old).clamp(-10.0, 10.0)) * adv).mean()

    def _fit_values(self, s, ret, retc):
        for _ in range(self.vf_iters):
            self.optv.zero_grad()
            ((self.v(s) - ret) ** 2).mean().backward()
            nn.utils.clip_grad_norm_(self.v.parameters(), 0.5)
            self.optv.step()
            self.optvc.zero_grad()
            ((self.vc(s) - retc) ** 2).mean().backward()
            nn.utils.clip_grad_norm_(self.vc.parameters(), 0.5)
            self.optvc.step()


class CPO(TrustRegion):

    def __init__(self, obs_dim, act_dim, backtrack=0.8, backtrack_iters=10, **kw):
        super(CPO, self).__init__(obs_dim, act_dim, **kw)
        self.backtrack = backtrack
        self.backtrack_iters = backtrack_iters
        self.last_case = -1

    def update(self, buf):
        s, a, lp_old, ar, ac, ret, retc, jc = self._advantages(buf)
        c = jc - self.d
        mu_old, ls_old = self._old(s)

        g = _flat_grad(self._surrogate(s, a, lp_old, ar), self.pi, retain=False)
        b = _flat_grad(self._surrogate(s, a, lp_old, ac), self.pi, retain=False)
        avp = self._fvp(s, mu_old, ls_old)
        hg = _cg(avp, g)
        hb = _cg(avp, b)
        q = float(torch.dot(g, hg))
        r = float(torch.dot(g, hb))
        sb = float(torch.dot(b, hb))
        eps = 1e-8
        delta = self.delta

        if sb <= eps and c < 0.0:
            case, lam, nu = 4, (q / (2.0 * delta + eps)) ** 0.5, 0.0
        else:
            A = q - r * r / (sb + eps)
            B = 2.0 * delta - c * c / (sb + eps)
            if c < 0.0 and B < 0.0:
                case = 3
            elif c < 0.0:
                case = 2
            elif B >= 0.0:
                case = 1
            else:
                case = 0
            if case in (3, 4):
                lam, nu = (q / (2.0 * delta + eps)) ** 0.5, 0.0
            elif case in (1, 2):
                lo_a, hi_a = (0.0, r / c) if c < 0.0 else (r / c, float("inf"))
                lo_b, hi_b = (r / c, float("inf")) if c < 0.0 else (0.0, r / c)
                clip = lambda x, lo, hi: max(lo, min(hi, x))  # noqa: E731
                lam_a = clip(max(A, 0.0) ** 0.5 / (max(B, eps) ** 0.5), lo_a, hi_a)
                lam_b = clip((q / (2.0 * delta + eps)) ** 0.5, lo_b, hi_b)
                fa = -0.5 * (A / (lam_a + eps) + B * lam_a) - r * c / (sb + eps)
                fb = -0.5 * (q / (lam_b + eps) + 2.0 * delta * lam_b)
                lam = lam_a if fa >= fb else lam_b
                nu = max(0.0, lam * c - r) / (sb + eps)
            else:
                lam, nu = 0.0, (2.0 * delta / (sb + eps)) ** 0.5
        self.last_case = case
        self.mult = nu

        if case > 0:
            step = (hg - nu * hb) / (lam + eps)
        else:
            step = -nu * hb

        old = _get_flat(self.pi)
        base = float(self._surrogate(s, a, lp_old, ar).detach())
        ok = False
        for i in range(self.backtrack_iters):
            _set_flat(self.pi, old + (self.backtrack ** i) * step)
            with torch.no_grad():
                kl = float(self._kl(s, mu_old, ls_old))
                surr = float(self._surrogate(s, a, lp_old, ar))
                cost = float(self._surrogate(s, a, lp_old, ac))
            if kl > delta * 1.5:
                continue
            feasible = (c + cost <= 0.0) if case > 0 else (cost <= 0.0)
            if (surr >= base or case == 0) and feasible:
                ok = True
                break
        if not ok:
            _set_flat(self.pi, old)
        self._fit_values(s, ret, retc)
        self._refresh()
        buf.clear()


class FOCOPS(TrustRegion):
    """First order constrained optimisation in policy space."""

    def __init__(self, obs_dim, act_dim, lam_tr=1.5, nu_lr=0.01, nu_max=2.0, **kw):
        super(FOCOPS, self).__init__(obs_dim, act_dim, **kw)
        self.lam_tr = lam_tr
        self.nu_lr = nu_lr
        self.nu_max = nu_max

    def update(self, buf):
        s, a, lp_old, ar, ac, ret, retc, jc = self._advantages(buf)
        self.mult = float(np.clip(self.mult + self.nu_lr * (jc - self.d), 0.0, self.nu_max))
        adv = ar - self.mult * ac
        mu_old, ls_old = self._old(s)
        n = s.shape[0]
        idx = np.arange(n)
        for _ in range(self.epochs):
            np.random.shuffle(idx)
            stop = False
            for k in range(0, n, self.mb):
                j = idx[k:k + self.mb]
                kl_j = self._kl(s[j], mu_old[j], ls_old, mean=False)
                if float(kl_j.mean().detach()) > self.delta:
                    stop = True
                    break
                lp, _ = self.actor.evaluate(s[j], a[j])
                ratio = torch.exp((lp - lp_old[j]).clamp(-10.0, 10.0))
                inside = (kl_j.detach() <= self.delta).float()
                loss = ((kl_j - ratio * adv[j] / self.lam_tr) * inside).mean()
                self.optpi.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.pi, 0.5)
                self.optpi.step()
            if stop:
                break
        self._fit_values(s, ret, retc)
        self._refresh()
        buf.clear()
