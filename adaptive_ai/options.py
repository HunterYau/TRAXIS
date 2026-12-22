"""OFFLINE ONLY: how much would each possible next measurement improve the map? Uses the truth and unmeasured signals.

Past recordings, the current layout weights and the current map stay exactly the same for every option; only the new
recording changes. Each option gets the same noise vectors.
"""
import torch


def pick_active(logw, m):
    """A smaller list of layouts that stands in for all of them: the m/2 heaviest, plus m/2 evenly drawn from the rest,
    with weights that keep every average unbiased (Fearnhead & Clifford style)."""
    w = torch.softmax(logw.double(), 0); L = len(w)
    if m >= L: return torch.arange(L, device=w.device), w.float()
    top, ti = torch.topk(w, m//2); rest = w.clone(); rest[ti] = 0; mass = rest.sum()
    if mass <= 1e-12: return ti, (top/top.sum()).float()
    k = m-m//2; cum = rest.cumsum(0); at = (torch.arange(k, device=w.device, dtype=torch.float64)+.5)*(cum[-1]/k); ri = torch.searchsorted(cum, at).clamp(max=L-1)
    return torch.cat([ti, ri]), torch.cat([top, torch.full((k,), float(mass/k), dtype=torch.float64, device=w.device)]).float()


class OptionTester:
    def __init__(self, bank, active=None):
        self.b = bank; c = bank.cfg['option_test']; self.m = active or c['active_layouts']; self.early = active or c['active_layouts_early']; self.until = c['early_until']; opt = bank.opt; U = int(opt.und.max())+1
        # options sharing the same path and frequency (a direction and its reverse) share the layouts' signals
        self.slot = torch.zeros(opt.n, dtype=torch.long, device=bank.device); self.members = torch.zeros(U, 2, dtype=torch.long, device=bank.device); seen = [0]*U
        for o, u in enumerate(opt.und): self.slot[o] = seen[u]; self.members[u, seen[u]] = o; seen[u] += 1
        _, _, f = und(opt); self.scale = (.5/bank.sd2[torch.as_tensor(f, device=bank.device)])

    def improvements(self, logw, atom_sums, truth, y, count=10**9):
        """logw [L] of one scan; y [draws, 280, 6] -> (improvement per draw and option [draws, 280], current smooth score).

        count: measurements so far; early scans need more active layouts. Unavailable options are computed too; the caller ignores them."""
        b = self.b; ids, w = pick_active(logw, self.early if count < self.until else self.m); idx = b.idx[ids].long(); D, O = y.shape[:2]
        F = atom_sums[idx].sum(1); base = truth.score((w/w.sum()) @ F)
        R = b.phi[:, idx[:, 0]].float()+b.phi[:, idx[:, 1]].float()+b.phi[:, idx[:, 2]].float()       # [140, M, 6]
        Y = y[:, self.members].permute(1, 0, 2, 3).reshape(len(R), 2*D, -1)                            # [140, draws*2, 6]
        ll = (2*torch.bmm(Y, R.transpose(1, 2))-R.square().sum(-1)[:, None])*self.scale[:, None, None]
        W = torch.softmax((ll+torch.log(w.clamp_min(1e-38))).reshape(-1, len(w)), 1)
        after = truth.score(W @ F).reshape(len(R), D, 2)
        return after[b.und, :, self.slot].T-base, base

    def slow(self, logw, truth, y, options, layouts=None):
        """Reference: every layout, and a full map for every option. Only for checks."""
        b = self.b; cur = b.maps(logw[None]); base = truth.score(truth.sums_of_maps(cur['probability'], cur['loss']))[0]; out = []
        for o in options:
            row = []
            for yk in y:
                lw = logw.clone(); b.update(lw, int(o), yk[o]); m = b.maps(lw[None]); row.append(truth.score(truth.sums_of_maps(m['probability'], m['loss']))[0]-base)
            out.append(torch.stack(row))
        return torch.stack(out, 1), base


def und(opt):
    from .setup import und_table
    return und_table(opt)


def subset_for_real_models(rng, available, rule_score, random=32, promising=16):
    """For the slow real models: the options the uncertainty rule likes best plus random others, without repeats."""
    import numpy as np
    ids = np.flatnonzero(available); best = ids[np.argsort(-rule_score[ids], kind='stable')][:promising]; rest = np.setdiff1d(ids, best)
    return np.sort(np.concatenate([best, rng.permutation(rest)[:random]]))
