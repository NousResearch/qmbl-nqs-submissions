#!/usr/bin/env python3
"""
Reproducible Variational Energy Evaluator for 2D Spin-1/2 Heisenberg / J1-J2 NQS
================================================================================
- Loads code-free NumPy `.npz` checkpoints with `allow_pickle=False`.
- Exposes `log_psi_unrotated(spins)` returning exact unrotated-basis log-amplitudes
  (including the diagonal unitary basis transformation) for independent Hamiltonian
  evaluation.
- Evaluates <H> in the S_z = 0 sector using independent parallel Markov chains and
  computes autocorrelation-corrected standard errors across chain means, split-chain
  Gelman-Rubin R-hat, effective tau_int, and V-score.
"""
import argparse, hashlib, json, math, pathlib, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def build_triangular_j1(L: int):
    """L x L periodic triangular lattice (3 undirected NN bonds per site, coord 6)
    with 3-sublattice coloring c(x, y) = (x - y) mod 3 (valid for L % 3 == 0)."""
    j1_edges = []
    sublat = np.zeros(L * L, dtype=np.int64)
    for y in range(L):
        for x in range(L):
            u = y * L + x
            sublat[u] = (x - y) % 3
            j1_edges.append((u, y * L + ((x + 1) % L)))
            j1_edges.append((u, ((y + 1) % L) * L + x))
            j1_edges.append((u, ((y - 1) % L) * L + ((x + 1) % L)))
    return torch.tensor(j1_edges, dtype=torch.long), torch.tensor(sublat, dtype=torch.long)


def build_square_j1j2(L: int):
    """L x L periodic square lattice (2 undirected J1 bonds + 2 undirected J2 bonds per site)."""
    j1_edges, j2_edges = [], []
    for y in range(L):
        for x in range(L):
            u = y * L + x
            j1_edges.append((u, y * L + ((x + 1) % L)))
            j1_edges.append((u, ((y + 1) % L) * L + x))
            j2_edges.append((u, ((y + 1) % L) * L + ((x + 1) % L)))
            j2_edges.append((u, ((y + 1) % L) * L + ((x - 1) % L)))
    return torch.tensor(j1_edges, dtype=torch.long), torch.tensor(j2_edges, dtype=torch.long)


class ResBlock2D(nn.Module):
    def __init__(self, ch: int, kernel: int = 3):
        super().__init__()
        self.pad = kernel // 2
        self.norm1 = nn.LayerNorm(ch)
        self.conv1 = nn.Conv2d(ch, ch, kernel, padding=0)
        self.norm2 = nn.LayerNorm(ch)
        self.conv2 = nn.Conv2d(ch, ch, kernel, padding=0)

    def forward(self, x):
        h = self.norm1(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        h = F.gelu(h)
        h = F.pad(h, (self.pad, self.pad, self.pad, self.pad), mode="circular")
        h = self.conv1(h)
        h = self.norm2(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        h = F.gelu(h)
        h = F.pad(h, (self.pad, self.pad, self.pad, self.pad), mode="circular")
        h = self.conv2(h)
        return x + h


class CircularResNetAttnNQS(nn.Module):
    """Translation-invariant Circular-Conv2D ResNet + 4-Head Spatial Attention + complex log(cosh)."""
    def __init__(self, L: int, ch: int, depth: int, kernel: int = 3, use_attn: bool = True):
        super().__init__()
        self.L = L
        self.ch = ch
        self.use_attn = use_attn
        self.pad = kernel // 2
        self.in_conv = nn.Conv2d(1, ch, kernel, padding=0)
        self.blocks = nn.ModuleList([ResBlock2D(ch, kernel=kernel) for _ in range(depth)])
        if use_attn:
            self.qkv = nn.Linear(ch, ch * 3, bias=False)
            self.proj = nn.Linear(ch, ch)
            self.attn_norm = nn.LayerNorm(ch)
        self.final_norm = nn.LayerNorm(ch)
        self.head_re = nn.Linear(ch, ch)
        self.head_im = nn.Linear(ch, ch)

    def forward(self, s):
        B = s.shape[0]
        L = self.L
        x = s.view(B, 1, L, L)
        x = F.pad(x, (self.pad, self.pad, self.pad, self.pad), mode="circular")
        x = self.in_conv(x)
        for blk in self.blocks:
            x = blk(x)
        h = x.flatten(2).transpose(1, 2)
        if self.use_attn:
            hn = self.attn_norm(h)
            q, k, v = self.qkv(hn).chunk(3, dim=-1)
            H = 4
            d = self.ch // H
            q = q.view(B, L * L, H, d).transpose(1, 2)
            k = k.view(B, L * L, H, d).transpose(1, 2)
            v = v.view(B, L * L, H, d).transpose(1, 2)
            att = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * (d ** -0.5), dim=-1)
            out = torch.matmul(att, v).transpose(1, 2).reshape(B, L * L, self.ch)
            h = h + self.proj(out)
        h = F.gelu(self.final_norm(h))
        a = self.head_re(h)
        b = self.head_im(h)
        abs_a = torch.sqrt(a * a + 1e-12)
        sgn_a = a / abs_a
        u = torch.exp(-2.0 * abs_a)
        cr = 0.5 * (1.0 + u) * torch.cos(b)
        ci = 0.5 * sgn_a * (1.0 - u) * torch.sin(b)
        re = (abs_a + 0.5 * torch.log(cr * cr + ci * ci + 1e-12)).sum(dim=(1, 2)) / math.sqrt(self.ch)
        im = torch.atan2(ci, cr).sum(dim=(1, 2))
        return re, im


def log_psi_unrotated(model: CircularResNetAttnNQS, spins: torch.Tensor, lattice: str):
    """Exact log-wavefunction (re, im) in the unrotated computational spin basis {-1, +1}^N."""
    re, im = model(spins)
    L = model.L
    device = spins.device
    if lattice == "triangular":
        _, sub = build_triangular_j1(L)
        sub_f = sub.to(device=device, dtype=im.dtype)
        gauge_phase = (math.pi / 3.0) * (spins * sub_f.unsqueeze(0)).sum(dim=1)
        return re, im + gauge_phase
    elif lattice == "square":
        b_mask = torch.tensor(
            [((i // L) + (i % L)) % 2 for i in range(L * L)],
            device=device,
            dtype=im.dtype,
        )
        n_up_b = ((spins > 0).to(im.dtype) * b_mask.unsqueeze(0)).sum(dim=1)
        marshall_phase = math.pi * (n_up_b % 2.0)
        return re, im + marshall_phase
    else:
        raise ValueError(f"Unsupported lattice: {lattice}")


def load_npz_weights(model: nn.Module, npz_path: pathlib.Path, device: torch.device):
    """Load model parameters strictly from code-free NumPy .npz (allow_pickle=False)."""
    data = np.load(npz_path, allow_pickle=False)
    sd = {k: torch.from_numpy(data[k]).to(device) for k in data.files if k in model.state_dict()}
    missing, unexpected = model.load_state_dict(sd, strict=True)
    assert not missing and not unexpected, f"State dict mismatch: missing={missing}, unexpected={unexpected}"


@torch.no_grad()
def mcmc_exchange(model, spins, prop_edges, n_sweeps: int, eval_chunk: int = 16384):
    B, N = spins.shape
    eval_chunk = max(256, min(eval_chunk, (eval_chunk * 144) // max(N, 1)))
    device = spins.device
    edges = prop_edges.to(device)
    n_e = edges.shape[0]
    b_idx = torch.arange(B, device=device)

    def eval_la(x):
        return torch.cat([model(x[i : i + eval_chunk])[0] for i in range(0, x.shape[0], eval_chunk)], dim=0)

    cur_la = eval_la(spins)
    total_acc, total_prop = 0, 0
    for _ in range(n_sweeps):
        e_idx = torch.randint(0, n_e, (B,), device=device)
        u, v = edges[e_idx, 0], edges[e_idx, 1]
        diff = spins[b_idx, u] != spins[b_idx, v]
        if not diff.any():
            continue
        active = torch.nonzero(diff, as_tuple=False).squeeze(1)
        prop = spins[active].clone()
        ar = torch.arange(active.shape[0], device=device)
        ua, va = u[active], v[active]
        tmp = prop[ar, ua].clone()
        prop[ar, ua] = prop[ar, va]
        prop[ar, va] = tmp
        prop_la = eval_la(prop)
        accept = torch.log(torch.rand_like(prop_la)) < 2.0 * (prop_la - cur_la[active])
        acc_idx = active[accept]
        if acc_idx.numel() > 0:
            spins[acc_idx] = prop[accept]
            cur_la[acc_idx] = prop_la[accept]
        total_acc += int(acc_idx.numel())
        total_prop += int(active.numel())
    return spins, total_acc / max(total_prop, 1)


@torch.no_grad()
def local_energy(model, spins, lattice: str, L: int, J2: float, eval_chunk: int = 24576):
    """Exact local energy of H = sum_<i,j> S_i.S_j + J2 sum_<<i,j>> S_i.S_j in the
    unrotated basis using log_psi_unrotated (equiv. to rotated gauge H_U on raw model)."""
    B, N = spins.shape
    eval_chunk = max(256, min(eval_chunk, (eval_chunk * 144) // max(N, 1)))
    device = spins.device
    la0_l, ph0_l = [], []
    for i in range(0, B, eval_chunk):
        la, ph = model(spins[i : i + eval_chunk])
        la0_l.append(la); ph0_l.append(ph)
    la0 = torch.cat(la0_l, dim=0)
    ph0 = torch.cat(ph0_l, dim=0)

    if lattice == "triangular":
        j1, sub = build_triangular_j1(L)
        j1, sub = j1.to(device), sub.to(device)
        e_re = 0.25 * (spins[:, j1[:, 0]] * spins[:, j1[:, 1]]).sum(dim=1)
        e_im = torch.zeros_like(e_re)
        b_idx, e_idx = torch.nonzero(spins[:, j1[:, 0]] != spins[:, j1[:, 1]], as_tuple=True)
        M = b_idx.shape[0]
        for start in range(0, M, eval_chunk):
            end = min(start + eval_chunk, M)
            bb, ee = b_idx[start:end], e_idx[start:end]
            s_flip = spins[bb].clone()
            ar = torch.arange(end - start, device=device)
            uu, vv = j1[ee, 0], j1[ee, 1]
            su_orig = s_flip[ar, uu].clone()
            s_flip[ar, uu] = -s_flip[ar, uu]
            s_flip[ar, vv] = -s_flip[ar, vv]
            la1, ph1 = model(s_flip)
            exp_d = 0.5 * torch.exp(torch.clamp(la1 - la0[bb], max=20.0))
            d_ph = (ph1 - ph0[bb]) + (2.0 * math.pi / 3.0) * (sub[vv] - sub[uu]).to(ph1.dtype) * su_orig
            e_re.index_add_(0, bb, exp_d * torch.cos(d_ph))
            e_im.index_add_(0, bb, exp_d * torch.sin(d_ph))
        return e_re, e_im
    elif lattice == "square":
        j1, j2 = build_square_j1j2(L)
        j1, j2 = j1.to(device), j2.to(device)
        e_re = 0.25 * (spins[:, j1[:, 0]] * spins[:, j1[:, 1]]).sum(dim=1)
        if J2 != 0.0:
            e_re = e_re + 0.25 * J2 * (spins[:, j2[:, 0]] * spins[:, j2[:, 1]]).sum(dim=1)
        e_im = torch.zeros_like(e_re)

        def add_off(edges, coeff):
            if coeff == 0.0:
                return
            b_idx, e_idx = torch.nonzero(spins[:, edges[:, 0]] != spins[:, edges[:, 1]], as_tuple=True)
            M = b_idx.shape[0]
            for start in range(0, M, eval_chunk):
                end = min(start + eval_chunk, M)
                bb, ee = b_idx[start:end], e_idx[start:end]
                s_flip = spins[bb].clone()
                ar = torch.arange(end - start, device=device)
                uu, vv = edges[ee, 0], edges[ee, 1]
                s_flip[ar, uu] = -s_flip[ar, uu]
                s_flip[ar, vv] = -s_flip[ar, vv]
                la1, ph1 = model(s_flip)
                exp_d = coeff * torch.exp(torch.clamp(la1 - la0[bb], max=20.0))
                d_ph = ph1 - ph0[bb]
                e_re.index_add_(0, bb, exp_d * torch.cos(d_ph))
                e_im.index_add_(0, bb, exp_d * torch.sin(d_ph))

        add_off(j1, -0.5)
        add_off(j2, +0.5 * J2)
        return e_re, e_im
    else:
        raise ValueError(f"Unsupported lattice: {lattice}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lattice", required=True, choices=["triangular", "square"])
    ap.add_argument("--L", type=int, required=True)
    ap.add_argument("--J2", type=float, default=0.0)
    ap.add_argument("--ch", type=int, required=True)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--no-attn", action="store_true")
    ap.add_argument("--weights", required=True, help="Path to code-free .npz weight archive")
    ap.add_argument("--chains", type=int, default=2048, help="Number of independent Markov chains")
    ap.add_argument("--samples-per-chain", type=int, default=64, help="Thinned samples per independent chain")
    ap.add_argument("--thin-sweeps", type=int, default=64, help="Exchange proposals per chain between samples")
    ap.add_argument("--burnin-sweeps", type=int, default=0, help="Burn-in proposals (default: max(512, 4*N))")
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    N = args.L * args.L
    burnin = args.burnin_sweeps if args.burnin_sweeps > 0 else max(512, 4 * N)

    wpath = pathlib.Path(args.weights)
    sha256 = hashlib.sha256(wpath.read_bytes()).hexdigest()

    model = CircularResNetAttnNQS(args.L, ch=args.ch, depth=args.depth, use_attn=(not args.no_attn)).to(device)
    load_npz_weights(model, wpath, device)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    if args.lattice == "triangular":
        j1, _ = build_triangular_j1(args.L)
        prop_edges = j1
    else:
        j1, j2 = build_square_j1j2(args.L)
        prop_edges = torch.cat([j1, j2], dim=0)

    g = torch.Generator(device=device).manual_seed(args.seed)
    base = torch.cat([torch.ones(N // 2, device=device), -torch.ones(N // 2, device=device)])
    spins = torch.stack([base[torch.randperm(N, generator=g, device=device)] for _ in range(args.chains)], dim=0)

    torch.manual_seed(args.seed + 1)
    spins, burn_acc = mcmc_exchange(model, spins, prop_edges, n_sweeps=burnin)

    K = args.samples_per_chain
    C = args.chains
    E_mat = np.zeros((K, C), dtype=np.float64)
    Im_mat = np.zeros((K, C), dtype=np.float64)
    accs = []
    for k in range(K):
        spins, acc = mcmc_exchange(model, spins, prop_edges, n_sweeps=args.thin_sweeps)
        accs.append(acc)
        ere, eim = local_energy(model, spins, args.lattice, args.L, args.J2)
        E_mat[k] = (ere.double() / N).cpu().numpy()
        Im_mat[k] = (eim.double() / N).cpu().numpy()

    chain_means = E_mat.mean(axis=0)
    mean_E_per_site = float(chain_means.mean())
    se_indep_chains = float(chain_means.std(ddof=1) / math.sqrt(C))
    mean_Im_per_site = float(Im_mat.mean())

    naive_var_E_per_site = float(E_mat.var(ddof=1))
    var_H_per_site = naive_var_E_per_site * N
    naive_se = math.sqrt(naive_var_E_per_site / (K * C))
    tau_int_eff = (se_indep_chains / max(naive_se, 1e-30)) ** 2
    v_score = var_H_per_site / (mean_E_per_site ** 2)

    h1 = E_mat[: K // 2].mean(axis=0)
    h2 = E_mat[K // 2 : 2 * (K // 2)].mean(axis=0)
    split_means = np.concatenate([h1, h2])
    split_vars = np.concatenate([E_mat[: K // 2].var(axis=0, ddof=1), E_mat[K // 2 : 2 * (K // 2)].var(axis=0, ddof=1)])
    n_half = K // 2
    W = float(split_vars.mean())
    B_var = float(n_half * split_means.var(ddof=1))
    var_hat = ((n_half - 1) / n_half) * W + (1.0 / n_half) * B_var
    r_hat = math.sqrt(var_hat / max(W, 1e-30))

    elapsed = time.time() - t0
    res = {
        "lattice": args.lattice,
        "L": args.L,
        "N": N,
        "J2": args.J2,
        "params": n_params,
        "weights_file": wpath.name,
        "weights_sha256": sha256,
        "seed": args.seed,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "independent_chains": C,
        "samples_per_chain": K,
        "total_samples": C * K,
        "burnin_sweeps": burnin,
        "thin_sweeps": args.thin_sweeps,
        "burnin_acc": round(burn_acc, 4),
        "sample_acc": round(float(np.mean(accs)), 4),
        "E_per_site_SS": mean_E_per_site,
        "SE_per_site_SS_autocorr_corrected": se_indep_chains,
        "E_total_sigma_sigma": mean_E_per_site * 4.0 * N,
        "SE_total_sigma_sigma": se_indep_chains * 4.0 * N,
        "Im_per_site_SS": mean_Im_per_site,
        "var_H_per_site": var_H_per_site,
        "V_score": v_score,
        "tau_int_effective": round(tau_int_eff, 3),
        "gelman_rubin_R_hat": round(r_hat, 6),
        "eval_seconds": round(elapsed, 2),
    }
    print(json.dumps(res, indent=2), flush=True)
    if args.out_json:
        pathlib.Path(args.out_json).write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
