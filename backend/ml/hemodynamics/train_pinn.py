"""Train the stenosis PINN (physics loss only, optionally plus CFD data).

    python -m ml.hemodynamics.train_pinn --iters 20000            # GPU: ~20-40 min
    python -m ml.hemodynamics.train_pinn --iters 300 --quick      # smoke test on CPU

Optional data term: ``--cfd-csv`` with columns ``severity,log_re,dp_hat`` — dimensionless
pressure drops measured from full CFD (e.g. SimVascular results in the Vascular Model
Repository, see docs/DATASETS.md). Physics alone gives a plausible answer; CFD data
anchors it to reality.

The script reports the error against the analytical Poiseuille solution (severity 0),
which is the minimum sanity check before using the weights in the app.
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import torch

from app.config import get_settings
from app.services.hemodynamics.pinn import (LOG_RE_RANGE, Z_HALF, StenosisPINN,
                                            dimensionless_pressure_drop, loss_fn)


def poiseuille_drop(log_re: float) -> float:
    """Analytical dimensionless drop over the domain for a straight tube: 8/Re per unit length."""
    return 8.0 / (10 ** log_re) * (2 * Z_HALF)


def poiseuille_error(model: StenosisPINN) -> float:
    errs = []
    for lr in torch.linspace(LOG_RE_RANGE[0], LOG_RE_RANGE[1], 5).tolist():
        pred = dimensionless_pressure_drop(model, 0.0, lr)
        ref = poiseuille_drop(lr)
        errs.append(abs(pred - ref) / ref)
    return float(sum(errs) / len(errs))


def load_cfd(path: Path | None):
    if not path:
        return None
    rows = list(csv.DictReader(path.open()))
    t = lambda k: torch.tensor([float(r[k]) for r in rows], dtype=torch.float32)
    return t("severity"), t("log_re"), t("dp_hat")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iters", type=int, default=20000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--width", type=int, default=96)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--n-interior", type=int, default=4096)
    ap.add_argument("--cfd-csv", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--quick", action="store_true", help="small batch for smoke tests")
    args = ap.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    model = StenosisPINN(args.width, args.depth).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.iters)
    cfd = load_cfd(args.cfd_csv)
    n_int = 512 if args.quick else args.n_interior
    out = args.out or get_settings().models_dir / get_settings().pinn_checkpoint

    t0 = time.time()
    history = []
    for it in range(1, args.iters + 1):
        losses = loss_fn(model, n_interior=n_int, n_boundary=n_int // 4, device=device)
        total = losses["total"]
        if cfd is not None:
            s, lr_, dp = (x.to(device) for x in cfd)
            from app.services.hemodynamics.pinn import Z_HALF as Z
            zeros = torch.zeros_like(s)
            _, _, p_in = model(zeros, torch.full_like(s, -Z), s, lr_)
            _, _, p_out = model(zeros, torch.full_like(s, Z), s, lr_)
            total = total + 10.0 * ((p_in - p_out - dp) ** 2).mean()
        opt.zero_grad()
        total.backward()
        opt.step()
        sched.step()
        history.append(float(total))
        if it % max(1, args.iters // 20) == 0 or it == 1:
            print(f"iter {it:6d}  loss {float(total):.4e}  pde {float(losses['pde']):.3e}  "
                  f"inlet {float(losses['inlet']):.3e}  ({time.time() - t0:.0f}s)", flush=True)

    model.eval().cpu()
    err = poiseuille_error(model)
    print(f"Mean relative error vs Poiseuille (severity 0): {err:.1%}")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(),
                "config": {"width": args.width, "depth": args.depth},
                "metrics": {"poiseuille_rel_error": err, "final_loss": history[-1],
                            "iters": args.iters, "used_cfd_data": cfd is not None}}, out)
    print(f"Saved {out}")
    if err > 0.25:
        print("WARNING: error above 25% — train longer before using these weights in the app.")
    return history, err


if __name__ == "__main__":
    main()
