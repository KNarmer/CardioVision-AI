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
from app.services.hemodynamics.pinn import (StenosisPINN, loss_fn, passes_validation,
                                            validation_metrics)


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
    metrics = validation_metrics(model)
    ok = passes_validation(metrics)
    print(f"Poiseuille (severity 0) mean relative error: {metrics['poiseuille_rel_error']:.1%}")
    print(f"Excess drop / Young-Tsai at severity 0.5: {metrics['young_tsai_ratio_min']:.2f}"
          f" .. {metrics['young_tsai_ratio_max']:.2f}  (pass band 0.4 .. 2.5)")
    metrics.update(final_loss=history[-1], iters=args.iters, used_cfd_data=cfd is not None, validated=ok)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": {"width": args.width, "depth": args.depth},
                "metrics": metrics}, out)
    print(f"Saved {out}")
    print("Validation PASSED - the app will use these weights." if ok else
          "Validation NOT passed - the app keeps using the lumped model. Train longer or add CFD data.")
    return history, metrics


if __name__ == "__main__":
    main()
