"""Compare python_*.mat outputs against matlab_*.mat references.

Arrays are checked in dependency order, so the first FAIL is the place to look.
A value passes when |python - matlab| <= atol + rtol * |matlab| elementwise.
For per-iteration and per-plan arrays the first diverging row is reported.

Usage:
    python parity_compare.py PYTHON_DIR MATLAB_DIR [--atol 1e-9] [--rtol 1e-7]
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ORDER = ["star_target", "K_agent", "K_field", "D_x", "D_y", "agents_ag", "target_ag",
         "K_reg", "rho_target_at_agents", "w", "alpha_iter", "lambda_iter", "velocity_iter",
         "w_seq", "alpha_seq", "lambda_seq", "velocity_seq", "rollout_pos", "rollout_alpha"]
ROWS = {"alpha_iter": "snapshot", "lambda_iter": "snapshot", "velocity_iter": "snapshot",
        "w_seq": "plan", "alpha_seq": "plan", "lambda_seq": "plan", "velocity_seq": "plan",
        "rollout_pos": "rollout step", "rollout_alpha": "rollout step"}


def compare_file(py_path, ml_path, atol, rtol):
    py, ml = loadmat(py_path), loadmat(ml_path)
    print(f"\n=== {py_path.stem.replace('python_', '')} "
          f"(MATLAB {str(ml.get('matlab_version', ['?'])[0]).strip()}) ===")
    failed = False
    for key in ORDER:
        if key not in py and key not in ml:
            continue
        if key not in py or key not in ml:
            print(f"FAIL {key:22s} present only in {'python' if key in py else 'matlab'}")
            failed = True
            continue
        a, b = np.asarray(py[key], float), np.asarray(ml[key], float)
        if a.shape != b.shape:
            if a.size == b.size and np.squeeze(a).shape == np.squeeze(b).shape:
                a, b = np.squeeze(a), np.squeeze(b)
            else:
                print(f"FAIL {key:22s} shape python {a.shape} vs matlab {b.shape}")
                failed = True
                continue
        err = np.abs(a - b)
        scale = float(np.max(np.abs(b))) if b.size else 0.0
        ok = bool(np.all(err <= atol + rtol * np.abs(b)))
        max_err = float(err.max()) if err.size else 0.0
        rel = max_err / scale if scale > 0 else max_err
        line = (f"{'PASS' if ok else 'FAIL'} {key:22s} shape {str(b.shape):14s} "
                f"max abs {max_err:.3e}  scale {scale:.3e}  max abs/scale {rel:.3e}")
        if not ok and key in ROWS:
            bad = np.any((err > atol + rtol * np.abs(b)).reshape(b.shape[0], -1), axis=1)
            line += f"  first bad {ROWS[key]} index {int(np.argmax(bad))} (zero-based)"
        print(line)
        failed |= not ok
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("python_dir", type=Path)
    parser.add_argument("matlab_dir", type=Path)
    parser.add_argument("--atol", type=float, default=1e-9)
    parser.add_argument("--rtol", type=float, default=1e-7)
    args = parser.parse_args()
    py_paths = sorted(args.python_dir.glob("python_*.mat"))
    if not py_paths:
        raise SystemExit(f"No python_*.mat files in {args.python_dir}")
    failed = []
    for py_path in py_paths:
        ml_path = args.matlab_dir / py_path.name.replace("python_", "matlab_")
        if not ml_path.exists():
            print(f"\nMISSING {ml_path}")
            failed.append(py_path.stem)
            continue
        if compare_file(py_path, ml_path, args.atol, args.rtol):
            failed.append(py_path.stem)
    print(f"\n{len(py_paths) - len(failed)}/{len(py_paths)} fixtures passed"
          + (f"; failed: {', '.join(failed)}" if failed else ""))
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
