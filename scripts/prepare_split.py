#!/usr/bin/env python3
"""Create or verify the frozen train_val_v1 manifests; metadata only, CPU only."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rtc_sdd.split import (  # noqa: E402
    DEFAULT_DATA_ROOT, DEFAULT_OUTPUT_DIR, DEFAULT_SEED, SplitValidationError,
    prepare_train_val_split,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--val-fraction", default="0.2", help="Exact fraction or decimal; default: 0.2")
    args = parser.parse_args(argv)
    existed = args.output_dir.exists() or args.output_dir.is_symlink()
    try:
        manifest = prepare_train_val_split(args.data_root, args.output_dir,
                                           seed=args.seed, val_fraction=args.val_fraction)
    except (SplitValidationError, OSError, UnicodeError) as error:
        parser.exit(1, f"Split preparation refused: {error}\n")
    report = {
        "status": "verified_existing" if existed else "created",
        "output_dir": str(args.output_dir.absolute()),
        "identity_sha256": manifest["identity_sha256"],
        "counts": manifest["counts"]["new_roles"],
        "val_pair_quotas": manifest["selection"]["val_pair_quotas"],
        "sha256": {name: hashlib.sha256((args.output_dir / name).read_bytes()).hexdigest()
                   for name in (*manifest["outputs"], "manifest.json")},
        "execution": "CPU/stdlib metadata preparation only; no audio read, no GPU workload, no training launched",
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
