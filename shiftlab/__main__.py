"""Command line entry point. Run from the repository root with python -m shiftlab."""

import argparse
import csv
import json
import sys
from pathlib import Path

from . import __version__
from .analysis import bootstrap, summaries
from .inputs import LIMITS, MANIFEST, TARGETS, TASKS, load_logs, materialize, provenance
from .ranking import budget_size, draw, rank_groups
from .replay import FIELDS, csv_bytes, feature_view, replay, verify

REFERENCE = Path(__file__).resolve().parents[1] / "reference" / "panels.csv"


def parser():
    cli = argparse.ArgumentParser(prog="python -m shiftlab", description=__doc__)
    cli.add_argument("--version", action="version", version=__version__)
    commands = cli.add_subparsers(dest="action", required=True)
    for action, help_text in (
        ("fetch", "Download the pinned logs and verify their SHA-256 digests"),
        ("audit", "Run integrity, alignment and family checks"),
        ("reproduce", "Generate all 2,268 rows, verify the digest and export summaries"),
        ("shortlist", "Draw a label-blind shortlist of old-pass row numbers"),
    ):
        cmd = commands.add_parser(action, help=help_text)
        cmd.add_argument("--data-dir", type=Path, default=Path(".cache/shiftlab"),
                         help="Directory containing the 18 original CSVs")
        cmd.add_argument("--offline", action="store_true", help="Never request a download")
        if action != "fetch":
            cmd.add_argument("--require-prospective", action="store_true",
                             help="Reject sources without item IDs or availability timestamps")
        if action in ("reproduce", "shortlist"):
            cmd.add_argument("--out", type=Path, default=Path("build"), help="Output directory")
        if action == "reproduce":
            cmd.add_argument("--bootstrap", action="store_true",
                             help="Also run 2,000 paired question resamples")
        if action == "shortlist":
            cmd.add_argument("--target", choices=TARGETS, required=True)
            cmd.add_argument("--task", choices=TASKS, required=True)
            cmd.add_argument("--mask", type=int, required=True)
            cmd.add_argument("--budget", type=int, default=10, help="Integer percent")
            cmd.add_argument("--tie", choices=("random", "lowconf"), default="random")
            cmd.add_argument("--seed", type=int, default=20261216)
    check = commands.add_parser("verify", help="Verify an existing output without network or logs")
    check.add_argument("csv", type=Path, nargs="?", default=Path("build/panels.csv"))
    return cli


def check_bytes(data):
    ref = REFERENCE.read_bytes() if REFERENCE.is_file() else None
    return verify(data, ref)


def write_output(directory, files):
    directory.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        path = directory / name
        if path.is_symlink() or path.resolve() == REFERENCE.resolve():
            raise ValueError(f"Unsafe output path: {path}")
        path.write_bytes(data)


def run(args):
    if args.action == "verify":
        print(f"PASS  {args.csv}: {check_bytes(args.csv.read_bytes())}")
        return
    if args.action == "fetch":
        materialize(args.data_dir, args.offline)
        print(f"PASS  {len(MANIFEST['files'])} input hashes in {args.data_dir}")
        return
    report = provenance(args.require_prospective)
    logs = load_logs(args.data_dir, args.offline)
    families = {}
    for task in TASKS:
        for target in TARGETS:
            view = feature_view(logs[task], target)
            families[target] = [r.name for r in view.refs]
    report["reference_order"] = families
    report["verified"] = ["SHA-256 and counts", "gold ordering", "binary flags and flips",
                          "shared checkpoints", "target-family exclusion", "reference uniqueness"]
    for limitation in LIMITS:
        print("RETROSPECTIVE:", limitation, file=sys.stderr)
    if args.action == "audit":
        print(json.dumps(report, indent=2))
        return
    if args.action == "shortlist":
        view = feature_view(logs[args.task], args.target)
        groups = rank_groups(view, args.mask, lowconf=args.tie == "lowconf")
        n = budget_size(sum(view.old), args.budget)
        chosen = draw(groups, n, args.seed)
        fields = ("task", "target_pair", "mask", "budget_pct", "tie", "seed", "row_1based")
        rows = [(args.task, args.target, args.mask, args.budget, args.tie, args.seed, i + 1) for i in chosen]
        write_output(args.out, {"shortlist.csv": csv_bytes(fields, rows)})
        print(f"Wrote {len(rows)} historical item positions to {args.out / 'shortlist.csv'}")
        return

    rows = replay(logs)
    data = csv_bytes(FIELDS, rows)
    digest = check_bytes(data)
    report.update(version=__version__, output_rows=len(rows), sha256=digest,
                  bootstrap=args.bootstrap, matched_reference=True)
    files = {"panels.csv": data, **summaries(rows)}
    if args.bootstrap:
        files["bootstrap.csv"] = bootstrap(logs)
    files["audit.json"] = (json.dumps(report, indent=2) + "\n").encode()
    write_output(args.out, files)
    print(f"PASS  {len(rows):,} rows, SHA-256 {digest}")
    print("Wrote", ", ".join(files), "to", args.out)


def main():
    args = parser().parse_args()
    try:
        run(args)
    except (OSError, ValueError, csv.Error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
