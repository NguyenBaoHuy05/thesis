"""Audit/select one calibration factor shared by the 16 manuscript GZSL runs.

Objective: equal-weight mean of the per-run best-checkpoint H at each fixed
threshold. A threshold is eligible only when every run contains all 20
evaluations. Older logs contain only config-cal and iteration-winning cal;
their incomplete threshold observations cannot establish a global optimum.

To capture complete curves on future runs, set CODA_GZSL_SWEEP_CSV=1.
This script does not train, alter configs, or edit the manuscript.
"""
import argparse
import csv
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
GRID = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.1, 1.2)
ITERATIONS = set(range(1010, 1201, 10))
PAIR_RE = re.compile(
    r'Iter (\d+): \[@cal=([\d.]+)\] S=([\d.]+)% U=([\d.]+)% H=([\d.]+)% '
    r'\| \[best cal=([\d.]+)\] S=([\d.]+)% U=([\d.]+)% H=([\d.]+)%')


def run_paths(root):
    splits = [('55/5', 'ntu60_xsub_seen55_unseen5'), ('48/12', 'ntu60_xsub_seen48_unseen12'),
              ('110/10', 'ntu120_xsub_seen110_unseen10'), ('96/24', 'ntu120_xsub_seen96_unseen24')]
    paths = []
    for feat in ('star', 'synse', 'xview'):
        for split, task in splits:
            if feat == 'xview':
                task = task.replace('ntu60_xsub', 'ntu60_xview').replace('ntu120_xsub', 'ntu120_xset')
            paths.append((feat, split, root / feat / 'gf_arb' / f'{task}_GZSL_seed1'))
    for protocol in ('xsub', 'xview'):
        for seen, unseen in ((46, 5), (39, 12)):
            task = f'pku51_{protocol}_seen{seen}_unseen{unseen}'
            paths.append(('pku', f'{protocol} {seen}/{unseen}', root / 'pku/gf_arb' / f'{task}_GZSL_seed1'))
    return paths


def observations(directory):
    log = directory / 'run.log'
    text = log.read_text(encoding='utf-8') if log.exists() else ''
    rows = {}
    for match in PAIR_RE.finditer(text):
        it = int(match[1])
        for start in (2, 6):
            cal, s, u, h = map(float, match.group(start, start + 1, start + 2, start + 3))
            rows[cal, it] = (s, u, h)
    curve = directory / 'gzsl_calibration_sweep.csv'
    if curve.exists():
        with curve.open(encoding='utf-8', newline='') as f:
            for row in csv.DictReader(f):
                rows[float(row['calibration_factor']), int(row['iteration'])] = tuple(
                    float(row[key]) for key in ('S', 'U', 'H'))
    return rows, 'Best GZSL Results' in text


def audit(out_root, out_dir):
    runs = [(feat, split, path, *observations(path)) for feat, split, path in run_paths(out_root)]
    details, summaries = [], []
    for cal in GRID:
        highs, complete_runs = [], 0
        for feat, split, path, rows, done in runs:
            points = {it: value for (c, it), value in rows.items() if c == cal and it in ITERATIONS}
            complete = done and set(points) == ITERATIONS
            complete_runs += int(complete)
            best_it = max(points, key=lambda it: points[it][2]) if points else None
            vals = points[best_it] if points else ('', '', '')
            if complete:
                highs.append(vals[2])
            details.append(dict(feature=feat, split=split, calibration_factor=cal,
                                observed_evaluations=len(points), complete=complete,
                                best_observed_iteration=best_it or '', S=vals[0], U=vals[1], H=vals[2],
                                source=str(path)))
        eligible = complete_runs == len(runs)
        summaries.append(dict(calibration_factor=cal, complete_runs=complete_runs,
                              required_runs=len(runs), eligible=eligible,
                              mean_H=sum(highs) / len(highs) if eligible else ''))
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (('observed_thresholds.csv', details), ('global_threshold_coverage.csv', summaries)):
        with (out_dir / name).open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    # A maximum over a partially observed grid is not the global grid optimum.
    if not all(row['eligible'] for row in summaries):
        for row in summaries:
            print(f"cal={row['calibration_factor']:g}: {row['complete_runs']}/{len(runs)} complete runs")
        print('No global threshold selected: complete curves are required for every candidate and run.')
        return None
    best = max(summaries, key=lambda row: (row['mean_H'], -abs(row['calibration_factor'] - 0.75)))
    print(f"Selected common threshold: {best['calibration_factor']:g}; mean H={best['mean_H']:.4f}%")
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out-root', type=Path, default=ROOT / 'runs')
    parser.add_argument('--report-dir', type=Path, default=ROOT / 'calibration_audit')
    args = parser.parse_args()
    audit(args.out_root.resolve(), args.report_dir.resolve())


if __name__ == '__main__':
    main()
