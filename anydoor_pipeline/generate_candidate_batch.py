"""Run a deterministic, resumable batch of independently reviewable candidates."""
import argparse
import json
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--count', type=int, default=300)
    parser.add_argument('--seed', type=int, default=20261217)
    args = parser.parse_args()
    if args.count <= 0:
        parser.error('count must be positive')
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    plan_path = output / 'plan.json'
    if plan_path.exists():
        plan = json.loads(plan_path.read_text(encoding='utf-8'))
        if plan['count'] != args.count or plan['seed'] != args.seed:
            parser.error('existing plan has different count or seed')
    else:
        refs = sorted((ROOT / 'data' / 'combined_gwss').glob('*.png'))
        backgrounds = sorted((ROOT / 'data' / 'grape_leaves_bg').glob('*.jpg'))
        if min(len(refs), len(backgrounds)) < args.count:
            parser.error('not enough unique references or backgrounds')
        rng = random.Random(args.seed)
        rng.shuffle(refs)
        rng.shuffle(backgrounds)
        plan = {'count': args.count, 'seed': args.seed,
                'pairs': [{'reference': str(r), 'background': str(b), 'seed': args.seed + i}
                          for i, (r, b) in enumerate(zip(refs, backgrounds), 1)],
                'note': 'Candidates require manual review. Source provenance must be checked before training; keep held-out data real.'}
        write_json(plan_path, plan)

    succeeded = 0
    failed = 0
    for index, pair in enumerate(plan['pairs'], 1):
        run = output / f'attempt-{index:04d}'
        result = run / 'generated_0000.png'
        completed = run / 'outputs.json'
        if result.is_file() and completed.is_file():
            succeeded += 1
        elif run.exists():
            # An incomplete attempt is retained for diagnosis; try a fresh pair.
            failed += 1
        else:
            log = output / f'attempt-{index:04d}.log'
            command = [sys.executable, str(SCRIPT_DIR / 'generate_synthetic.py'),
                       '--reference', pair['reference'], '--background', pair['background'],
                       '--output-dir', str(run), '--placement-scale', '0.12',
                       '--seed', str(pair['seed'])]
            with log.open('w', encoding='utf-8') as stream:
                status = subprocess.run(command, cwd=ROOT, stdout=stream,
                                        stderr=subprocess.STDOUT, check=False).returncode
            if status == 0 and result.is_file() and completed.is_file():
                succeeded += 1
            else:
                failed += 1
        write_json(output / 'status.json', {'requested': args.count, 'completed': succeeded,
                   'failed_attempts': failed, 'last_attempt': index,
                   'updated_utc': datetime.now(timezone.utc).isoformat(),
                   'state': 'complete' if succeeded >= args.count else 'running'})
        print(f'{succeeded}/{args.count} complete; {failed} failed attempts', flush=True)
        if succeeded >= args.count:
            break
    if succeeded < args.count:
        write_json(output / 'status.json', {'requested': args.count, 'completed': succeeded,
                   'failed_attempts': failed, 'updated_utc': datetime.now(timezone.utc).isoformat(),
                   'state': 'insufficient_source_pairs'})
        raise SystemExit('Ran out of unique source pairs before reaching the target.')


if __name__ == '__main__':
    main()
