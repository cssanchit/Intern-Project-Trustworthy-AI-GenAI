"""Validate result submissions; structure checks do not verify claims."""
import argparse
import json
import math
from pathlib import Path
import sys


def validate(data, week):
    if not isinstance(data, dict):
        return 'invalid: expected JSON object'
    number = data.get('exercise', data.get('week'))
    if type(number) is not int or number != week:
        return 'invalid: exercise does not match filename'
    if data.get('status') not in ('in_progress', 'completed', 'blocked'):
        return 'invalid: status must be in_progress, completed or blocked'
    for field in ('experiment', 'intuition', 'reflection', 'evidence'):
        if field in data and not isinstance(data[field], str):
            return f'invalid: {field} must be text'
    results = data.get('results', {})
    if not isinstance(results, dict):
        return 'invalid: results must be an object'
    if any(not isinstance(k, str) or isinstance(v, bool) or not isinstance(v, (int, float, str)) for k, v in results.items()):
        return 'invalid: result values must be numbers or strings'
    return data['status'].replace('_', ' ')



def finite_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("non-finite number")
    return result


def parse_report(text, week):
    try:
        data = json.loads(text, parse_float=finite_float, parse_constant=lambda x: (_ for _ in ()).throw(ValueError('non-finite number')))
        return validate(data, week), data
    except (ValueError, TypeError):
        return 'invalid: malformed JSON', None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--track', type=int, choices=(8, 12), default=12)
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    students = root / 'students'
    folders = sorted(p for p in students.iterdir() if p.is_dir()) if students.is_dir() else []
    legacy = root / 'submissions'
    if legacy.is_dir():
        folders.append(legacy)
    if not folders:
        print('No journal entries yet.')
    failed = False
    for folder in folders:
        print(folder.relative_to(root))
        for week in range(1, args.track + 1):
            path = folder / f'exercise-{week:02}.json'
            if not path.exists():
                path = folder / f'week-{week:02}.json'
            status = parse_report(path.read_text(encoding='utf-8'), week)[0] if path.is_file() else 'not started'
            print(f'exercise {week:02}: {status}')
            failed |= status.startswith('invalid')
    return int(failed)

if __name__ == '__main__':
    sys.exit(main())
