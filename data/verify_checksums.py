"""Verify that re-acquired Sentinel-2 windows are identical to the ones used in the paper.

Compares the SHA-1 of every data/s2_windows/<REGION>/<window_id>.png with the value stored in
data/s2_windows/manifest.csv. Usage:  python data/verify_checksums.py
"""
import csv
import hashlib
import sys
from pathlib import Path

D = Path(__file__).resolve().parent / 's2_windows'
ok = bad = missing = 0
for r in csv.DictReader(open(D / 'manifest.csv')):
    if r['status'] not in ('ok', 'exists') or not r['sha1']:
        continue
    p = D / r['region'] / f"{r['window_id']}.png"
    if not p.exists():
        missing += 1; continue
    if hashlib.sha1(p.read_bytes()).hexdigest() == r['sha1']:
        ok += 1
    else:
        bad += 1; print('MISMATCH', r['window_id'])
print(f'identical: {ok}  different: {bad}  missing: {missing}')
sys.exit(1 if bad else 0)
