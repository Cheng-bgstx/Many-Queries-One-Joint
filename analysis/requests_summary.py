"""Summarize paired changes on the original, disjoint image streams.

A sample strip uses the lower central signed change for Llama. The median
statistic still averages the two middle observations for even sample sizes.
"""
from pathlib import Path
from statistics import median
import csv, gzip, json

FILE = Path(__file__).with_name('edge_scores.csv.gz')
MODEL = ('qwen2.5-3b', 'llama3.1-8b', 'qwen3-8b')
DOMAIN = ('celeba', 'cub', 'sun', 'awa2')


def summarize():
    arms = [m + suffix for m in MODEL for suffix in ('_expand', '_dist')]
    scores = {d: {a: {} for a in arms} for d in DOMAIN}
    with gzip.open(FILE, 'rt') as f:
        for row in csv.DictReader(f):
            d, a = row['domain'], row['arm']
            if a not in arms or row['mode'] != 'sdxl-turbo' or row['disjoint'] != '1':
                continue
            if int(row['n']) != (500 if d == 'celeba' else 250):
                continue
            i = int(row['edge'])
            assert i not in scores[d][a]
            scores[d][a][i] = float(row['ex'])
    summary = {}
    for d, data in scores.items():
        eligible = set(data[arms[0]])
        assert all(set(x) == eligible for x in data.values())
        summary[d] = {}
        for m in MODEL:
            a, b = data[m+'_expand'], data[m+'_dist']
            delta = {i: b[i] - a[i] for i in sorted(eligible)}
            order = sorted(eligible, key=lambda i: (delta[i], i))
            i = order[(len(order)-1)//2]
            summary[d][m] = dict(n=len(order), wins=sum(v < 0 for v in delta.values()),
                                 median=median(delta.values()), example=i, change=delta[i],
                                 changes=list(delta.items()))
    return summary


if __name__ == '__main__':
    print(json.dumps(summarize(), indent=2, allow_nan=False))
