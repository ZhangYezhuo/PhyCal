"""Shared CSV output and grouped summaries for experiment evaluators."""
from collections import defaultdict
import csv
from pathlib import Path
import statistics as st


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader(); writer.writerows(rows)



def aggregate(rows, keys, metrics):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    result = []
    for key, values in groups.items():
        row = dict(zip(keys, key))
        for m in metrics:
            row[m] = st.mean(v[m] for v in values)
            row[m+'_sd'] = st.stdev(v[m] for v in values) if len(values) > 1 else 0.
        result.append(row)
    return result
