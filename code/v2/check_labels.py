"""Check the benchmark's conditioning sets and exact target weights."""
import json
import numpy as np
from core import labels, ev_of, DOMAIN
from layout import PROTOCOL


def main():
    tr = labels('train')
    count = 0
    for split in ('validation', 'test'):
        for edge in json.loads((PROTOCOL / DOMAIN / f'edges_{split}.json').read_text()):
            ev = ev_of(edge)
            selected = tr[np.all(tr[:, list(ev)] == list(ev.values()), axis=1)]
            if len(selected) != edge['support'] or selected[:, edge['refinement_factor']].mean() != edge['q_r1']:
                raise ValueError(f"{DOMAIN} {split} edge {edge['id']} differs from protocol. Check labels and split.")
            count += 1
    print(f'{DOMAIN}: verified {count} conditioning set sizes and target refinement rates')


if __name__ == '__main__':
    main()
