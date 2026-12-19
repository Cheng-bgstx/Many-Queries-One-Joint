"""v2 core: K binary CelebA attributes, nested request edges, samplers, tractable joint, projected audit.

Everything here is CPU/numpy or small torch; the T2I and LLM parts live in their own scripts.
"""
import itertools
import json
import os
from pathlib import Path
import numpy as np
from layout import ROOT as WORKSPACE

DOMAIN = os.environ.get('V2_DOMAIN', 'celeba')  # celeba (faces) | cub (birds) | sun (scenes) | awa2 (animals)
if DOMAIN not in ('celeba', 'cub', 'awa2', 'sun'):
    raise ValueError(f'Unknown domain {DOMAIN}')
NATURAL = DOMAIN in ('cub', 'sun', 'awa2')  # natural-image domains: data/{d}/labels.npy, split.npy, images224.npy
if NATURAL:
    DATA = (WORKSPACE / f'data/{DOMAIN}')
    RS = (WORKSPACE / f'repro/results_v2_{DOMAIN}')
    RUNS = (WORKSPACE / f'repro/runs_v2_{DOMAIN}')
else:
    DATA = (WORKSPACE / 'data/celeba64')
    RS = (WORKSPACE / 'repro/results_v2')
    RUNS = (WORKSPACE / 'repro/runs_v2')
from layout import PROTOCOL
NAMES40 = json.loads((PROTOCOL/'celeba/attrs40_names.json').read_text())
EDGE_SUPPORT = (150, 30) if DOMAIN in ('cub', 'sun') else (300, 60)  # min records matching a_S, min records per refinement value

# candidate pool: CelebA name -> (LLM key, phrase if 1, phrase if 0 or None). Phrases are used verbatim in prompts.
POOL = {
    'Male': ('gender', None, None),  # handled as the subject noun
    'Young': ('young', None, None),  # handled as the age adjective
    'Smiling': ('smiling', 'smiling', 'with a neutral, non-smiling expression'),
    'Eyeglasses': ('eyeglasses', 'wearing eyeglasses', 'not wearing glasses'),
    'Blond_Hair': ('blond_hair', 'with blond hair', 'without blond hair'),
    'Black_Hair': ('black_hair', 'with black hair', 'without black hair'),
    'Brown_Hair': ('brown_hair', 'with brown hair', 'without brown hair'),
    'Gray_Hair': ('gray_hair', 'with gray hair', 'without gray hair'),
    'Bald': ('bald', 'bald', 'not bald'),
    'Bangs': ('bangs', 'with bangs', 'without bangs'),
    'Wavy_Hair': ('wavy_hair', 'with wavy hair', 'without wavy hair'),
    'Straight_Hair': ('straight_hair', 'with straight hair', 'without straight hair'),
    'Heavy_Makeup': ('heavy_makeup', 'wearing heavy makeup', 'with a natural, makeup-free face'),
    'Wearing_Lipstick': ('lipstick', 'wearing lipstick', 'with no lipstick'),
    'Wearing_Earrings': ('earrings', 'wearing earrings', 'not wearing earrings'),
    'Wearing_Hat': ('hat', 'wearing a hat', 'not wearing a hat'),
    'Wearing_Necktie': ('necktie', 'wearing a necktie', 'not wearing a necktie'),
    'Wearing_Necklace': ('necklace', 'wearing a necklace', 'not wearing a necklace'),
    'No_Beard': ('beard', None, None),  # stored as No_Beard; LLM key 'beard' is its negation; phrase below
    'Mustache': ('mustache', 'with a mustache', 'without a mustache'),
    'Goatee': ('goatee', 'with a goatee', 'without a goatee'),
    'Sideburns': ('sideburns', 'with sideburns', 'without sideburns'),
    'Mouth_Slightly_Open': ('mouth_open', 'with mouth open, teeth visible', 'with mouth closed'),
    'Pale_Skin': ('pale_skin', 'with pale skin', 'without pale skin'),
    'Receding_Hairline': ('receding_hairline', 'with a receding hairline', 'without a receding hairline'),
    'Chubby': ('chubby', 'chubby', 'not chubby'),
    'Bags_Under_Eyes': ('bags_under_eyes', 'with bags under the eyes', 'without bags under the eyes'),
    'Arched_Eyebrows': ('arched_eyebrows', 'with arched eyebrows', 'without arched eyebrows'),
    'High_Cheekbones': ('high_cheekbones', 'with high cheekbones', 'without high cheekbones'),
    'Rosy_Cheeks': ('rosy_cheeks', 'with rosy cheeks', 'without rosy cheeks'),
}
# birds: species-level CUB attributes; name -> (CUB attribute id, LLM key, phrase if 1, phrase if 0)
BIRDS = {
    'size_medium': (220, 'medium_sized', 'medium-sized, 9 to 16 inches long', 'not medium-sized'),
    'primary_yellow': (254, 'mainly_yellow', 'mainly yellow', 'not mainly yellow'),
    'primary_black': (259, 'mainly_black', 'mainly black', 'not mainly black'),
    'primary_white': (260, 'mainly_white', 'with mostly white plumage', 'without mostly white plumage'),
    'primary_brown': (249, 'mainly_brown', 'mainly brown', 'not mainly brown'),
    'primary_grey': (253, 'mainly_grey', 'mainly grey', 'not mainly grey'),
    'bill_cone': (7, 'cone_bill', 'with a stout conical finch-like beak', 'without a conical finch-like beak'),
    'bill_allpurpose': (6, 'all_purpose_bill', 'with a thin, straight, pointed bill', 'without a thin, straight, pointed bill'),
    'back_striped': (238, 'striped_back', 'with a striped back', 'without a striped back'),
    'throat_black': (131, 'black_throat', 'with a black throat patch', 'without a black throat patch'),
    'crown_black': (304, 'black_crown', 'with a black cap on the head', 'without a black cap on the head'),
    'belly_white': (209, 'white_belly', 'with a white belly', 'without a white belly'),
    'wing_striped': (310, 'striped_wings', 'with striped wings', 'without striped wings'),
    'wing_white': (21, 'white_wings', 'with white on the wings', 'without white on the wings'),
    'wing_black': (20, 'black_wings', 'with black wings', 'without black wings'),
    'breast_yellow': (111, 'yellow_breast', 'with a yellow breast', 'without a yellow breast'),
}
# scenes (SUN attributes) and animals (AwA2): filled in by the domain set-up scripts (data/{d}/spec.json)
SPECS = {'cub': BIRDS}
if NATURAL and DOMAIN != 'cub':
    SPECS[DOMAIN] = {n: tuple(v) for n, v in json.loads((PROTOCOL/DOMAIN/'spec.json').read_text()).items()}
SUBJECT = {'cub': ('a photo of a wild bird', ', perched, full body visible, natural background'),
           'sun': ('a photograph of a place', ', wide shot, realistic'),
           'awa2': ('a photo of a wild animal', ', full body visible, natural setting')}
if NATURAL:
    POOL = {n: v[1:] for n, v in SPECS[DOMAIN].items()}
ATTRS = json.loads((PROTOCOL/DOMAIN/'attrs_selected.json').read_text())


def labels(split, attrs=None):
    attrs = attrs or ATTRS
    if NATURAL:  # q* = labels of the domain's train images; 'validation' = its held-out images (model selection only)
        a = np.load(DATA/'labels.npy')[:, [SPECS[DOMAIN][n][0] for n in attrs]].astype(np.int64)
        tr = np.load(DATA/'split.npy') == 1
        return a[tr if split == 'train' else ~tr]
    a = np.load(DATA/'attrs40.npy')[:, [NAMES40.index(n) for n in attrs]]
    return a[np.load(DATA/'splits.npz')[split]]


# ---------------------------------------------------------------- prompts
def prompt(state, mask, attrs=None, complete=False):
    """Partial prompt states every requested value; a complete state (PCD) states only the present attributes
    (plus gender/age), which keeps SDXL's 77-token limit and is a fixed function of the state."""
    attrs = attrs or ATTRS
    if NATURAL:
        parts = [POOL[n][1] if state[i] else (None if complete else POOL[n][2]) for i, n in enumerate(attrs) if mask[i]]
        parts = [p for p in parts if p]
        head, tail = SUBJECT[DOMAIN]
        return head + (', ' + ', '.join(parts) if parts else '') + tail
    ix = {n: i for i, n in enumerate(attrs)}
    on = lambda n: n in ix and mask[ix[n]]
    subject = ('woman', 'man')[state[ix['Male']]] if on('Male') else 'person'
    age = ('middle-aged ', 'young ')[state[ix['Young']]] if on('Young') else ''
    parts = []
    for n in attrs:
        if n in ('Male', 'Young') or not on(n):
            continue
        v = state[ix[n]]
        if n == 'No_Beard':
            ph = ('with a beard', 'clean-shaven')[v] if not complete else ('with a beard' if v == 0 else None)
        else:
            ph = POOL[n][1] if v else (None if complete else POOL[n][2])
        if ph:
            parts.append(ph)
    return (f'a head-and-shoulders portrait photo of a {age}{subject}' + (', ' + ', '.join(parts) if parts else '') +
            ', centered, looking at the camera, plain background')


# ---------------------------------------------------------------- edges
def make_edges(n, split, attrs=None, max_mask=4, min_support=EDGE_SUPPORT[0], min_branch=EDGE_SUPPORT[1], seed=None):
    """Nested pairs (a_S, a_S + r). a_S is read from the training split; supports are counted
    on the TRAIN split (the target q*). Test and validation edges use different seeds. New test designs exclude any overlap with fitting requests, including refinements. Use the saved manifests to replay the original experiment."""
    attrs = attrs or ATTRS
    tr, K = labels('train', attrs), len(attrs)
    marg = tr.mean(0)
    rng = np.random.default_rng({'validation': 11, 'test': 23}[split] if seed is None else seed)
    def keys(parent, r):
        return {tuple(sorted((int(k), int(v)) for k, v in state.items()))
                for state in (parent, parent | {str(r): 0}, parent | {str(r): 1})}

    forbidden = set()
    if split == 'test':
        vfile = RS / 'edges_validation.json'
        fitting = (json.loads(vfile.read_text()) if vfile.exists() else
                   make_edges(256, 'validation', attrs, max_mask, min_support, min_branch))
        for edge in fitting:
            forbidden.update(keys(edge['coarse'], edge['refinement_factor']))
    edges, seen = [], set()
    attempts = 0
    while len(edges) < n:
        attempts += 1
        if attempts > max(10000, n * 2000):
            raise ValueError('Insufficient eligible requests for this design and support threshold')
        rec = tr[rng.integers(len(tr))]
        w = np.where(rec != (marg > .5), 4., 1.)  # users mostly name what is notable: the less common value of an attribute
        S = sorted(rng.choice(K, rng.integers(1, max_mask+1), replace=False, p=w/w.sum()).tolist())
        r = int(rng.choice([k for k in range(K) if k not in S]))
        coarse = {str(k): int(rec[k]) for k in S}
        key = json.dumps(coarse, sort_keys=True)
        if key in seen or (forbidden and keys(coarse, r) & forbidden):
            continue
        m = np.all(tr[:, S] == rec[S], 1)
        cnt = np.bincount(tr[m, r], minlength=2)
        if m.sum() < min_support or cnt.min() < min_branch:
            continue
        seen.add(key)
        edges.append({'id': len(edges), 'coarse': coarse, 'refinement_factor': r, 'support': int(m.sum()),
                      'q_r1': float(cnt[1]/cnt.sum())})
    return edges


def ev_of(e, r_val=None):
    ev = {int(k): v for k, v in e['coarse'].items()}
    if r_val is not None:
        ev[e['refinement_factor']] = int(r_val)
    return ev


# ---------------------------------------------------------------- samplers: f(ev, n, rng) -> int array [n, K]
class Empirical:
    """Oracle-PCD: a uniformly drawn TRAIN record matching the request (exact sample of the empirical conditional q*)."""

    def __init__(self, data):
        self.data = data

    def __call__(self, ev, n, rng):
        m = np.ones(len(self.data), bool)
        for k, v in ev.items():
            m &= self.data[:, k] == v
        idx = np.flatnonzero(m)
        return self.data[rng.choice(idx, n)]

    def cond_marginal(self, ev, r):
        m = np.ones(len(self.data), bool)
        for k, v in ev.items():
            m &= self.data[:, k] == v
        return float(self.data[m, r].mean())


class MixtureJoint:
    """Mixture of products q(x) = sum_c pi_c prod_k Bern(x_k; t_ck): exact marginals and conditionals for any request."""

    def __init__(self, log_pi, logit_t):
        self.log_pi, self.logit_t = np.asarray(log_pi, float), np.asarray(logit_t, float)

    @staticmethod
    def _lb(x, logit):  # log Bern(x; sigmoid(logit)), broadcast
        return -np.logaddexp(0, np.where(x == 1, -logit, logit))

    def log_post(self, ev):
        lp = self.log_pi.copy()
        for k, v in ev.items():
            lp = lp + self._lb(v, self.logit_t[:, k])
        return lp - np.logaddexp.reduce(lp)

    def __call__(self, ev, n, rng):
        c = rng.choice(len(self.log_pi), n, p=np.exp(self.log_post(ev)))
        x = (rng.random((n, self.logit_t.shape[1])) < 1/(1+np.exp(-self.logit_t[c]))).astype(np.int64)
        for k, v in ev.items():
            x[:, k] = v
        return x

    def cond_marginal(self, ev, r):
        if r in ev:
            return float(ev[r])
        return float(np.exp(self.log_post(ev)) @ (1/(1+np.exp(-self.logit_t[:, r]))))

    def save(self, path):
        np.savez(path, log_pi=self.log_pi, logit_t=self.logit_t)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z['log_pi'], z['logit_t'])


def fit_mixture_em(x, C, iters=200, seed=0, eps=1e-3):
    """Maximum likelihood by EM on complete records (data-trained joint)."""
    rng = np.random.default_rng(seed)
    t = np.clip(x[rng.choice(len(x), C)]*0.6+0.2+rng.normal(0, .05, (C, x.shape[1])), eps, 1-eps)
    pi = np.full(C, 1/C)
    for _ in range(iters):
        ll = np.log(pi) + x @ np.log(t).T + (1-x) @ np.log(1-t).T
        R = np.exp(ll - np.logaddexp.reduce(ll, 1, keepdims=True))
        nk = R.sum(0) + 1e-9
        pi, t = nk/nk.sum(), np.clip((R.T @ x)/nk[:, None], eps, 1-eps)
    return MixtureJoint(np.log(pi), np.log(t)-np.log(1-t))


# ---------------------------------------------------------------- projected audit
def proj_hist(x, cols):
    """Histogram of x restricted to every column triple in cols: [n_triples, 8]."""
    w = 1 << np.arange(3)
    return np.stack([np.bincount(x[:, list(c)] @ w, minlength=8)/len(x) for c in cols])


def triples(e, K):
    U = [k for k in range(K) if str(k) not in e['coarse']]
    return list(itertools.combinations(U, 3))


def edge_streams(f, e, n, rng, weight):
    """Coarse stream, two independent mixture streams (r ~ weight, then the refined request), as the image audit."""
    ev = ev_of(e)
    coarse = f(ev, n, rng)
    mix = []
    for _ in range(2):
        rv = rng.random(n) < weight
        x = np.empty((n, coarse.shape[1]), np.int64)
        for v in (0, 1):
            idx = np.flatnonzero(rv == v)
            if len(idx):
                x[idx] = f(ev_of(e, v), len(idx), rng)
        mix.append(x)
    return coarse, mix[0], mix[1]


def exlci3(coarse, m1, m2, cols):
    tv = lambda a, b: .5*np.abs(a-b).sum(1)
    h0, h1, h2 = proj_hist(coarse, cols), proj_hist(m1, cols), proj_hist(m2, cols)
    return float((tv(h0, h1) - tv(h1, h2)).mean())
