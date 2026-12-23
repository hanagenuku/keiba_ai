"""yugami/CRITERIA.md の測定。python -m yugami.evaluate history.db keiba.db"""
import json
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.features import yugami as Y
from src.product import tickets as T

hist, keiba = sys.argv[1:3]
x = Y.tag_frame(Y.load_history(hist))
ok = Y.eligible(x).to_numpy()
e = x[ok].reset_index(drop=True)
e['m'] = (e.date.dt.year - 2023) * 12 + e.date.dt.month - 1
u, _ = Y.residuals(e)
pool = e.popularity.between(Y.POP_LO, Y.POP_HI).to_numpy()
names, idx = [], []
for nm, i in Y.signal_masks(e):
    i = i[pool[i]]
    if len(i) >= Y.MIN_N:
        names.append(nm)
        idx.append(i)
ptr = np.r_[0, np.cumsum([len(i) for i in idx])]
X = sp.csr_matrix((np.ones(ptr[-1], np.float32), np.concatenate(idx), ptr), shape=(len(names), len(e)))
m, nm_ = e.m.to_numpy(), e.m.max() + 1
Mo = sp.csr_matrix((np.ones(len(e)), (np.arange(len(e)), m)), shape=(len(e), nm_))
N = (X @ Mo).toarray()
print('表の母集団', int(pool.sum()), '条件', len(names))
ARMS = [(l, r) for l in ('L10', 'L30', 'T3') for r in ('D', 'DP')]
LP = {'L10': (10, 0.), 'L30': (30, 0.), 'T3': (10 ** 6, 3.)}
cand = e.popularity.between(4, 9).to_numpy()
pay = e.fukusho_payout.where(e.place <= 3, 0.).fillna(0.).to_numpy(float)
top = (e.place <= 3).to_numpy(float)
START = (2024 - 2023) * 12 + 3
SPLIT = (2025 - 2023) * 12 + 9


_c = X.tocsc()
ROWS = [np.flatnonzero(m == t) for t in range(nm_)]
XM = [_c[:, r].tocsr() for r in ROWS]


def flags(u, lists=tuple(LP), start=START):
    U = (X @ sp.csr_matrix((u, (np.arange(len(e)), m)), shape=(len(e), nm_))).toarray()
    sd = u[pool].std()
    out = {k: np.zeros(len(e), np.int8) for k in LP}
    for t in range(start, nm_):
        n, s = N[:, t - 12:t].sum(1), U[:, t - 12:t].sum(1)
        # 期間の水準差を引く
        w = pool & (m >= t - 12) & (m < t)
        s = s - n * u[w].mean()
        rows = ROWS[t]
        for k in lists:
            kk, mt = LP[k]
            up, dn, _ = Y.pick_lists(names, n, s, sd, kk, mt)
            a = np.asarray(XM[t][up].sum(0)).ravel() > 0 if up else np.zeros(len(rows), bool)
            b = np.asarray(XM[t][dn].sum(0)).ravel() > 0 if dn else np.zeros(len(rows), bool)
            out[k][rows] = a.astype(int) - b.astype(int)
    return out


rid = e.race_id.astype('category').cat.codes.to_numpy()
ci = np.flatnonzero(cand & (m >= START))


def choose(key):
    o = ci[np.lexsort((e.horse_num.to_numpy()[ci], e.popularity.to_numpy()[ci], key[ci], rid[ci]))]
    r = rid[o]
    first = np.r_[True, r[1:] != r[:-1]]
    rank = np.arange(len(o)) - np.maximum.accumulate(np.where(first, np.arange(len(o)), 0))
    return o[rank < 2]


def key(fl, rule):
    return np.where(fl < 0, 1, np.where((fl > 0) & (rule == 'DP'), -1, 0))


base = choose(np.zeros(len(e)))


def stats(sel, lo, hi, p=pay, t=top):
    s = sel[(m[sel] >= lo) & (m[sel] < hi)]
    return p[s].mean(), 100 * t[s].mean(), len(s)


fl = flags(u)
sel = {(l, r): choose(key(fl[l], r)) for l, r in ARMS}
b1, b2 = stats(base, START, SPLIT), stats(base, SPLIT, nm_)
print('元 探索', np.round(b1, 2), '確認', np.round(b2, 2))
ex = {}
for a in ARMS:
    s = stats(sel[a], START, SPLIT)
    ex[a] = s[0] - b1[0]
    print('探索', a, '回収差', round(s[0] - b1[0], 2), '3着内差', round(s[1] - b1[1], 2), '入替', round(100 * len(np.setdiff1d(sel[a], base)) / len(base), 1), '%')
best = max(ARMS, key=lambda a: ex[a])
s2 = stats(sel[best], SPLIT, nm_)
d_pay, d_top = s2[0] - b2[0], s2[1] - b2[1]
C, B = sel[best][m[sel[best]] >= SPLIT], base[m[base] >= SPLIT]
new, old = np.setdiff1d(C, B), np.setdiff1d(B, C)
day = e.date.astype('int64').to_numpy()
ds = np.unique(day[B])
f = pd.DataFrame({'d': np.r_[day[C], day[B]], 'v': np.r_[pay[C], -pay[B]]}).groupby('d').v.sum().reindex(ds).to_numpy()
c = pd.Series(1, index=day[B]).groupby(level=0).sum().reindex(ds).to_numpy()
rng = np.random.default_rng(20261224)
bs = [f[i].sum() / c[i].sum() for i in (rng.integers(0, len(ds), len(ds)) for _ in range(4000))]
cell = e.assign(b=pd.cut(e.n, [7, 10, 13, 16, 18], labels=False)).groupby(['m', 'popularity', 'b']).ngroup().to_numpy()
order = np.argsort(cell, kind='stable')
null = []
for _ in range(200):
    q = np.lexsort((rng.random(len(e)), cell))
    pi = np.empty(len(e), int)
    pi[order] = q
    s = choose(key(flags(u[pi], (best[0],), SPLIT)[best[0]], best[1]))
    null.append(stats(s, SPLIT, nm_, pay[pi])[0] - stats(base, SPLIT, nm_, pay[pi])[0])
null = np.array(null)
P = (1 + (null >= d_pay).sum()) / 201
inj = pay.copy()
inj[new] += 20
injd = stats(sel[best], SPLIT, nm_, inj)[0] - stats(base, SPLIT, nm_, inj)[0] - d_pay
print('\n選んだ腕', best)
print('確認 複勝回収', round(b2[0], 2), '→', round(s2[0], 2), '差', round(d_pay, 2), 'CI', np.quantile(bs, [.025, .975]).round(2), 'P', round(P, 3), '帰無平均', null.mean().round(3), 'sd', null.std().round(2))
print('確認 3着内率', round(b2[1], 2), '→', round(s2[1], 2), '差', round(d_top, 2))
print('外した馬 N', len(old), '回収', pay[old].mean().round(1), '3着内', (100 * top[old].mean()).round(1), '/ 入れた馬', len(new), pay[new].mean().round(1), (100 * top[new].mean()).round(1))
print('対照群B 実際', round(injd, 4), '期待', round(20 * len(new) / len(C), 4))

# 測定2
import sqlite3
k = sqlite3.connect(keiba)
rp = pd.read_sql('select race_id,date,horse_num,popularity,rl_rank,tansho_odds,fuku_prob from race_predictions', k)
dv = pd.read_sql("select race_id,bet_type,combo,payout from race_dividends where bet_type in('umaren','wide','sanrenpuku')", k)
sc = set(map(tuple, pd.read_sql("select distinct race_id,horse_num from odds_snapshots where is_scratched=1", k).itertuples(index=False)))
D = {}
for r, t, cb, p in dv.itertuples(index=False):
    D.setdefault((r, t), {})[tuple(sorted(map(int, cb.split('-'))))] = p
flm = dict(zip(zip(e.race_id, e.horse_num.astype(int)), fl[best[0]]))
known = set(e.race_id)
tot = {a: {t: [0, 0, 0] for t in ('umaren', 'wide', 'sanrenpuku')} for a in ('元', '新')}
nr = ch = 0
orig = T._partner_candidates
for r, g in rp.groupby('race_id'):
    if r not in known or (r, 'umaren') not in D or (r, 'wide') not in D:
        continue
    hs = [{'n': int(a.horse_num), 'rl_rank': int(a.rl_rank) if a.rl_rank == a.rl_rank else None, 'odds': a.tansho_odds, 'fp': a.fuku_prob} for a in g.itertuples()]
    ax = next((h for h in hs if h['rl_rank'] == 1), None)
    if ax is None or not ax['fp'] or round(100 * ax['fp']) < T.CONF_LIGHT:
        continue
    strong = round(100 * ax['fp']) >= T.CONF_STRONG
    ns, na = (3, 2) if strong else (2, 1)
    base_p = T.split_partners(hs, ax['n'], ns, na)
    # 中穴の候補だけを並べ替える（固め・点数はそのまま）
    c0 = orig(hs, ax['n'])
    kk = lambda n: int(key(np.array([flm.get((r, n), 0)]), best[1])[0])
    ana = sorted([z for z in c0 if T.ANA_ODDS_MIN <= z[2] <= T.ANA_ODDS_MAX], key=lambda z: (kk(z[1]), z[0]))
    rest = [z for z in c0 if not T.ANA_ODDS_MIN <= z[2] <= T.ANA_ODDS_MAX]
    T._partner_candidates = lambda h, a: rest + ana
    try:
        new_p = T.split_partners(hs, ax['n'], ns, na)
    finally:
        T._partner_candidates = orig
    nr += 1
    ch += set(base_p[0]) != set(new_p[0])
    od = {z[1]: z[0] for z in c0}
    for a, (p, so, an) in (('元', base_p), ('新', new_p)):
        p = sorted(p, key=lambda n: od[n])
        for b in T.build_bet_lines(ax['n'], p, so, an, allow_trifecta=False):
            ty = {'馬連': 'umaren', 'ワイド': 'wide', '三連複': 'sanrenpuku'}.get(b['type'])
            if ty is None or (r, ty) not in D:
                continue
            for cb in b['combos']:
                z = tot[a][ty]
                z[0] += 1
                v = 100 if any((r, h) in sc for h in cb) else D[r, ty].get(tuple(sorted(cb)), 0)
                z[1] += v
                z[2] += v > 100
print('\n測定2 レース', nr, '相手が変わる', ch)
R = {}
for a in tot:
    z = np.array(list(tot[a].values()))
    R[a] = z[:, 1].sum() / z[:, 0].sum()
    print(a, {t: (v[0], round(v[1] / v[0], 1), v[2]) for t, v in tot[a].items()}, '計', round(R[a], 2))
g = R['新'] - R['元']
v1, v2, v3 = d_pay > 0 and P < .10, d_top >= -3.0, g >= -2.0
print('判定 ①', v1, '②', v2, 'ガード', v3, '→', '合格' if v1 and v2 and v3 else '不合格')
json.dump({'arm': best, 'explore': {'/'.join(a): v for a, v in ex.items()}, 'confirm': {'base': b2, 'new': s2, 'ci': list(np.quantile(bs, [.025, .975])), 'p': P, 'null_mean': null.mean()}, 'guard': R, 'pass': bool(v1 and v2 and v3)}, open('yugami/result.json', 'w'), ensure_ascii=False, indent=1, default=float)
