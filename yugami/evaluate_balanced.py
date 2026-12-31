"""yugami/CRITERIA_BALANCED.md の測定。python -m yugami.evaluate_balanced history.db keiba.db"""
import json
import sqlite3
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp

from src.features import yugami as Y
from src.features.pl_rating import PLRatings
from src.product import tickets as T

hist, keiba = sys.argv[1:3]
raw = Y.load_history(hist)
x = Y.tag_frame(raw)
# 能力: 日付順に走り、その日の特徴量を作ってから更新する（障害を含む全走で更新）
con = sqlite3.connect(hist)
al = pd.read_sql("select race_id,date,horse_num,horse_name,place from horse_history where horse_name!='' order by date,race_id,horse_num", con)
r, abl = PLRatings(), {}
for day, g in al.groupby('date', sort=True):
    for rid, q in g.groupby('race_id', sort=False):
        nm = q.horse_name.tolist()
        for n, f in zip(q.horse_num, r.field_features(nm)):
            abl[rid, int(n)] = f['rl_f_pl_rating_rank']
        f = q[q.place.between(1, 98)].sort_values('place')
        r.queue_result(f.horse_name.tolist())
    r.advance_day(day)

e = x[Y.eligible(x)].reset_index(drop=True)
u, _ = Y.residuals(e)
pool = e.popularity.between(Y.POP_LO, Y.POP_HI).to_numpy()
m = ((e.date.dt.year - 2023) * 12 + e.date.dt.month - 1).to_numpy()
idx = [i[pool[i]] for _, i in Y.signal_masks(e)]
idx = [i for i in idx if len(i) >= Y.MIN_N]
X = sp.csr_matrix((np.ones(sum(map(len, idx)), np.float32), np.concatenate(idx), np.r_[0, np.cumsum([len(i) for i in idx])]), shape=(len(idx), len(e)))
nm_ = m.max() + 1
M = lambda v: (X @ sp.csr_matrix((v, (np.arange(len(e)), m)), shape=(len(e), nm_))).toarray()
N, U = M(np.ones(len(e))), M(u)
C = X.tocsc()
START, SPLIT = 15, 33
score = np.full(len(e), np.nan)
for t in range(START, nm_):
    n, s = N[:, t - 12:t].sum(1), U[:, t - 12:t].sum(1)
    w = pool & (m >= t - 12) & (m < t)
    use = n >= Y.MIN_N
    d = np.where(use, (s - n * u[w].mean()) / (n + 2000), 0.)
    rows = np.flatnonzero((m == t) & pool)
    if len(rows):
        sub = C[:, rows]
        score[rows] = (sub.T @ d) / np.maximum(sub.T @ use.astype(float), 1)
e['score'], e['m'] = score, m
e['ab'] = [abl.get((a, int(b)), 99) for a, b in zip(e.race_id, e.horse_num)]
e['pay'] = e.fukusho_payout.where(e.place <= 3, 0.).fillna(0.)
e['top'] = (e.place <= 3) * 100.
a = e[e['popularity'].between(2, 7) & (m >= START)]
b = e[e['popularity'].between(3, 8)].copy()
b['popularity'] -= 1
p = a.merge(b, on=['race_id', 'popularity'], suffixes=('', '_b'))
p = p[p.ab_b <= 5]
F = {'A': p.ab_b < p.ab, 'R': p.score_b > p.score}
F['AR'] = F['A'] & F['R']
print('対象の2頭', len(p), 'レース', p.race_id.nunique())
res = {}
for k, f in F.items():
    q = p[f & (p.m < SPLIT)]
    res[k] = (q.pay_b - q.pay).mean()
    print('探索', k, 'N', len(q), '回収', round(q.pay.mean(), 1), '→', round(q.pay_b.mean(), 1), '差', round(res[k], 2), '3着内', round(q.top.mean(), 1), '→', round(q.top_b.mean(), 1))
best = max(res, key=res.get)
q = p[F[best] & (p.m >= SPLIT)]
d = q.pay_b - q.pay
g = d.groupby(q.date).agg(['sum', 'size'])
rng = np.random.default_rng(20261224)
obs = d.mean()
S, K = g['sum'].to_numpy(), g['size'].to_numpy()
null = (rng.choice([-1, 1], (4000, len(S))) @ S) / K.sum()
bi = rng.integers(0, len(S), (4000, len(S)))
ci = np.quantile(S[bi].sum(1) / K[bi].sum(1), [.025, .975])
P = (1 + (null >= obs).sum()) / 4001
dt = q.top_b.mean() - q.top.mean()
print('\n選んだ腕', best, 'N', len(q), '開催日', len(S))
print('確認 回収', round(q.pay.mean(), 2), '→', round(q.pay_b.mean(), 2), '差', round(obs, 2), 'CI', ci.round(2), 'P', round(P, 4), '帰無', null.mean().round(3), null.std().round(2))
print('確認 3着内', round(q.top.mean(), 2), '→', round(q.top_b.mean(), 2), '差', round(dt, 2), '注入', round((q.pay_b + 20 - q.pay).mean() - obs, 6))

k = sqlite3.connect(keiba)
rp = pd.read_sql('select race_id,horse_num,rl_rank,tansho_odds,fuku_prob from race_predictions', k)
dv = pd.read_sql("select race_id,bet_type,combo,payout from race_dividends where bet_type in('umaren','wide','sanrenpuku')", k)
sc = set(map(tuple, pd.read_sql('select distinct race_id,horse_num from odds_snapshots where is_scratched=1', k).itertuples(index=False)))
D = {}
for rr, t, cb, v in dv.itertuples(index=False):
    D.setdefault((rr, t), {})[tuple(sorted(map(int, cb.split('-'))))] = v
info = {(rr, int(n)): z for rr, n, *z in e[['race_id', 'horse_num', 'ab', 'score', 'pay', 'top']].itertuples(index=False)}


def better(r_, new, old):
    z, w = info.get((r_, new)), info.get((r_, old))
    if not z or not w or z[0] > 5 or not np.isfinite(z[1]) or not np.isfinite(w[1]):
        return False
    return {'A': z[0] < w[0], 'R': z[1] > w[1], 'AR': z[0] < w[0] and z[1] > w[1]}[best]


tot = {s: {t: [0, 0, 0] for t in ('umaren', 'wide', 'sanrenpuku')} for s in ('元', '新')}
nr = ch = 0
sw = []
for rr, g in rp.groupby('race_id'):
    if (rr, 'umaren') not in D or (rr, 'wide') not in D or (rr, 'sanrenpuku') not in D:
        continue
    hs = [{'n': int(h.horse_num), 'rl_rank': int(h.rl_rank) if h.rl_rank == h.rl_rank else None, 'odds': h.tansho_odds, 'fp': h.fuku_prob} for h in g.itertuples()]
    ax = next((h for h in hs if h['rl_rank'] == 1), None)
    if ax is None or not ax['fp'] or round(100 * ax['fp']) < T.CONF_LIGHT:
        continue
    ns, na = (3, 2) if round(100 * ax['fp']) >= T.CONF_STRONG else (2, 1)
    p0, so, an = T.split_partners(hs, ax['n'], ns, na)
    od = {n: o for _, n, o in T._partner_candidates(hs, ax['n'])}
    rk = {n: z for z, n, _ in T._partner_candidates(hs, ax['n'])}
    an2 = list(an)
    for i, old in enumerate(an):
        c = [n for n, o in od.items() if n not in so and n not in an2 and n not in an and T.ANA_ODDS_MIN <= o <= T.ANA_ODDS_MAX
             and 1.0 < o / od[old] <= 1.3 and better(rr, n, old)]
        if c:
            an2[i] = min(c, key=lambda n: (od[n], n))
            sw.append((rr, old, an2[i]))
    nr += 1
    ch += an2 != list(an)
    for s, ana in (('元', list(an)), ('新', an2)):
        pt = sorted(list(so) + ana, key=lambda n: rk[n])
        for bl in T.build_bet_lines(ax['n'], pt, so, ana, allow_trifecta=False):
            ty = {'馬連': 'umaren', 'ワイド': 'wide', '三連複': 'sanrenpuku'}.get(bl['type'])
            if ty:
                z = tot[s][ty]
                for cb in bl['combos']:
                    v = 100 if any((rr, h) in sc for h in cb) else D[rr, ty].get(tuple(sorted(cb)), 0)
                    z[0] += 1
                    z[1] += v
                    z[2] += v > 100
R = {}
print('\nガード レース', nr, '相手が変わる', ch, '入替', len(sw))
for s in tot:
    z = np.array(list(tot[s].values()))
    R[s] = z[:, 1].sum() / z[:, 0].sum()
    print(s, {t: (v[0], round(v[1] / v[0], 1), v[2]) for t, v in tot[s].items()}, '計', round(R[s], 2))
if sw:
    o, n = (np.array([info[a_, c_][2:] for a_, c_ in z]) for z in ([(s[0], s[1]) for s in sw], [(s[0], s[2]) for s in sw]))
    print('入替えた馬 回収/3着内 外', o.mean(0).round(1), '入', n.mean(0).round(1))
v = (bool(obs > 0 and P < .10), bool(dt >= -3.0), bool(R['新'] - R['元'] >= -2.0))
print('判定', v, '合格' if all(v) else '不合格')
json.dump({'arm': best, 'explore': res, 'confirm': {'n': len(q), 'old': q.pay.mean(), 'new': q.pay_b.mean(), 'diff': obs, 'ci': list(ci), 'p': P, 'top_old': q.top.mean(), 'top_new': q.top_b.mean()}, 'guard': R, 'guard_changed': ch, 'pass': all(v)}, open('yugami/result_balanced.json', 'w'), ensure_ascii=False, indent=1, default=float)
