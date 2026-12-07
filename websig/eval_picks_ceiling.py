# -*- coding: utf-8 -*-
"""websig/CRITERIA_PICKS_CEILING.md の測定。

予想家の印（muryou-keiba-ai）に、市場人気で説明できない3着内の情報があるか（天井）。
🔴 採否は決めない。再学習（ADOPTION_STANDARD）の予算を使う価値があるかだけ。
🔴 新しい取得はしない（台帳 data/web_findings_log.json と history.db を読むだけ）。
🔴 本番の data/ には1バイトも書かない。

使い方: python3 websig/eval_picks_ceiling.py
"""
import json
import sqlite3
from collections import Counter, defaultdict

import numpy as np

LEDGER = 'data/web_findings_log.json'
HIST = 'data/history.db'
MARKS = ('◎', '○', '▲', '△', '☆', '消')
POS = ('◎', '○', '▲', '△', '☆')
KFOLD = 5
SHUFFLE = 200
SEED = 20261207
INJECT = 0.20
POP_BINS = ((1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 8), (9, 99))


def pop_bin(p):
    for i, (lo, hi) in enumerate(POP_BINS):
        if lo <= p <= hi:
            return i
    return len(POP_BINS) - 1


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def fit_logit(X, y, iters=300, ridge=1e-6):
    th = np.zeros(X.shape[1])
    for _ in range(iters):
        p = sig(X @ th)
        w = np.maximum(p * (1 - p), 1e-9)
        H = X.T @ (X * w[:, None]) + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        th = th + step
        if np.max(np.abs(step)) < 1e-10:
            break
    p = sig(X @ th)
    w = np.maximum(p * (1 - p), 1e-9)
    cov = np.linalg.inv(X.T @ (X * w[:, None]) + ridge * np.eye(X.shape[1]))
    return th, np.sqrt(np.diag(cov))


def auc(p, y):
    o = np.argsort(p, kind='mergesort')
    ys, ps = y[o], p[o]
    ranks = np.empty(len(ps))
    i = 0
    while i < len(ps):
        j = i
        while j + 1 < len(ps) and ps[j + 1] == ps[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2.0 + 1
        i = j + 1
    n1 = ys.sum(); n0 = len(ys) - n1
    if n1 == 0 or n0 == 0:
        return float('nan')
    return float((ranks[ys == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def load():
    with open(LEDGER, encoding='utf-8') as f:
        d = json.load(f)
    rows = [v for k, v in d.items() if isinstance(v, list)][0]
    mk = defaultdict(dict)
    for r in rows:
        if r.get('kind') != 'pick':
            continue
        if not any('muryou' in str(s) for s in (r.get('sources') or [])):
            continue
        m = (r.get('said') or {}).get('mark')
        if m in MARKS:
            mk[r['race_id']][str(r['num'])] = m

    con = sqlite3.connect(HIST)
    con.row_factory = sqlite3.Row
    out, nojoin = [], 0
    for rid, marks in mk.items():
        fl = list(con.execute(
            'SELECT horse_num, place, popularity FROM horse_history WHERE race_id=?',
            (rid,)))
        if not fl:
            nojoin += 1
            continue
        for r in fl:
            if r['place'] is None or r['popularity'] is None:
                continue
            out.append({'rid': rid, 'num': str(r['horse_num']),
                        'y': 1 if int(r['place']) <= 3 else 0,
                        'win': 1 if int(r['place']) == 1 else 0,
                        'pop': int(r['popularity']),
                        'mark': marks.get(str(r['horse_num']))})
    con.close()
    return out, len(mk), nojoin


def design(rows, with_mark):
    """人気ダミー7本（基準=1番人気を落とす）＋ 切片 ＋ 印ダミー6本。"""
    n = len(rows)
    cols = [np.ones(n)]
    names = ['切片']
    for i in range(1, len(POP_BINS)):
        lo, hi = POP_BINS[i]
        cols.append(np.array([1.0 if pop_bin(r['pop']) == i else 0.0 for r in rows]))
        names.append(f'人気{lo}' + (f'-{hi}' if hi != lo else '') + ('+' if hi == 99 else ''))
    if with_mark:
        for m in MARKS:
            cols.append(np.array([1.0 if r['mark'] == m else 0.0 for r in rows]))
            names.append(f'印{m}')
    return np.column_stack(cols), names


def cv_auc(rows, with_mark, rng, marks_override=None):
    rids = sorted({r['rid'] for r in rows})
    order = list(rids)
    rng.shuffle(order)
    fold = {rid: i % KFOLD for i, rid in enumerate(order)}
    rr = rows if marks_override is None else [
        dict(r, mark=marks_override[(r['rid'], r['num'])]) for r in rows]
    pred = np.zeros(len(rr))
    y = np.array([r['y'] for r in rr], float)
    X, _ = design(rr, with_mark)
    f = np.array([fold[r['rid']] for r in rr])
    for k in range(KFOLD):
        tr, te = f != k, f == k
        th, _ = fit_logit(X[tr], y[tr])
        pred[te] = sig(X[te] @ th)
    return auc(pred, y), pred, y


def main():
    rng = np.random.default_rng(SEED)
    rows, n_races, nojoin = load()
    marked = [r for r in rows if r['mark']]
    pos = [r for r in rows if r['mark'] in POS]
    print(f'レース {n_races}（結合できず {nojoin}）/ 出走馬 {len(rows)}')
    print(f'印つき {len(marked)}（うち消 {sum(1 for r in marked if r["mark"]=="消")}）'
          f' / 印なし {len(rows)-len(marked)}')
    print('印の内訳:', dict(Counter(r['mark'] for r in marked)))

    # ---------- 中止条件 ----------
    print('\n### 中止条件')
    c1 = nojoin / max(1, n_races) <= 0.05
    print(f'1. 結合できないレース {nojoin/max(1,n_races)*100:.1f}% <= 5% … {"✅" if c1 else "🔴"}')
    per = Counter(r['rid'] for r in marked)
    med = float(np.median(list(per.values())))
    c4 = med <= 12
    print(f'4. 1レースの印つき馬の中央 {med:.1f} <= 12 … {"✅" if c4 else "🔴"}')
    hon = {r['rid'] for r in rows if r['mark'] == '◎'}
    miss = n_races - len(hon)
    c5 = miss / max(1, n_races) <= 0.05
    print(f'5. ◎が無いレース {miss}（{miss/max(1,n_races)*100:.1f}%）<= 5% … {"✅" if c5 else "🔴"}')
    if not (c1 and c4 and c5):
        return

    # ---------- 基準4: 同レース対照群 ----------
    print('\n### 基準4  同レースの印なし馬との比較')
    def rate(s, key='y'):
        return (np.mean([r[key] for r in s]) * 100, len(s))
    print(f'{"群":<16}{"N":>6}{"3着内":>8}{"1着":>8}{"平均人気":>9}')
    for tag, s in (('印つき(消を除く)', pos),
                   ('消', [r for r in rows if r['mark'] == '消']),
                   ('印なし', [r for r in rows if not r['mark']])):
        t3, n = rate(s); w1, _ = rate(s, 'win')
        print(f'{tag:<16}{n:>6}{t3:>7.1f}%{w1:>7.1f}%'
              f'{np.mean([r["pop"] for r in s]):>9.2f}')
    un = [r for r in rows if not r['mark']]
    c4b = (np.mean([r['y'] for r in pos]) > np.mean([r['y'] for r in un])
           and np.mean([r['y'] for r in [x for x in rows if x['mark'] == '消']])
           < np.mean([r['y'] for r in un]))
    print(f'→ 基準4（印つき>印なし かつ 消<印なし） … {"✅" if c4b else "❌"}')

    # ---------- 印ごと（副指標） ----------
    print('\n### 副指標  印ごと')
    print(f'{"印":<6}{"N":>5}{"3着内":>8}{"1着":>8}{"平均人気":>9}')
    for m in MARKS:
        s = [r for r in rows if r['mark'] == m]
        if not s:
            continue
        print(f'{m:<6}{len(s):>5}{np.mean([r["y"] for r in s])*100:>7.1f}%'
              f'{np.mean([r["win"] for r in s])*100:>7.1f}%'
              f'{np.mean([r["pop"] for r in s]):>9.2f}')

    # ---------- 基準2: 人気を統制した係数 ----------
    print('\n### 基準2  人気ダミーを入れたロジットの印の係数')
    y = np.array([r['y'] for r in rows], float)
    X1, nm1 = design(rows, True)
    th, se = fit_logit(X1, y)
    hit = []
    print(f'{"項":<10}{"係数":>9}{"SE":>8}{"z":>8}')
    for i, nm in enumerate(nm1):
        z = th[i] / se[i] if se[i] > 0 else 0.0
        print(f'{nm:<10}{th[i]:>+9.4f}{se[i]:>8.4f}{z:>+8.2f}')
        if nm.startswith('印') and nm[1:] in POS:
            hit.append((nm, th[i], z))
    ke = next((t for n_, t, z in hit if False), None)  # noqa
    pos_ok = any(z >= 2 and t > 0 for _, t, z in hit)
    kesi_i = nm1.index('印消')
    kesi_neg = th[kesi_i] < 0
    c2 = pos_ok and kesi_neg
    print(f'→ 基準2（◎〜☆のどれかが z>=2 かつ正 / 消が負 {th[kesi_i]:+.4f}） … '
          f'{"✅" if c2 else "❌"}')

    # ---------- 基準3: ΔAUC（CV）----------
    a0, _, _ = cv_auc(rows, False, np.random.default_rng(SEED))
    a1, _, _ = cv_auc(rows, True, np.random.default_rng(SEED))
    c3 = (a1 - a0) >= 0.010
    print(f'\n### 基準3  CV の AUC（レース単位5分割）')
    print(f'  腕0 市場のみ      {a0:.4f}')
    print(f'  腕1 市場＋印      {a1:.4f}')
    print(f'  ΔAUC            {a1-a0:+.4f}  （基準 >= +0.0100） … {"✅" if c3 else "❌"}')

    print(f'\n→ 天井の判定: {"**再学習の予算を使う価値がある**" if (c2 and c3 and c4b) else "**使わない**"}')

    # ---------- 対照群A ----------
    by_race = defaultdict(list)
    for r in rows:
        by_race[r['rid']].append(r)
    nulls = []
    for _ in range(SHUFFLE):
        ov = {}
        for rid, s in by_race.items():
            ms = [x['mark'] for x in s]
            rng.shuffle(ms)
            for x, m in zip(s, ms):
                ov[(rid, x['num'])] = m
        az, _, _ = cv_auc(rows, True, np.random.default_rng(SEED), ov)
        nulls.append(az - a0)
    nulls = np.array(nulls)
    lim = 2 * nulls.std() / SHUFFLE ** 0.5
    print(f'\n### 対照群A（印をレース内でシャッフル {SHUFFLE} 回）')
    print(f'  帰無 ΔAUC 平均 {nulls.mean():+.5f} / std {nulls.std():.5f} / '
          f'線 {lim:.5f} … {"✅ 0中心" if abs(nulls.mean()) < lim else "🔴 0中心にならず"}')
    print(f'  実測 ΔAUC {a1-a0:+.5f} は帰無の 95%点 {np.percentile(nulls,95):+.5f} を '
          f'{"超える" if (a1-a0) > np.percentile(nulls,95) else "超えない"}')

    # ---------- 対照群B ----------
    print(f'\n### 対照群B  注入の復元（◎の3着外を {INJECT*100:.0f}% だけ3着内に反転）')
    for inj, tag in ((0.0, '本物が無いとき'), (INJECT, f'注入 {INJECT*100:.0f}pt')):
        rr = [dict(r) for r in rows]
        rs = np.random.default_rng(SEED + 1)
        for r in rr:
            if r['mark'] == '◎' and r['y'] == 0 and rs.random() < inj:
                r['y'] = 1
        Xi, nmi = design(rr, True)
        yi = np.array([r['y'] for r in rr], float)
        ti, _ = fit_logit(Xi, yi)
        d = ti[nmi.index('印◎')] - th[nm1.index('印◎')]
        print(f'  {tag:<16} ◎の係数の変化 {d:+.4f}'
              + ('（注入0なので 0 付近が正しい）' if inj == 0 else '（正に動くのが正しい）'))

    # ---------- 副指標: 人気帯別 ----------
    print('\n### 副指標  人気帯 × 印（3着内率）')
    print(f'{"人気":<8}{"印つき":>14}{"印なし":>14}{"差":>9}')
    for i, (lo, hi) in enumerate(POP_BINS):
        a = [r for r in rows if pop_bin(r['pop']) == i and r['mark'] in POS]
        b = [r for r in rows if pop_bin(r['pop']) == i and not r['mark']]
        if len(a) < 20 or len(b) < 20:
            continue
        ra = np.mean([r['y'] for r in a]) * 100
        rb = np.mean([r['y'] for r in b]) * 100
        lbl = f'{lo}' + (f'-{hi}' if hi != lo else '') + ('+' if hi == 99 else '')
        print(f'{lbl:<8}{ra:>8.1f}% (n={len(a):>3}){rb:>8.1f}% (n={len(b):>3})'
              f'{ra-rb:>+8.1f}pt')


if __name__ == '__main__':
    main()
