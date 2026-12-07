# -*- coding: utf-8 -*-
"""conf/CRITERIA_ROLLING.md の測定。

直近N開催日の**確定済みの結果だけ**で `conf` の水準を当て直す（ローリング較正）。
🔴 未来を使わない: 開催日 D の補正は D より前の開催日の行だけで作る。
🔴 不変性は「レース内」と「同じ日のレース間」で検査する（日をまたぐ順序は変わる・カード §4）。
🔴 本番の data/ には1バイトも書かない。

使い方: python3 conf/eval_rolling.py
"""
import sqlite3
from collections import Counter, defaultdict

import numpy as np

KEIBA = 'data/keiba.db'
SPLIT = '2026-09-12'
NS = (4, 6, 8, 12)
SEL_FROM_IDX = 12          # 学習期の13日目（0起点で12）から選定に使う
NBIN = 10
BOOT = 10_000
SIM = 200
INJECT = 0.40
MIN_WIN_ROWS = 60          # 窓にこの行数が無ければその日は補正を作れない
MAX_SKIP_DAYS = 4          # 検証期でそれが4日以上なら中止条件6
SEED = 20261207

REF8 = {'<=39': 96, '40-44': 33, '45-49': 42, '50-54': 219,
        '55-59': 411, '60-64': 284, '65-69': 167, '>=70': 180}
REF_GAP_ALL, REF_GAP_TOL = -2.1, 0.5


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def conf_from_fuku(p):
    return min(99, max(0, int(round(float(p) * 100))))


def b8(v):
    return ('<=39' if v <= 39 else '40-44' if v < 45 else '45-49' if v < 50
            else '50-54' if v < 55 else '55-59' if v < 60 else '60-64' if v < 65
            else '65-69' if v < 70 else '>=70')


def band(v):
    return ('<50' if v < 50 else '50-54' if v < 55 else '55-59' if v < 60
            else '60-65' if v < 66 else '66-69' if v < 70 else '>=70')


def fit(x, y, slope=False, iters=300):
    """slope=False なら sigmoid(x+b) の b だけ。True なら sigmoid(a*x+b)。"""
    th = np.array([1.0, 0.0]) if slope else np.array([0.0])
    for _ in range(iters):
        if slope:
            z = th[0] * x + th[1]
            X = np.column_stack([x, np.ones(len(x))])
        else:
            z = x + th[0]
            X = np.ones((len(x), 1))
        p = sig(z)
        w = np.maximum(p * (1 - p), 1e-9)
        H = X.T @ (X * w[:, None]) + 1e-8 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        th = th + step
        if np.max(np.abs(step)) < 1e-11:
            break
    return th


def apply(th, p):
    x = logit(p)
    return sig(x + th[0]) if len(th) == 1 else sig(th[0] * x + th[1])


def ece(p, y, nbin=NBIN):
    p = np.asarray(p, float); y = np.asarray(y, float)
    idx = np.clip(np.digitize(p, np.linspace(0, 1, nbin + 1)[1:-1]), 0, nbin - 1)
    return float(sum(
        (idx == b).sum() / len(p) * abs(p[idx == b].mean() - y[idx == b].mean())
        for b in range(nbin) if (idx == b).any()))


def logloss(p, y):
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    y = np.asarray(y, float)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def brier(p, y):
    return float(((np.asarray(p, float) - np.asarray(y, float)) ** 2).mean())


def inversions(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    cnt = 0
    for i in range(len(a) - 1):
        da, db = a[i + 1:] - a[i], b[i + 1:] - b[i]
        cnt += int(((da > 0) & (db < 0)).sum() + ((da < 0) & (db > 0)).sum())
    return cnt


def load():
    con = sqlite3.connect(KEIBA)
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute(
        """SELECT date, race_id, rl_rank, fuku_prob, actual_place
           FROM race_predictions WHERE fuku_prob IS NOT NULL""")]
    con.close()
    for r in rows:
        r['conf'] = conf_from_fuku(r['fuku_prob'])
        r['y'] = None if r['actual_place'] is None else (
            1 if int(r['actual_place']) <= 3 else 0)
    return rows


def walk(ax_by_day, hr_by_day, days, eval_days, n, source, slope, ys=None):
    """eval_days を1日ずつ、直近 n 開催日で当てた補正で予測する。

    source: 'axis' | 'all'（当てる母集団）。ys: 対照群A用の差し替えラベル {(date,i): y}。
    戻り: (pred, true, day, skipped_days, bs)  bs = {date: b}
    """
    src = ax_by_day if source == 'axis' else hr_by_day
    i_of = {d: i for i, d in enumerate(days)}
    pred, true, dd, skipped, bs = [], [], [], [], {}
    for d in eval_days:
        past = days[max(0, i_of[d] - n):i_of[d]]
        xs, yy = [], []
        for pd_ in past:
            for j, r in enumerate(src[pd_]):
                xs.append(r['fuku_prob'])
                yy.append(ys[(pd_, source, j)] if ys else r['y'])
        if len(xs) < MIN_WIN_ROWS:
            skipped.append(d)
            continue
        th = fit(logit(xs), np.array(yy, float), slope=slope)
        bs[d] = th[-1] if slope else th[0]
        for j, r in enumerate(ax_by_day[d]):
            pred.append(apply(th, np.array([r['fuku_prob']]))[0])
            true.append(ys[(d, 'axis', j)] if ys else r['y'])
            dd.append(d)
    return np.array(pred), np.array(true, float), dd, skipped, bs


def main():
    rng = np.random.default_rng(SEED)
    allrows = load()
    res = [r for r in allrows if r['y'] is not None]
    ax = [r for r in res if r['rl_rank'] == 1]
    days = sorted({r['date'] for r in res})
    ax_by_day = defaultdict(list); hr_by_day = defaultdict(list)
    for r in ax:
        ax_by_day[r['date']].append(r)
    for r in res:
        hr_by_day[r['date']].append(r)
    tr_days = [d for d in days if d <= SPLIT]
    va_days = [d for d in days if d > SPLIT]
    print(f'開催日 {len(days)}（学習期 {len(tr_days)} / 検証期 {len(va_days)}）')
    print(f'軸の行 {len(ax)} / 全馬の行 {len(res)}')

    # ---------- 中止条件2・3 ----------
    ax_all = [r for r in allrows if r['rl_rank'] == 1]
    c8 = Counter(b8(r['conf']) for r in ax_all if r['date'] <= '2026-11-23')
    ok2 = all(c8[k] == v for k, v in REF8.items()) and sum(c8.values()) == 1432
    print(f'\n### 中止条件2  参照窓の8ビン … {"✅ 一致" if ok2 else "🔴 発火"}')
    if not ok2:
        print(dict(sorted(c8.items()))); return
    pa = np.array([r['fuku_prob'] for r in ax]); ya = np.array([r['y'] for r in ax], float)
    gap = (pa.mean() - ya.mean()) * 100
    ok3 = abs(gap - REF_GAP_ALL) <= REF_GAP_TOL
    print(f'### 中止条件3  全期間 {len(ax)}行の乖離 {gap:+.1f}pt'
          f'（参照 {REF_GAP_ALL:+.1f} ±{REF_GAP_TOL}） … {"✅" if ok3 else "🔴 発火"}')
    if not ok3:
        return

    # ---------- 学習期で (腕, N) を1つ選ぶ（どの N でも同じ日で評価）----------
    sel_days = tr_days[SEL_FROM_IDX:]
    print(f'\n### 腕と N の選定（学習期の {len(sel_days)} 日・'
          f'{sel_days[0]}〜{sel_days[-1]}・どの N でも同じ日）')
    arms = [('腕1 軸・切片のみ', 'axis', False),
            ('腕2 全馬・切片のみ', 'all', False),
            ('腕3 軸・傾き+切片', 'axis', True)]
    print(f'{"腕":<20}{"N":>4}{"評価行":>7}{"ECE":>9}{"ΔECE":>9}')
    base = {}
    for d in sel_days:
        for r in ax_by_day[d]:
            base.setdefault('p', []).append(r['fuku_prob'])
            base.setdefault('y', []).append(r['y'])
    e0_sel = ece(base['p'], base['y'])
    print(f'{"腕0 現状":<20}{"-":>4}{len(base["p"]):>7}{e0_sel:>9.4f}{0.0:>9.4f}')
    best = None
    for nm, src, sl in arms:
        for n in NS:
            p, t, _, sk, _ = walk(ax_by_day, hr_by_day, days, sel_days, n, src, sl)
            if len(p) == 0:
                continue
            e = ece(p, t)
            print(f'{nm:<20}{n:>4}{len(p):>7}{e:>9.4f}{e0_sel - e:>+9.4f}'
                  + (f'  ⚠ {len(sk)}日は窓不足' if sk else ''))
            key = (e, -n)
            if best is None or key < best[0]:
                best = (key, nm, src, sl, n)
    _, bn, bsrc, bsl, bN = best
    print(f'→ 選んだのは **{bn} / N={bN}**（学習期の ECE 最小・同値なら N 大）')

    # ---------- 検証期で選んだ1つだけを判定 ----------
    p1, t1, dd1, sk1, bs1 = walk(ax_by_day, hr_by_day, days, va_days, bN, bsrc, bsl)
    p0 = np.array([r['fuku_prob'] for d in va_days for r in ax_by_day[d]])
    y0 = np.array([r['y'] for d in va_days for r in ax_by_day[d]], float)
    print(f'\n### 検証期（{len(va_days)}日・軸 {len(p0)}行）')
    print(f'窓不足で補正を作れなかった日: {len(sk1)} 日 {sk1 if sk1 else ""}'
          f' … {"✅" if len(sk1) < MAX_SKIP_DAYS else "🔴 中止条件6 発火"}')
    if len(sk1) >= MAX_SKIP_DAYS:
        return
    # 評価は補正が作れた日に揃える
    keep = [i for i, (d, _) in enumerate(
        [(d, r) for d in va_days for r in ax_by_day[d]]) if d not in sk1]
    p0k, y0k = p0[keep], y0[keep]
    e0, e1 = ece(p0k, y0k), ece(p1, t1)
    l0, l1 = logloss(p0k, y0k), logloss(p1, t1)
    b0_, b1_ = brier(p0k, y0k), brier(p1, t1)
    print(f'{"腕":<22}{"ECE":>9}{"LogLoss":>10}{"Brier":>9}{"予測平均":>9}{"乖離":>9}')
    print(f'{"腕0 現状":<22}{e0:>9.4f}{l0:>10.4f}{b0_:>9.4f}'
          f'{p0k.mean()*100:>8.1f}%{(p0k.mean()-y0k.mean())*100:>+8.1f}pt')
    print(f'{bn:<22}{e1:>9.4f}{l1:>10.4f}{b1_:>9.4f}'
          f'{p1.mean()*100:>8.1f}%{(p1.mean()-t1.mean())*100:>+8.1f}pt')

    # 基準1: ΔECE のブートストラップ
    d = np.empty(BOOT)
    n_ = len(p1)
    for i in range(BOOT):
        s = rng.integers(0, n_, n_)
        d[i] = ece(p0k[s], y0k[s]) - ece(p1[s], t1[s])
    d.sort()
    lo, hi = d[int(BOOT * .025)], d[int(BOOT * .975)]
    c1 = (e1 < e0) and not (lo <= 0 <= hi)
    print(f'\n### 基準1  ΔECE {e0-e1:+.4f}（正=改善） 95%CI [{lo:+.4f}, {hi:+.4f}]'
          f' … {"✅" if c1 else "❌"}')
    c2 = (l1 <= l0 + 0.001) and (b1_ <= b0_ + 0.001)
    print(f'### 基準2  LogLoss {l1:.4f}<={l0+0.001:.4f} / '
          f'Brier {b1_:.4f}<={b0_+0.001:.4f} … {"✅" if c2 else "❌"}')

    # 基準3: 不変性（レース内 / 同じ日のレース間）
    per_race = defaultdict(list)
    for r in allrows:
        per_race[r['race_id']].append(r)
    bad_in = 0
    for rid, s in per_race.items():
        dte = s[0]['date']
        if dte not in bs1 or len(s) < 2:
            continue
        th = np.array([bs1[dte]]) if not bsl else None
        if th is None:
            continue
        p = [x['fuku_prob'] for x in s]
        if inversions(p, apply(th, np.array(p))) > 0:
            bad_in += 1
    bad_day = 0
    for dte, b in bs1.items():
        th = np.array([b])
        c = [r['fuku_prob'] for r in ax_by_day[dte]]
        if len(c) >= 2 and inversions(c, apply(th, np.array(c))) > 0:
            bad_day += 1
    c3 = (bad_in == 0 and bad_day == 0)
    print(f'### 基準3  レース内の並びが変わったレース {bad_in} / '
          f'同じ日の conf 順序が変わった日 {bad_day} … '
          f'{"✅ 不変" if c3 else "🔴 中止条件4 発火"}')
    print(f'\n→ {bn}/N={bN} は {"**合格**" if (c1 and c2 and c3) else "**不合格**"}')

    # ---------- 対照群A ----------
    nulls = []
    for _ in range(SIM):
        ys = {}
        for dte in days:
            for j, r in enumerate(ax_by_day[dte]):
                ys[(dte, 'axis', j)] = float(rng.random() < r['fuku_prob'])
            for j, r in enumerate(hr_by_day[dte]):
                ys[(dte, 'all', j)] = float(rng.random() < r['fuku_prob'])
        pz, tz, _, _, _ = walk(ax_by_day, hr_by_day, days, va_days, bN, bsrc, bsl, ys)
        if len(pz) == 0:
            continue
        p0z = np.array([ys[(d, 'axis', j)] for d in va_days
                        for j in range(len(ax_by_day[d]))])  # ラベル
        praw = np.array([r['fuku_prob'] for d in va_days for r in ax_by_day[d]])
        nulls.append(ece(praw, p0z) - ece(pz, tz))
    nulls = np.array(nulls)
    lim = 2 * nulls.std() / len(nulls) ** .5
    print(f'\n### 対照群A（完璧に較正された世界 {len(nulls)} 回）')
    print(f'  帰無 ΔECE 平均 {nulls.mean():+.5f} / std {nulls.std():.5f} / '
          f'線 {lim:.5f} … {"✅ 0中心" if abs(nulls.mean()) < lim else "🔴 0中心にならず"}')

    # ---------- 対照群B ----------
    print(f'\n### 対照群B  注入の復元（logit に δ=+{INJECT:.2f}）')
    xs = logit([r['fuku_prob'] for r in ax if r['date'] <= SPLIT])
    yy = np.array([r['y'] for r in ax if r['date'] <= SPLIT], float)
    b_base = fit(xs, yy)[0]
    for inj, tag in ((0.0, '本物が無いとき'), (INJECT, f'注入 +{INJECT:.2f}')):
        b_i = fit(logit(sig(xs + inj)), yy)[0]
        sh = b_i - b_base
        print(f'  {tag:<16} 切片の変化 {sh:+.4f} / 期待 {-inj:+.4f} / 差 {abs(sh+inj):.4f}'
              f' … {"✅ 復元" if abs(sh + inj) <= 0.02 else "🔴 中止条件5 発火"}')

    # ---------- 副指標 ----------
    print('\n### 副指標（報告のみ）')
    print('  開催日ごとの推定切片 b と conf>=66 の本数')
    print(f'  {"日":<12}{"b":>8}{"腕0 >=66":>10}{"補正後 >=66":>12}{"軸":>5}')
    for dte in va_days:
        if dte not in bs1:
            continue
        th = np.array([bs1[dte]])
        c0 = [conf_from_fuku(r['fuku_prob']) for r in ax_by_day[dte]]
        c1_ = [conf_from_fuku(v) for v in apply(th, np.array(
            [r['fuku_prob'] for r in ax_by_day[dte]]))]
        print(f'  {dte:<12}{bs1[dte]:>+8.3f}{sum(1 for v in c0 if v>=66):>10}'
              f'{sum(1 for v in c1_ if v>=66):>12}{len(c0):>5}')
    print('\n  帯ごとの乖離（検証期）')
    print(f'  {"帯":<8}{"N":>5}{"腕0 乖離":>10}{"補正後 乖離":>12}')
    cb = [conf_from_fuku(v) for v in p0k]
    for bn_ in ('<50', '50-54', '55-59', '60-65', '66-69', '>=70'):
        m = np.array([band(v) == bn_ for v in cb])
        if m.sum() == 0:
            continue
        print(f'  {bn_:<8}{int(m.sum()):>5}'
              f'{(p0k[m].mean()-y0k[m].mean())*100:>+9.1f}pt'
              f'{(p1[m].mean()-t1[m].mean())*100:>+11.1f}pt')


if __name__ == '__main__':
    main()
