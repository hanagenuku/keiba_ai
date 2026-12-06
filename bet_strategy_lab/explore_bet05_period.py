# -*- coding: utf-8 -*-
"""診断（記述統計）— 馬連 ◎−○ 1点の 117.9% は「帯の性質」か「期間の性質」か。

RESULTS_BET_04 §2 で確認期の63セル中ただ1つ100%を超えたのが
馬連・`55-65`・k=2 の **117.9%（N=466）**だったが、同じセルの人気順が **115.0%**。
63セルは全部 conf 帯で切っているので、**帯を外した全レースの数字が未測定**だった。

🔴 これは事前登録のある判定ではない。**記述統計**として切り分けだけする。
   合否は書かない。閾値も置かない（North Star #7・#9 の扱いに従う）。

配線は `eval_axis_partners`（BET_04 の測定に使ったもの）を import して流用する。
したがって確認期・55-65・k=2 の再現は「別実装の突合」ではなく**同一実装の配線確認**。

使い方: python3 bet_strategy_lab/explore_bet05_period.py
"""
import random
import sys

sys.path.insert(0, 'bet_strategy_lab')
from eval_axis_partners import BANDS, SPLIT, combo, load  # noqa: E402

BOOT = 10_000
SEED = 20261207


def stake_return(r, key, bt):
    """(戻り円, 購入点数)。1点100円。"""
    order = r[key]
    if bt in ('tansho', 'fukusho'):
        cbs = [str(order[0])]
    else:                                    # k=2 ＝ 1位−2位の1点
        cbs = [combo([order[0], order[1]])]
    got = sum(r['div'].get((bt, c), 0.0) for c in cbs)
    return got, len(cbs)


def agg(rows, key, bt):
    pairs = []
    for r in rows:
        got, pts = stake_return(r, key, bt)
        pairs.append((got, pts * 100.0))
    paid = sum(p for _, p in pairs)
    got = sum(g for g, _ in pairs)
    hits = sum(1 for g, _ in pairs if g > 0)
    if paid <= 0:
        return None
    return {'n': len(pairs), 'roi': got / paid * 100.0,
            'hit': hits / len(pairs) * 100.0, 'pairs': pairs}


def ci(pairs, rng):
    out = []
    n = len(pairs)
    for _ in range(BOOT):
        g = p = 0.0
        for _ in range(n):
            a, b = pairs[rng.randrange(n)]
            g += a
            p += b
        out.append(g / p * 100.0 if p else 0.0)
    out.sort()
    return out[int(BOOT * 0.025)], out[int(BOOT * 0.975)]


def line(tag, a, b, rng=None, width=True):
    """a=AI(rl_rank順)・b=人気順。"""
    if a is None or b is None:
        print(f'{tag:<22} —')
        return
    s = (f'{tag:<22} N={a["n"]:>4}  AI {a["roi"]:>6.1f}% (的中{a["hit"]:>5.1f}%)'
         f'   人気順 {b["roi"]:>6.1f}%   差 {a["roi"] - b["roi"]:>+6.1f}pt')
    if width and rng is not None:
        lo, hi = ci(a['pairs'], rng)
        s += f'   AI の95%CI [{lo:>6.1f}, {hi:>6.1f}] 幅 {hi - lo:>5.1f}'
    print(s)


def main():
    rng = random.Random(SEED)
    races, bins, skipped, parity = load()
    races.sort(key=lambda r: (r['date'], r['race_id']))
    print(f'母集団 {len(races)} レース  '
         f'（{races[0]["date"]}〜{races[-1]["date"]}）  除外 {dict(skipped)}')
    print(f'馬連配当の馬番パリティ {parity[0]}/{parity[1]}')

    expl = [r for r in races if r['date'] <= SPLIT]
    conf = [r for r in races if r['date'] > SPLIT]
    print(f'探索期 {len(expl)} / 確認期 {len(conf)}（分割 {SPLIT}）')

    # ---- 0. 配線確認: BET_04 §2 の 馬連・55-65・k=2（確認期）を再現する ----
    mid = [r for r in conf if 55 <= r['conf'] < 66]
    a = agg(mid, 'rl', 'umaren')
    b = agg(mid, 'pop', 'umaren')
    print('\n### 0. 配線確認（RESULTS_BET_04 §2 の該当セル）')
    print(f'  馬連・55-65・k=2・確認期   AI {a["roi"]:.1f}%（表 117.9）'
          f'  人気順 {b["roi"]:.1f}%（表 115.0）  N={a["n"]}（表 466）')

    # ---- 1. 帯なし・全期間 ----
    print('\n### 1. 帯を外した全レース（全期間）')
    for bt in ('tansho', 'fukusho', 'wide', 'umaren'):
        line(bt, agg(races, 'rl', bt), agg(races, 'pop', bt), rng)

    # ---- 2. 帯なし・期ごと ----
    print('\n### 2. 帯を外して期で分ける')
    for nm, rows in (('探索期', expl), ('確認期', conf)):
        print(f'-- {nm}')
        for bt in ('tansho', 'fukusho', 'wide', 'umaren'):
            line(f'  {bt}', agg(rows, 'rl', bt), agg(rows, 'pop', bt), rng)

    # ---- 3. 馬連 k=2 を月別（帯なし） ----
    print('\n### 3. 馬連 ◎−○ 1点を月別（帯なし・CIは出さない＝N が小さい）')
    months = sorted({r['date'][:7] for r in races})
    for m in months:
        rows = [r for r in races if r['date'][:7] == m]
        line(f'  {m}', agg(rows, 'rl', 'umaren'), agg(rows, 'pop', 'umaren'),
             width=False)

    # ---- 4. 馬連 k=2 を 帯 × 期 ----
    print('\n### 4. 馬連 ◎−○ 1点を 帯 × 期')
    for bn, lo, hi in BANDS:
        for nm, rows in (('探索期', expl), ('確認期', conf), ('全期間', races)):
            sub = [r for r in rows if lo <= r['conf'] < hi]
            line(f'  {bn} / {nm}', agg(sub, 'rl', 'umaren'),
                 agg(sub, 'pop', 'umaren'), rng)

    # ---- 5. 55-65帯を月別（馬連 k=2） ----
    print('\n### 5. 馬連 ◎−○ 1点・55-65帯を月別')
    for m in months:
        rows = [r for r in races if r['date'][:7] == m and 55 <= r['conf'] < 66]
        line(f'  {m}', agg(rows, 'rl', 'umaren'), agg(rows, 'pop', 'umaren'),
             width=False)


if __name__ == '__main__':
    main()
