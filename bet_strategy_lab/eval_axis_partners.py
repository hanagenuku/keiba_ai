# -*- coding: utf-8 -*-
"""CRITERIA_BET_04_axis_partners.md の測定。

軸（rl_rank=1）の精度の帯（conf）× 紐を rl_rank 2〜k まで広げたときの
ワイド・馬連・三連複の回収率を、探索期で1セル選び確認期で判定する。

🔴 conf は `race_predictions.fuku_prob`（rl_rank=1 の行）から復元する
   （generate_stats._axis_conf_map と同じ式。latest.json と34/34一致の経路）。
   win_prob から Harville で組み直さない（BET_02・BET_03 がそれで測定不能）。
🔴 本番の data/ には1バイトも書かない。読むのは keiba.db と history.db だけ。

使い方: python3 bet_strategy_lab/eval_axis_partners.py
"""
import math
import random
import sqlite3
import sys
from collections import Counter, defaultdict
from itertools import combinations

KEIBA = 'data/keiba.db'

SPLIT = '2026-09-12'        # 探索期の末日
KS = (2, 3, 4, 5, 6, 7, 8)
BANDS = (('conf<55', 0, 55), ('55-65', 55, 66), ('conf>=66', 66, 101))
TYPES = ('wide', 'umaren', 'sanrenpuku')
TAKEOUT = {'wide': 77.5, 'umaren': 77.5, 'sanrenpuku': 75.0}
BOOT = 10_000
SHUFFLE = 200
INJECT = 5.00
MIN_N = 100
SEED = 20261206

REF_BINS = {'<=39': 96, '40-44': 33, '45-49': 42, '50-54': 219,
            '55-59': 411, '60-64': 284, '65-69': 167, '>=70': 180}


def band_of(v):
    return ('<=39' if v <= 39 else '40-44' if v < 45 else '45-49' if v < 50
            else '50-54' if v < 55 else '55-59' if v < 60 else '60-64' if v < 65
            else '65-69' if v < 70 else '>=70')


def conf_from_fuku(p):
    """generate_stats._axis_conf_map と同じ式。"""
    return min(99, max(0, int(round(float(p) * 100))))


def combo(nums):
    return '-'.join(str(n) for n in sorted(int(n) for n in nums))


def load():
    con = sqlite3.connect(KEIBA)
    con.row_factory = sqlite3.Row
    cur = con.cursor()

    # 中止条件4: 参照と**同じ窓**（〜2026-11-23）で conf の分布を数える
    bins = Counter()
    for r in cur.execute("""SELECT fuku_prob FROM race_predictions
                            WHERE rl_rank=1 AND date<='2026-11-23'
                              AND fuku_prob IS NOT NULL"""):
        bins[band_of(conf_from_fuku(r['fuku_prob']))] += 1

    # 配当表（レース → (券種, combo) → 払戻）
    div = defaultdict(dict)
    for r in cur.execute("SELECT race_id, bet_type, combo, payout FROM race_dividends"):
        div[r['race_id']][(r['bet_type'], r['combo'])] = float(r['payout'] or 0)

    # レースごとの rl_rank 順・人気順・conf
    per = defaultdict(lambda: {'rl': [], 'pop': [], 'conf': None, 'date': None,
                               'nums': set(), 'axis_pop': None})
    for r in cur.execute("""SELECT race_id, date, horse_num, rl_rank, popularity, fuku_prob
                            FROM race_predictions WHERE horse_num IS NOT NULL"""):
        d = per[r['race_id']]
        d['date'] = r['date']
        d['nums'].add(int(r['horse_num']))
        if r['rl_rank'] is not None:
            d['rl'].append((int(r['rl_rank']), int(r['horse_num'])))
        if r['popularity'] is not None:
            d['pop'].append((int(r['popularity']), int(r['horse_num'])))
        if r['rl_rank'] == 1 and r['fuku_prob'] is not None:
            d['conf'] = conf_from_fuku(r['fuku_prob'])
            d['axis_pop'] = r['popularity']

    races, skipped, parity_ok, parity_tot = [], Counter(), 0, 0
    for rid, d in per.items():
        if d['conf'] is None:
            skipped['conf なし'] += 1
            continue
        if rid not in div or ('umaren', None) == (None, None) and False:
            pass
        if rid not in div:
            skipped['配当なし'] += 1
            continue
        rl = [n for _, n in sorted(d['rl'])]
        pop = [n for _, n in sorted(d['pop'])]
        if len(rl) < 8 or len(pop) < 8:
            skipped['8頭未満'] += 1
            continue
        # 中止条件6: 配当の馬番がこのレースの馬番集合に入っているか（キーのパリティ）
        for (bt, cb) in div[rid]:
            if bt != 'umaren':
                continue
            parity_tot += 1
            if all(int(x) in d['nums'] for x in cb.split('-')):
                parity_ok += 1
        races.append({'race_id': rid, 'date': d['date'], 'conf': d['conf'],
                      'rl': rl, 'pop': pop, 'div': div[rid],
                      'axis_pop': d['axis_pop'], 'nums': sorted(d['nums'])})
    return races, bins, skipped, (parity_ok, parity_tot)


def bets_for(order, k, bt):
    """order = 軸を先頭にした並び。軸 + 紐(order[1:k]) で買い目の combo を返す。"""
    axis, partners = order[0], order[1:k]
    if bt in ('wide', 'umaren'):
        return [combo([axis, p]) for p in partners]
    return [combo([axis, a, b]) for a, b in combinations(partners, 2)]


def race_return(r, order, k, bt):
    """(戻り円, 購入点数)。"""
    cbs = bets_for(order, k, bt)
    if not cbs:
        return None
    got = sum(r['div'].get((bt, c), 0.0) for c in cbs)
    return got, len(cbs)


def roi(rows, k, bt, key='rl', bonus=0.0):
    paid = got = 0.0
    for r in rows:
        res = race_return(r, r[key], k, bt)
        if res is None:
            continue
        g, n = res
        got += g
        paid += 100.0 * n
    if paid <= 0:
        return None
    return got / paid * 100.0 + bonus


def vec(rows, k, bt, key='rl'):
    """ブートストラップ用: レースごとの (戻り, 購入額)。"""
    out = []
    for r in rows:
        res = race_return(r, r[key], k, bt)
        if res is None:
            continue
        g, n = res
        out.append((g, 100.0 * n))
    return out


def boot_ci(v, rng, n=BOOT):
    if not v:
        return None, None
    m = len(v)
    s = []
    for _ in range(n):
        g = p = 0.0
        for _ in range(m):
            a, b = v[rng.randrange(m)]
            g += a
            p += b
        s.append(g / p * 100.0 if p else 0.0)
    s.sort()
    return s[int(0.025 * n)], s[int(0.975 * n)]


def hit_rate(rows, k, bt, key='rl'):
    hit = tot = 0
    for r in rows:
        cbs = bets_for(r[key], k, bt)
        if not cbs:
            continue
        tot += 1
        if any((bt, c) in r['div'] for c in cbs):
            hit += 1
    return hit / tot * 100.0 if tot else None


def main():
    rng = random.Random(SEED)
    races, bins, skipped, parity = load()
    print(f'読めたレース: {len(races)} / 落ちた: {dict(skipped)}')

    print('\n--- 中止条件4（conf 分布が参照と同じ窓で一致するか） ---')
    bad = False
    for key, ref in REF_BINS.items():
        got = bins.get(key, 0)
        ok = got == ref
        print(f'  {key:>6}: 今回 {got:>4} / 参照 {ref:>4} … {"OK" if ok else "🔴 ずれ"}')
        bad = bad or not ok
    if bad:
        print('🔴 中止条件4が発火。本番と別の量を計算している。回収率を読まない。')
        sys.exit(0)

    ok, tot = parity
    rate = ok / tot * 100 if tot else 0
    print(f'\n--- 中止条件6（配当の馬番パリティ） ---\n  {ok}/{tot} = {rate:.2f}%')
    if rate < 99.0:
        print('🔴 中止条件6が発火（99%未満）。combo の表記か馬番が合っていない。')
        sys.exit(0)

    exp = [r for r in races if r['date'] <= SPLIT]
    cfm = [r for r in races if r['date'] > SPLIT]
    print(f'\n探索期(〜{SPLIT}): {len(exp)} / 確認期: {len(cfm)}')
    if len(exp) < 300 or len(cfm) < 300:
        print('🔴 中止条件2が発火（300本未満）。')
        sys.exit(0)

    pops = [r['axis_pop'] for r in races if r['axis_pop']]
    mp = sum(pops) / len(pops)
    print(f'◎の平均人気: {mp:.2f}')
    if mp > 2.0:
        print('🔴 中止条件5が発火（平均人気 > 2.0）。')
        sys.exit(0)

    print('\n--- 対照群B（注入の復元） ---')
    b0 = roi(cfm, 5, 'umaren')
    b1 = roi(cfm, 5, 'umaren', bonus=INJECT)
    print(f'  注入前 {b0:.4f} / 注入後 {b1:.4f} / 増分 {b1-b0:.4f}pt'
          f' / 注入量 {INJECT:.2f}pt / 本物が無いときこの式が返す値 0.00pt')
    if abs((b1 - b0) - INJECT) > 0.01:
        print('🔴 中止条件3が発火。配線が壊れている。')
        sys.exit(0)
    print('  ✅ 復元した')

    # ===== 探索期のグリッド（ここで1セルを選ぶ） =====
    print('\n=== 探索期のグリッド（回収率% / N・点数は1レースあたり） ===')
    chosen = {}
    for bt in TYPES:
        print(f'\n[{bt}] 控除率の天井 {TAKEOUT[bt]}%')
        print(f'{"帯":>9} ' + ' '.join(f'k={k:<6}' for k in KS))
        best = None
        for name, lo, hi in BANDS:
            sub = [r for r in exp if lo <= r['conf'] < hi]
            cells = []
            for k in KS:
                if bt == 'sanrenpuku' and k < 3:
                    cells.append('   —   ')
                    continue
                v = roi(sub, k, bt)
                cells.append(f'{v:6.1f} ' if v is not None else '   —   ')
                if v is not None and len(sub) >= MIN_N:
                    cand = (v, -k, name, k)
                    if best is None or cand > best:
                        best = cand
            print(f'{name:>9} ' + ' '.join(cells) + f'  (N={len(sub)})')
        if best is None:
            print('  🔴 N>=100 を満たすセルが無い')
            continue
        chosen[bt] = (best[2], best[3])
        print(f'  → 探索期で選んだセル: 帯 {best[2]} / k={best[3]}（回収率 {best[0]:.1f}%）')

    # ===== 確認期で判定 =====
    print('\n\n=== 確認期での判定（探索期で選んだ1セルだけ） ===')
    verdict = {}
    for bt, (name, k) in chosen.items():
        lo, hi = next((a, b) for n, a, b in BANDS if n == name)
        sub = [r for r in cfm if lo <= r['conf'] < hi]
        r_ai = roi(sub, k, bt)
        r_mk = roi(sub, k, bt, key='pop')
        v = vec(sub, k, bt)
        ci_lo, ci_hi = boot_ci(v, rng)
        width = ci_hi - ci_lo
        print(f'\n[{bt}] 帯 {name} / k={k} / N={len(sub)}')
        print(f'  AI×市場(rl_rank): {r_ai:6.2f}%   95%CI [{ci_lo:.2f}, {ci_hi:.2f}] 幅 {width:.1f}pt')
        print(f'  市場単独(人気順) : {r_mk:6.2f}%   差 {r_ai-r_mk:+.2f}pt')
        print(f'  AI単独(solo_rank): race_predictions に列が無いため**出せない**')
        print(f'  的中率(参考): {hit_rate(sub,k,bt):.2f}%  点数/レース: '
              f'{len(bets_for(sub[0]["rl"],k,bt))}')
        c1 = width <= 60
        c2 = ci_lo is not None and ci_lo > 100
        c3 = r_ai > TAKEOUT[bt]
        c4 = (r_ai - r_mk) >= 10
        print(f'  基準1 CI幅<=60pt     : {"✅" if c1 else "❌"} ({width:.1f})')
        if not c1:
            print('  🔴 中止条件1が発火 → **点推定を読まずに N不足で判定不能**')
            verdict[bt] = '判定不能'
            continue
        print(f'  基準2 CI下限>100%    : {"✅" if c2 else "❌"} ({ci_lo:.2f})')
        print(f'  基準3 控除率超え      : {"✅" if c3 else "❌"} ({r_ai:.2f} vs {TAKEOUT[bt]})')
        print(f'  基準4 人気順に+10pt   : {"✅" if c4 else "❌"} ({r_ai-r_mk:+.2f})')
        verdict[bt] = '合格' if (c1 and c2 and c3 and c4) else '不合格'

        # 対照群A: 紐を無作為に選ぶ2回の差（帰無は0中心）
        ds = []
        for _ in range(SHUFFLE):
            for r in sub:
                rest = [n for n in r['rl'][1:]]
                rng.shuffle(rest)
                r['s1'] = [r['rl'][0]] + rest
                rest2 = list(rest)
                rng.shuffle(rest2)
                r['s2'] = [r['rl'][0]] + rest2
            a, b = roi(sub, k, bt, key='s1'), roi(sub, k, bt, key='s2')
            if a is not None and b is not None:
                ds.append(a - b)
        m = sum(ds) / len(ds)
        sd = math.sqrt(sum((x - m) ** 2 for x in ds) / (len(ds) - 1))
        lim = 2 * sd / math.sqrt(len(ds))
        # 実測 β = rl_rank 順 − 無作為1回目
        for r in sub:
            rest = [n for n in r['rl'][1:]]
            rng.shuffle(rest)
            r['s1'] = [r['rl'][0]] + rest
        beta = r_ai - roi(sub, k, bt, key='s1')
        print(f'  対照群A: 帰無の平均 {m:+.4f}pt / 2*std/sqrt(200)={lim:.4f}pt'
              f' … {"✅ 0中心" if abs(m) < lim else "🔴 0中心でない"}')
        print(f'          帰無の std {sd:.2f}pt に対し 実測β（rl_rank順 − 無作為）{beta:+.2f}pt')

    # ===== 全セルの表（不採用でも残す・報告用） =====
    print('\n\n=== 確認期の全セル（参考・判定には使わない） ===')
    for bt in TYPES:
        print(f'\n[{bt}] 回収率% — 上段 AI×市場 / 下段 人気順')
        print(f'{"帯":>9} ' + ' '.join(f'k={k:<6}' for k in KS))
        for name, lo, hi in BANDS:
            sub = [r for r in cfm if lo <= r['conf'] < hi]
            a = [(f'{roi(sub,k,bt):6.1f} ' if (bt != 'sanrenpuku' or k >= 3) and roi(sub, k, bt) is not None else '   —   ') for k in KS]
            b = [(f'{roi(sub,k,bt,key="pop"):6.1f} ' if (bt != 'sanrenpuku' or k >= 3) and roi(sub, k, bt, key='pop') is not None else '   —   ') for k in KS]
            print(f'{name:>9} ' + ' '.join(a) + f'  (N={len(sub)})')
            print(f'{"":>9} ' + ' '.join(b))

    print('\n=== 判定 ===')
    for bt in TYPES:
        print(f'  {bt}: {verdict.get(bt, "セルを選べず")}')


if __name__ == '__main__':
    main()
