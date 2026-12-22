"""Step 4 — 単勝プールの公正価格に対して割安な馬連・ワイド・馬単を買う。

事前登録: xpool/CRITERIA_XPOOL.md
🔴 測定は1回。k の格子・arm・除外・基準は事前に確定したものから動かさない。
🔴 本番を1バイトも変えない（読むのは data/keiba.db だけ。data/ に書かない）。

盤がまだ溜まっていない間は「データ待ち」と現状だけを出して終わる
（`pool_snapshots` は 2026-12-13 から埋まり始める）。
"""
import sqlite3
import sys

import numpy as np

sys.path.insert(0, '.')
from src.betting import fair_price as fp                               # noqa: E402
from src.scraper import pool_odds as po                               # noqa: E402

DB = 'data/keiba.db'

# 🔑 EV>1 ⟺ R > 1/(1−控除率)。線以下の k は算数で除外（測らない）。
K_GRID = {
    'umaren': [1.35, 1.5, 1.75, 2.0],     # 線 1.290
    'wide':   [1.35, 1.5, 1.75, 2.0],     # 線 1.290
    'umatan': [1.40, 1.5, 1.75, 2.0],     # 線 1.333
}
BET_TYPES = ('umaren', 'wide', 'umatan')
ARMS = {'A 15分前': 15.0, 'C 7分前': 7.0, 'B 3分前': 3.0}
# 🔴 C は 2026-12-14 に追加（博士の決定・アラートを7分前に出すため）。
#    盤は mtp が**最も近い** arm に1つだけ割り当てる（±6分の窓だと7分前の盤が
#    A・B にも二重に入る）。境目は 11分 / 5分。

BOOT, SHUFFLE, INJECT = 10_000, 200, 0.50
MIN_CONFIRM_RACES = 300
MIN_POINTS, MIN_BUYABLE = 50, 50
MAX_DROP_PCT, MAX_BOOK_BAD_PCT, MAX_AXIS_INFERRED_PCT = 20.0, 20.0, 1.0
MAX_NEEDED_ROI = 150.0     # 🔴 これを超えるなら「測定不能」
TAN_BOOK = (1.10, 1.45)
TAN_MATCH_SEC = 120
SEED = 20261210

rng = np.random.default_rng(SEED)


def nearest_arm(mtp):
    """盤の mtp に最も近い arm の目標分を返す（1つの盤は1つの arm にだけ入る）。"""
    return min(ARMS.values(), key=lambda t: (abs(mtp - t), t))


def _secs(a, b):
    import datetime as dt
    try:
        return abs((dt.datetime.fromisoformat(a)
                    - dt.datetime.fromisoformat(b)).total_seconds())
    except Exception:
        return 1e9


def load():
    """(races, drop, report) を返す。races は券種・arm ごとの盤つき。"""
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    have = c.execute("select count(*) from sqlite_master "
                     "where type='table' and name='pool_snapshots'").fetchone()[0]
    if not have:
        c.close()
        return None, {'pool_snapshots 表が無い': 1}, {}

    pools = {}
    for r in c.execute("""select race_id, bet_type, combo, odds_min, odds_max,
                                 captured_at, source, minutes_to_post, n_horses,
                                 n_combos, book_ok, axis_inferred
                            from pool_snapshots"""):
        key = (r['race_id'], r['captured_at'], r['bet_type'])
        p = pools.setdefault(key, {'combos': {}, 'meta': dict(r)})
        p['combos'][r['combo']] = (r['odds_min'], r['odds_max'])
    if not pools:
        c.close()
        return None, {'pool_snapshots が空（12-13 から埋まる）': 1}, {}

    ties = {x[0] for x in c.execute(
        "select race_id from race_predictions where actual_place in (1,2,3) "
        "group by race_id, actual_place having count(*) > 1")}

    tan = {}
    for r in c.execute("select race_id, captured_at, horse_num, tansho "
                       "from odds_snapshots where tansho > 0"):
        tan.setdefault(r['race_id'], {}).setdefault(
            r['captured_at'], {})[int(r['horse_num'])] = float(r['tansho'])

    # 🔴 出走しなかった馬（2026-12-20）。JRAのオッズページには取消馬の行が
    #    **オッズ付きで残り**、締切1〜2分前まで載ったままになる。
    #    ⚠ **盤から外してはいけない。** 外すと単勝Σが壊れる（実測: 72レースの
    #      中央値 1.2687 → 1.2467、最悪の1レースは **0.9565**＝物理的にありえない）。
    #      あのオッズは「その馬を含むプール」が付けた値なので、抜いて正規化すると
    #      存在しなかった盤の確率になる。盤はそのまま使う。
    #    🔴 直すのは**決済のほう**。非出走馬を含む買い目は JRA では**返還**される。
    #      `pay` に行が無いので従来は0円＝全損として数えていた（ROIを下振れさせる）。
    scr = {}
    for r in c.execute("select race_id, horse_num from odds_snapshots "
                       "where is_scratched = 1 group by 1, 2"):
        scr.setdefault(r['race_id'], set()).add(int(r['horse_num']))

    pay = {}
    for r in c.execute("select race_id, bet_type, combo, payout from race_dividends"):
        pay.setdefault((r['race_id'], r['bet_type']), {})[r['combo']] = float(r['payout'])
    c.close()

    out, drop, rep = [], {}, {'book_ok=0': 0, 'axis_inferred>0': 0, '盤': 0}

    def bump(k):
        drop[k] = drop.get(k, 0) + 1

    for (rid, cap, bt), p in sorted(pools.items()):
        rep['盤'] += 1
        m = p['meta']
        if m['book_ok'] == 0:
            rep['book_ok=0'] += 1
        if (m['axis_inferred'] or 0) > 0:
            rep['axis_inferred>0'] += 1
        if rid in ties:
            bump('同着'); continue
        pk = pay.get((rid, bt))
        if not pk:
            bump('払戻なし'); continue
        snaps = tan.get(rid) or {}
        best = min(snaps, key=lambda s: _secs(s, cap), default=None)
        if best is None or _secs(best, cap) > TAN_MATCH_SEC:
            bump('単勝盤が近くに無い'); continue
        tb_map = snaps[best]
        if any(not (1 <= n <= 18) for n in tb_map):
            bump('馬番範囲外'); continue
        tb = sum(1.0 / o for o in tb_map.values())
        if not (TAN_BOOK[0] <= tb <= TAN_BOOK[1]):
            bump('単勝Σ'); continue
        if (m['axis_inferred'] or 0) > 0:
            bump('軸馬を推測した盤'); continue
        if any((v[0] or 0) < 1.0 for v in p['combos'].values()):
            bump('オッズ1.0未満'); continue
        out.append({'id': rid, 'cap': cap, 'bt': bt, 'tan': tb_map,
                    'scr': scr.get(rid, set()),
                    'combos': p['combos'], 'pay': pk,
                    'mtp': m['minutes_to_post'], 'n_horses': m['n_horses'],
                    'date': rid[:8], 'tan_book': tb})
    return out, drop, rep


def ratios(r, side='min'):
    probs = fp.fair_probabilities(r['tan'], bet_types=(r['bt'],))[r['bt']]
    t = fp.TAKEOUT[r['bt']]
    i = 0 if side == 'min' else 1
    out = {}
    for key, prob in probs.items():
        # 🔴 盤のキー表記は `race_dividends.combo` と同じ（pool_odds.combo_key）。
        #    ここで別の作り方をすると黙って1件も一致しなくなる。
        combo = po.combo_key(key)
        o = r['combos'].get(combo)
        if not o or prob <= 0:
            continue
        v = o[i] if o[i] else o[0]
        if v and v > 0:
            out[combo] = v / ((1.0 - t) / prob)
    return out


def _refunded(r, combo):
    """非出走馬を含む買い目か。JRAはこの馬券を**返還**する（元本が戻る）。"""
    if not r.get('scr'):
        return False
    try:
        nums = {int(x) for x in str(combo).split('-')}
    except ValueError:
        return False
    return bool(nums & r['scr'])


def bet_race(r, k, side='min', boost=None):
    picks = [c for c, v in ratios(r, side).items() if v >= k]
    if not picks:
        return 0.0, 0.0, []
    ret = 0.0
    for c in picks:
        # 🔴 返還は「外れ」ではない。元本100円がそのまま戻る（2026-12-20）。
        #    `pay` に行が無いので 0円＝全損として数えていた（ROI が下振れする）。
        #    注入（対照群B）も返還にはかけない。
        if _refunded(r, c):
            ret += 100.0
            continue
        v = r['pay'].get(c, 0.0)
        if boost and c in boost:
            v *= (1.0 + INJECT)
        ret += v
    return ret, 100.0 * len(picks), picks


def roi_rows(rows, k, side='min', boost_map=None):
    out = []
    for r in rows:
        ret, stake, picks = bet_race(r, k, side, (boost_map or {}).get(r['id']))
        if stake > 0:
            out.append((ret, stake, len(picks)))
    return out


def roi(pairs):
    s = sum(x[1] for x in pairs)
    return (100.0 * sum(x[0] for x in pairs) / s) if s > 0 else 0.0


def boot_roi(pairs):
    a = np.array([x[0] for x in pairs]); b = np.array([x[1] for x in pairs])
    n = len(a); out = np.empty(BOOT)
    for i in range(BOOT):
        idx = rng.integers(0, n, n)
        s = b[idx].sum()
        out[i] = 100.0 * a[idx].sum() / s if s > 0 else 0.0
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main():
    rows, drop, rep = load()
    print('=' * 78)
    print('Step 4 — 割安な馬連・ワイド・馬単を買う（単勝プールの公正価格に対して）')
    print('=' * 78)
    if rows is None:
        print(f'■ データ待ち: {drop}')
        print('  盤は #418 の収集で 2026-12-13（土）から埋まり始める。')
        print(f'  目標: 券種 × arm ごとに確認期 {MIN_CONFIRM_RACES} レース'
              '（見込み 2027-04 ごろ・CRITERIA_XPOOL.md §7）')
        return
    print(f'盤 {rep["盤"]} / 使えた {len(rows)} / 除外 {drop}')
    print(f'[報告のみ] book_ok=0 {rep["book_ok=0"]} / '
          f'axis_inferred>0 {rep["axis_inferred>0"]}')

    print('\n--- 中止条件 ---')
    stop = []
    n_all = rep['盤']
    for label, got, lim, code in (
            ('2. 除外 < 20%', 100.0 * sum(drop.values()) / max(1, n_all), MAX_DROP_PCT, 2),
            ('3. book_ok=0 < 20%', 100.0 * rep['book_ok=0'] / max(1, n_all), MAX_BOOK_BAD_PCT, 3),
            ('4. axis_inferred>0 < 1%', 100.0 * rep['axis_inferred>0'] / max(1, n_all),
             MAX_AXIS_INFERRED_PCT, 4)):
        ok = got < lim
        print(f'{label:26s}: {got:.2f}% {"OK" if ok else "STOP"}')
        if not ok:
            stop.append(code)
    print(f'6. 🟢 センチネル: {drop}')

    verdicts = []
    for bt in BET_TYPES:
        for arm, target in ARMS.items():
            sub = [r for r in rows if r['bt'] == bt and r['mtp'] is not None
                   and nearest_arm(r['mtp']) == target and abs(r['mtp'] - target) <= 6.0]
            dates = sorted({r['date'] for r in sub})
            if len(sub) < 2 * MIN_CONFIRM_RACES:
                print(f'\n■ {bt} / {arm}: レース {len(sub)} '
                      f'(探索+確認で {2 * MIN_CONFIRM_RACES} 必要) → データ待ち')
                continue
            cut = dates[len(dates) // 2]
            ex = [r for r in sub if r['date'] < cut]
            cf = [r for r in sub if r['date'] >= cut]
            if len(cf) < MIN_CONFIRM_RACES:
                print(f'\n■ {bt} / {arm}: 確認期 {len(cf)} < {MIN_CONFIRM_RACES} STOP')
                stop.append(1)
                continue
            cands = []
            for k in K_GRID[bt]:
                p = roi_rows(ex, k)
                if sum(x[2] for x in p) >= MIN_POINTS and len(p) >= MIN_BUYABLE:
                    cands.append((k, p))
            if not cands:
                print(f'\n■ {bt} / {arm}: 探索期に点数{MIN_POINTS}以上かつ'
                      f'買えたレース{MIN_BUYABLE}以上の k が無い STOP')
                stop.append(8)
                continue
            k, ex_p = max(cands, key=lambda kp: roi(kp[1]))
            cf_p = roi_rows(cf, k)
            n_pt = sum(x[2] for x in cf_p)
            print(f'\n■ {bt} / {arm}  k={k}（探索 {roi(ex_p):.2f}% / '
                  f'{len(ex_p)}レース・{sum(x[2] for x in ex_p)}点）')
            if n_pt < MIN_POINTS or len(cf_p) < MIN_BUYABLE:
                print(f'   確認期 {len(cf_p)}レース・{n_pt}点 → 中止条件7 STOP')
                stop.append(7)
                continue
            r_cf = roi(cf_p)
            lo, hi = boot_roi(cf_p)
            # 🔴 §6: 判定の前に検出できる線を実測から計算する
            needed = 100.0 + (r_cf - lo)
            print(f'   確認期 {len(cf)}レース中 買えた {len(cf_p)} '
                  f'({100.0 * len(cf_p) / len(cf):.1f}%) / {n_pt}点 '
                  f'/ 1レース平均 {n_pt / len(cf_p):.1f}点')
            print(f'   ROI {r_cf:.2f}%  95%CI [{lo:.2f}, {hi:.2f}] '
                  f'(幅 {hi - lo:.1f}pt)')
            print(f'   🔴 CI下限が100%を超えるのに必要な点推定値: {needed:.1f}%')
            if needed > MAX_NEEDED_ROI:
                print(f'   → {MAX_NEEDED_ROI}% 超のため **測定不能**（中止条件9）')
                stop.append(9)
                verdicts.append((bt, arm, k, r_cf, lo, hi, None))
                continue
            rr = np.array([v for r in cf for v in ratios(r).values()])
            print(f'   [報告のみ] R の中央 {np.median(rr):.4f} / '
                  f'95%点 {np.percentile(rr, 95):.4f} / 最大 {rr.max():.4f}')

            g = np.random.default_rng(SEED + 3)
            nulls = np.empty(SHUFFLE)
            for s in range(SHUFFLE):
                tr = ts = 0.0
                for r in cf:
                    _, _, picks = bet_race(r, k)
                    m = len(picks)
                    if not m:
                        continue
                    allc = list(r['combos'])
                    pick = g.choice(len(allc), size=min(m, len(allc)), replace=False)
                    tr += sum(r['pay'].get(allc[i], 0.0) for i in pick)
                    ts += 100.0 * len(pick)
                nulls[s] = 100.0 * tr / ts if ts > 0 else 0.0
            am, asd = float(nulls.mean()), float(nulls.std(ddof=1))
            a95 = float(np.percentile(nulls, 95))

            worst = max(range(len(cf_p)), key=lambda i: cf_p[i][0])
            dp = [p for i, p in enumerate(cf_p) if i != worst]
            lo_d, _ = boot_roi(dp)

            g2 = np.random.default_rng(SEED + 4)
            boost = {}
            for r in cf:
                allc = list(r['combos'])
                boost[r['id']] = {allc[i] for i in g2.choice(
                    len(allc), size=max(1, len(allc) // 4), replace=False)}
            got = roi(roi_rows(cf, k, boost_map=boost)) - r_cf
            want = 0.0
            tot_s = sum(x[1] for x in cf_p)
            for r in cf:
                _, _, picks = bet_race(r, k)
                for cmb in picks:
                    if cmb in boost.get(r['id'], ()):
                        want += r['pay'].get(cmb, 0.0) * INJECT
            want = 100.0 * want / tot_s if tot_s > 0 else 0.0

            c1, c2, c3 = lo > 100.0, r_cf > a95, lo_d > 100.0
            print(f'   基準1 CI下限 > 100%        : {"PASS" if c1 else "FAIL"}')
            print(f'   対照群A 帰無 平均 {am:.2f}% (σ {asd:.2f}) / 95%点 {a95:.2f}%')
            print(f'   基準2 実測 > 帰無の95%点   : {"PASS" if c2 else "FAIL"}')
            print(f'   最大払戻1件を抜く: CI下限 {lo_d:.2f}%')
            print(f'   基準3 抜いても CI下限>100% : {"PASS" if c3 else "FAIL"}')
            print(f'   対照群B ずれ {got - want:+.3f}pt（注入 {want:+.2f}pt）'
                  f'{" OK" if abs(got - want) < 0.5 else " NG"}')
            mx = roi_rows(cf, k, side='max')
            print(f'   [感度] max 側: ROI {roi(mx):.2f}% / {len(mx)}レース'
                  if mx else '   [感度] max 側: 買う組なし')
            print(f'   判定: {"合格" if (c1 and c2 and c3) else "不合格"}')
            verdicts.append((bt, arm, k, r_cf, lo, hi, c1 and c2 and c3))

    if not verdicts:
        print('\n■ まだ判定できる券種 × arm が無い。データ待ち。')
        return
    print('\n' + '=' * 78)
    print('まとめ')
    print('=' * 78)
    for bt, arm, k, r, lo, hi, ok in verdicts:
        s = '測定不能' if ok is None else ('合格' if ok else '不合格')
        print(f'  {bt:8s} {arm:8s} k={k}  ROI {r:7.2f}%  '
              f'CI[{lo:7.2f},{hi:7.2f}]  {s}')
    for bt in BET_TYPES:
        v = [x for x in verdicts if x[0] == bt]
        c_ok = any(x[1].startswith('C') and x[6] for x in v)
        ab_ok = any(x[1][0] in 'AB' and x[6] for x in v)
        if c_ok and ab_ok:
            print(f'\n🟢 {bt}: C 7分前 合格 ＋ A/B のどちらかも合格（アラートの候補）。'
                  '🔴 ただし採用はしない（複勝で不採用なので2経路一致ではない・3つ目の確認が要る）')
        elif v:
            print(f'\n🔴 {bt}: 不採用（合格 {sum(1 for x in v if x[6])} / {len(v)} arm）')


if __name__ == '__main__':
    sys.exit(main())
