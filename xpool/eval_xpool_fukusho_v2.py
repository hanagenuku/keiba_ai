"""Step 4（複勝版・V2）— 単勝プールの公正価格に対して割安な複勝だけを買う。

事前登録: xpool/CRITERIA_XPOOL_FUKUSHO_V2.md
🔴 測定は1回。k の格子・期間・arm・基準は事前に確定したものから動かさない。
🔴 本番を1バイトも変えない（読むのは data/keiba.db だけ。data/ に書かない）。
"""
import sqlite3
import sys

import numpy as np

sys.path.insert(0, '.')
from src.betting import fair_price as fp                               # noqa: E402

DB = 'data/keiba.db'
K_GRID = [1.3, 1.4, 1.5, 2.0]        # 🔴 k <= 1.25 は算数で負けるので入れない
TAKEOUT_FUKU = fp.TAKEOUT['fukusho']
ARMS = {
    'A chokuzen (発走15分前)': ('chokuzen', ('2026-06', '2026-07'),
                                ('2026-08', '2026-09', '2026-10',
                                 '2026-11', '2026-12')),
    'B auto (発走1.1分前)': ('auto', ('2026-09', '2026-10'),
                             ('2026-11', '2026-12')),
}
BOOT, SHUFFLE = 10_000, 200
MIN_CONFIRM, MAX_DROP_PCT = 120, 20.0
# 🔴 V1 の欠陥①: k の選択に点数の下限が無く、探索期2点の k=2.0 が選ばれた。
MIN_EXPLORE_POINTS = 30
MIN_CONFIRM_POINTS = 30
INJECT = 0.50
TAN_BOOK = (1.10, 1.45)
# 🔴 V1 の欠陥②: 複勝 Σ の固定窓は（a）5〜7頭の2着払い（理論 2.50）を捨て、
#    （b）圧倒的1番人気で複勝が 1.0倍の床に当たるレース（構造・壊れていない）も
#    捨てていた。V2 は除外に使わず**報告のみ**にする。
FUKU_ODDS_FLOOR = 1.0
SEED = 20261209

rng = np.random.default_rng(SEED)


def load():
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row

    ties = {r[0] for r in c.execute(
        "select race_id from race_predictions where actual_place in (1,2,3) "
        "group by race_id, actual_place having count(*) > 1")}

    pay = {}
    for r in c.execute("select race_id, combo, payout from race_dividends "
                       "where bet_type = 'fukusho'"):
        try:
            pay.setdefault(r['race_id'], {})[int(r['combo'])] = float(r['payout'])
        except (TypeError, ValueError):
            continue

    boards = {}
    for r in c.execute("""
            with last as (select race_id, max(captured_at) ca
                            from odds_snapshots group by 1)
            select o.race_id, o.source, substr(o.captured_at, 1, 7) ym,
                   o.horse_num, o.tansho, o.fukusho, o.fukusho_min
              from odds_snapshots o
              join last l on l.race_id = o.race_id and l.ca = o.captured_at"""):
        b = boards.setdefault(r['race_id'],
                              {'src': r['source'], 'ym': r['ym'],
                               'tan': {}, 'fuku': {}, 'fmin': {}})
        n = r['horse_num']
        if n is None:
            continue
        n = int(n)
        if r['tansho'] and r['tansho'] > 0:
            b['tan'][n] = float(r['tansho'])
        if r['fukusho'] and r['fukusho'] > 0:
            b['fuku'][n] = float(r['fukusho'])
        if r['fukusho_min'] and r['fukusho_min'] > 0:
            b['fmin'][n] = float(r['fukusho_min'])

    # 🔴 出走しなかった馬（2026-12-20）。オッズページには取消馬の行が**オッズ付きで
    #    残る**。⚠ 盤から外さないこと（外すと単勝Σが壊れる。72レースの中央値
    #    1.2687 → 1.2467、最悪の1レースは 0.9565＝ありえない値）。直すのは決済で、
    #    非出走馬の馬券は JRA では**返還**される（元本が戻る）。
    scr = {}
    for r in c.execute("select race_id, horse_num from odds_snapshots "
                       "where is_scratched = 1 group by 1, 2"):
        scr.setdefault(r['race_id'], set()).add(int(r['horse_num']))
    c.close()

    rows = []
    drop = {'同着': 0, '払戻なし': 0, '単勝Σ': 0, '複勝1.0未満': 0,
            '馬番範囲外': 0, '盤が欠けている': 0, '払戻件数が規則と違う': 0}
    report = {'複勝Σ_5-7': [], '複勝Σ_8+': [], '床1.0の馬': 0}
    for rid, b in sorted(boards.items()):
        if rid in ties:
            drop['同着'] += 1
            continue
        p = pay.get(rid)
        if not p:
            drop['払戻なし'] += 1
            continue
        tan, fuku = b['tan'], b['fuku']
        if not tan or not fuku or set(tan) != set(fuku):
            drop['盤が欠けている'] += 1
            continue
        n = len(tan)
        if any(not (1 <= x <= 18) for x in tan):
            drop['馬番範囲外'] += 1
            continue
        tb = sum(1.0 / o for o in tan.values())
        if not (TAN_BOOK[0] <= tb <= TAN_BOOK[1]):
            drop['単勝Σ'] += 1
            continue
        if any(o < FUKU_ODDS_FLOOR for o in fuku.values()):
            drop['複勝1.0未満'] += 1
            continue
        fb = sum(1.0 / o for o in fuku.values())
        # 🔴 Σ は除外に使わない（報告のみ）。頭数別に分けて持つ。
        report['複勝Σ_5-7' if n < 8 else '複勝Σ_8+'].append(fb)
        report['床1.0の馬'] += sum(1 for o in fuku.values() if abs(o - 1.0) < 1e-9)
        want = 3 if n >= 8 else 2 if n >= 5 else 0
        if want == 0 or len(p) != want:
            drop['払戻件数が規則と違う'] += 1
            continue
        rows.append({'id': rid, 'src': b['src'], 'ym': b['ym'],
                     'tan': tan, 'fuku': fuku, 'fmin': b['fmin'],
                     'scr': scr.get(rid, set()),
                     'pay': p, 'n': n, 'tan_book': tb, 'fuku_book': fb})
    return rows, drop, report


def ratios(r, side='mid'):
    """各馬の R = 実複勝オッズ / 公正複勝オッズ。"""
    probs = fp.fair_probabilities(r['tan'], bet_types=('fukusho',))['fukusho']
    book = r['fmin'] if side == 'min' else r['fuku']
    out = {}
    for num, prob in probs.items():
        o = book.get(num)
        if not o or prob <= 0:
            continue
        out[num] = o / ((1.0 - TAKEOUT_FUKU) / prob)
    return out


def bet_race(r, k, side='mid', boost=None):
    """R >= k の馬を100円ずつ。戻りは (払戻合計, 賭け金合計, 買った馬番)。"""
    picks = [n for n, v in ratios(r, side).items() if v >= k]
    if not picks:
        return 0.0, 0.0, []
    ret = 0.0
    for n in picks:
        # 🔴 非出走馬の馬券は返還される（2026-12-20）。`pay` に行が無いので
        #    0円＝全損として数えていた。注入（対照群B）も返還にはかけない。
        if n in r.get('scr', ()):
            ret += 100.0
            continue
        v = r['pay'].get(n, 0.0)
        if boost and n in boost:
            v *= (1.0 + INJECT)
        ret += v
    return ret, 100.0 * len(picks), picks


def roi_rows(rows, k, side='mid', boost_map=None):
    """レースごとの (払戻, 賭け金)。買わなかったレースは含めない。"""
    out = []
    for r in rows:
        ret, stake, picks = bet_race(r, k, side,
                                    (boost_map or {}).get(r['id']))
        if stake > 0:
            out.append((ret, stake, len(picks)))
    return out


def roi(pairs):
    s = sum(x[1] for x in pairs)
    return (100.0 * sum(x[0] for x in pairs) / s) if s > 0 else 0.0


def boot_roi(pairs):
    a = np.array([x[0] for x in pairs])
    b = np.array([x[1] for x in pairs])
    n = len(a)
    out = np.empty(BOOT)
    for i in range(BOOT):
        idx = rng.integers(0, n, n)
        s = b[idx].sum()
        out[i] = 100.0 * a[idx].sum() / s if s > 0 else 0.0
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main():
    rows, drop, report = load()
    n_all = len(rows) + sum(drop.values())
    print('=' * 78)
    print('Step 4（複勝版）— 単勝プールの公正価格に対して割安な複勝を買う')
    print('=' * 78)
    print(f'母集団 {len(rows)} レース / 候補 {n_all}')
    print(f'除外: {drop}')

    print('\n--- 中止条件 ---')
    stop = []
    pct = 100.0 * sum(drop.values()) / max(1, n_all)
    ok = pct < MAX_DROP_PCT
    print(f'2. 除外が {MAX_DROP_PCT}% 未満        : {pct:.2f}% {"OK" if ok else "STOP"}')
    if not ok:
        stop.append(2)
    pct3 = 100.0 * drop['払戻件数が規則と違う'] / max(1, n_all)
    ok = pct3 < 1.0
    print(f'3. 払戻件数が規則どおり >= 99% : 違反 {pct3:.2f}% {"OK" if ok else "STOP"}')
    if not ok:
        stop.append(3)
    print(f'5. 🟢 センチネル: 同着 {drop["同着"]} / 単勝Σ外れ {drop["単勝Σ"]} / '
          f'複勝1.0未満 {drop["複勝1.0未満"]} / 馬番範囲外 {drop["馬番範囲外"]} を除外した')
    import statistics as _st
    for key, want in (('複勝Σ_5-7', 2 / 0.80), ('複勝Σ_8+', 3 / 0.80)):
        v = report[key]
        if v:
            print(f'   [報告のみ] {key}: N={len(v)} 中央 {_st.median(v):.4f} '
                  f'（理論 {want:.3f}）範囲 {min(v):.3f}〜{max(v):.3f}')
    print(f'   [報告のみ] 複勝が 1.0倍の床に当たっている馬: {report["床1.0の馬"]} 頭')

    arms = {}
    for name, (src, ex_ym, cf_ym) in ARMS.items():
        ex = [r for r in rows if r['src'] == src and r['ym'] in ex_ym]
        cf = [r for r in rows if r['src'] == src and r['ym'] in cf_ym]
        arms[name] = (ex, cf)
        ok = len(cf) >= MIN_CONFIRM
        print(f'1. {name}: 探索 {len(ex)} / 確認 {len(cf)} (>= {MIN_CONFIRM}) '
              f'{"OK" if ok else "STOP"}')
        if not ok:
            stop.append(1)
        hits = [k for k in K_GRID if roi_rows(ex, k)]
        if not hits:
            stop.append(6)
            print(f'6. {name}: どの k でも買う馬がいない STOP')
        else:
            print(f'6. {name}: 買える k = {hits} OK')

    if stop:
        print(f'\n*** 中止条件 {sorted(set(stop))} が発火した。測定しない。 ***')
        return

    print('\n' + '=' * 78)
    print('判定（arm ごとに探索期で k を選び確認期で1回測る）')
    print('=' * 78)
    verdicts = []
    for name, (ex, cf) in arms.items():
        # 🔴 V2: 探索期の点数が MIN_EXPLORE_POINTS 以上の k だけを候補にする
        cands = [(k, roi_rows(ex, k)) for k in K_GRID]
        cands = [(k, p) for k, p in cands
                 if p and sum(x[2] for x in p) >= MIN_EXPLORE_POINTS]
        k, ex_p = max(cands, key=lambda kp: roi(kp[1]))
        cf_p = roi_rows(cf, k)
        if not cf_p:
            print(f'\n■ {name}: 確認期に買う馬が1頭もいない → 不合格')
            verdicts.append((name, k, 0.0, 0.0, 0.0, False))
            continue
        r_cf = roi(cf_p)
        n_bets_cf = sum(x[2] for x in cf_p)
        if n_bets_cf < MIN_CONFIRM_POINTS:
            print(f'\n■ {name}: 選ばれた k={k} の確認期の点数が '
                  f'{n_bets_cf} < {MIN_CONFIRM_POINTS} → 中止条件6 STOP')
            verdicts.append((name, k, r_cf, 0.0, 0.0, False))
            continue
        lo, hi = boot_roi(cf_p)

        # 対照群A: k は固定したまま、確認期で同じ点数を無作為な馬から選ぶ
        g = np.random.default_rng(SEED + 3)
        nulls = np.empty(SHUFFLE)
        for s in range(SHUFFLE):
            tot_r = tot_s = 0.0
            for r in cf:
                _, stake, picks = bet_race(r, k)
                m = len(picks)
                if m == 0:
                    continue
                cand = list(r['tan'])
                pick = g.choice(len(cand), size=min(m, len(cand)), replace=False)
                tot_r += sum(r['pay'].get(cand[i], 0.0) for i in pick)
                tot_s += 100.0 * len(pick)
            nulls[s] = 100.0 * tot_r / tot_s if tot_s > 0 else 0.0
        am, asd = float(nulls.mean()), float(nulls.std(ddof=1))
        a95 = float(np.percentile(nulls, 95))

        # 最大払戻1件を抜く
        worst = max(range(len(cf_p)), key=lambda i: cf_p[i][0])
        drop_p = [p for i, p in enumerate(cf_p) if i != worst]
        r_drop = roi(drop_p)
        lo_d, _ = boot_roi(drop_p)

        # 対照群B: 無作為な馬の払戻を +50%
        g2 = np.random.default_rng(SEED + 4)
        boost = {}
        for r in cf:
            cand = list(r['tan'])
            boost[r['id']] = {cand[i] for i in
                              g2.choice(len(cand), size=max(1, len(cand) // 4),
                                        replace=False)}
        inj = roi_rows(cf, k, boost_map=boost)
        got = roi(inj) - r_cf
        want = 0.0
        tot_s = sum(x[1] for x in cf_p)
        for r in cf:
            _, _, picks = bet_race(r, k)
            for n in picks:
                if n in boost.get(r['id'], ()):
                    want += r['pay'].get(n, 0.0) * INJECT
        want = 100.0 * want / tot_s if tot_s > 0 else 0.0

        c1 = lo > 100.0
        c2 = r_cf > a95
        c3 = lo_d > 100.0
        n_bets = sum(x[2] for x in cf_p)
        print(f'\n■ {name}')
        print(f'   探索期で選んだ k = {k}（探索 ROI {roi(ex_p):.2f}% / '
              f'{len(ex_p)}レース / {sum(x[2] for x in ex_p)}点）')
        print(f'   確認期 ROI {r_cf:.2f}%   95%CI [{lo:.2f}, {hi:.2f}]   '
              f'{len(cf_p)}レース / {n_bets}点')
        print(f'   基準1 CI下限 > 100%        : {"PASS" if c1 else "FAIL"}')
        print(f'   対照群A 帰無 平均 {am:.2f}% (σ {asd:.2f}) / 95%点 {a95:.2f}%')
        print(f'   基準2 実測 > 帰無の95%点    : {"PASS" if c2 else "FAIL"}')
        print(f'   最大払戻1件を抜く: ROI {r_drop:.2f}% / CI下限 {lo_d:.2f}%')
        print(f'   基準3 抜いても CI下限 > 100%: {"PASS" if c3 else "FAIL"}')
        print(f'   対照群B ずれ {got - want:+.3f}pt（注入 {want:+.2f}pt）'
              f'{" OK" if abs(got - want) < 0.5 else " NG"}')
        # 感度分析（min 側・判定には使わない）
        mp = roi_rows(cf, k, side='min')
        print(f'   [感度] min 側: ROI {roi(mp):.2f}% / {len(mp)}レース'
              if mp else '   [感度] min 側: 買う馬なし（fukusho_min が無い source）')
        print(f'   判定: {"合格" if (c1 and c2 and c3) else "不合格"}')
        verdicts.append((name, k, r_cf, lo, hi, c1 and c2 and c3))

    print('\n' + '=' * 78)
    print('まとめ')
    print('=' * 78)
    for n, k, r, lo, hi, ok in verdicts:
        print(f'  {n:26s} k={k}  ROI {r:7.2f}%  CI[{lo:7.2f},{hi:7.2f}]  '
              f'{"合格" if ok else "不合格"}')
    n_ok = sum(1 for v in verdicts if v[5])
    print(f'\n合格した arm: {n_ok} / {len(verdicts)}')
    print('→ ' + ('🟢 両 arm 合格。ただし採用はしない（馬連・ワイド・馬単での再現を待つ）'
                  if n_ok == len(verdicts) else '🔴 不採用'))


if __name__ == '__main__':
    sys.exit(main())
