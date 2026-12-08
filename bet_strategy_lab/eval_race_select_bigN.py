"""BET_07 — レースの属性で絞ると回収率は上がるか（history.db・12,482レース）

事前登録: bet_strategy_lab/CRITERIA_BET_07_race_select_bigN.md
🔴 測定は1回。基準・ビン・期間は事前に確定したものから動かさない。
🔴 本番を1バイトも変えない（読むのは data/history.db だけ）。
"""
import sqlite3, statistics, sys
import numpy as np

DB = 'data/history.db'
EXPLORE = ('2023-01-07', '2024-11-24')   # 🔴 2024-11-25〜12-31 は history.db に無い
CONFIRM = ('2025-01-01', '2026-12-06')
BOOT, SHUFFLE, INJECT = 10_000, 200, 100.0
MIN_EXPLORE_N, EFFECT_MIN, MIN_CONFIRM = 300, 5.0, 3000
HIT_LO, HIT_HI = 60.0, 72.0
SEED = 20261208

rng = np.random.default_rng(SEED)


def field_bin(n):
    if n is None: return None
    return '〜8' if n <= 8 else '9-12' if n <= 12 else '13-15' if n <= 15 else '16-18'


def load():
    c = sqlite3.connect(DB); c.row_factory = sqlite3.Row
    bad = {r[0] for r in c.execute(
        "select distinct race_id from horse_history where popularity = 99")}
    rows = c.execute("""
        select h.race_id, h.date, h.place, h.fukusho_payout, h.class_grade,
               h.racecourse, r.num_finishers, r.surface, r.distance,
               r.track_condition, r.race_num
          from horse_history h
          join race_history r on r.race_id = h.race_id
         where h.popularity = 1
         order by h.date, h.race_id""").fetchall()
    c.close()

    out, drop = [], {'sentinel': 0, 'payout': 0, 'axis': 0}
    for r in rows:
        if r['race_id'] in bad:
            drop['sentinel'] += 1; continue
        hit = r['place'] is not None and r['place'] <= 3
        pay = r['fukusho_payout']
        if hit and (pay is None or pay <= 0):
            drop['payout'] += 1; continue
        cls = (r['class_grade'] or '').strip()
        fb = field_bin(r['num_finishers'])
        if cls in ('', 'オープン') or fb is None:
            drop['axis'] += 1; continue
        out.append({'id': r['race_id'], 'date': r['date'],
                    'ret': float(pay) if hit else 0.0, 'hit': 1 if hit else 0,
                    'クラス': cls, '頭数': fb, '会場': (r['racecourse'] or '不明'),
                    '芝ダ': (r['surface'] or '不明'),
                    '距離': ('〜1400' if (r['distance'] or 0) <= 1400 else
                             '1401-1800' if (r['distance'] or 0) <= 1800 else
                             '1801-2200' if (r['distance'] or 0) <= 2200 else '2201+'),
                    '馬場': (r['track_condition'] or '不明'),
                    'R': ('1-4R' if (r['race_num'] or 0) <= 4 else
                          '5-8R' if (r['race_num'] or 0) <= 8 else '9-12R')})
    return out, drop


def roi(rs):
    return (sum(r['ret'] for r in rs) / (100.0 * len(rs)) * 100.0) if rs else 0.0


def hitrate(rs):
    return (100.0 * sum(r['hit'] for r in rs) / len(rs)) if rs else 0.0


def boot_diff(sub, allr):
    """差（部分集合 − 全体）のブートストラップ95%CI。レース単位で再抽出。"""
    sub_r = np.array([r['ret'] for r in sub]); all_r = np.array([r['ret'] for r in allr])
    d = np.empty(BOOT)
    for i in range(BOOT):
        a = sub_r[rng.integers(0, len(sub_r), len(sub_r))].mean()
        b = all_r[rng.integers(0, len(all_r), len(all_r))].mean()
        d[i] = a - b
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def control_a(allr, axis, n_pick):
    """ビンのラベルをレース間で入れ替え、同じ大きさの部分集合の差の分布を見る。"""
    r = np.array([x['ret'] for x in allr]); base = r.mean()
    out = np.empty(SHUFFLE)
    for i in range(SHUFFLE):
        idx = rng.permutation(len(r))[:n_pick]
        out[i] = r[idx].mean() - base
    return float(out.mean()), float(out.std(ddof=1)), float(np.percentile(out, 95))


def control_b(sub, allr):
    """選んだビンの的中行に +INJECT。差が +INJECT×的中率 ぶん動くか。"""
    before = roi(sub) - roi(allr)
    inj = [dict(x, ret=(x['ret'] + INJECT if x['hit'] else x['ret'])) for x in sub]
    after = roi(inj) - roi(allr)
    want = INJECT * (hitrate(sub) / 100.0)
    return after - before, want


def table(rs, axis):
    ks = sorted({r[axis] for r in rs})
    return [(k, [r for r in rs if r[axis] == k]) for k in ks]


def main():
    rows, drop = load()
    ex = [r for r in rows if EXPLORE[0] <= r['date'] <= EXPLORE[1]]
    cf = [r for r in rows if CONFIRM[0] <= r['date'] <= CONFIRM[1]]

    print('=' * 78)
    print('BET_07 — レースの属性で絞ると回収率は上がるか（確定1番人気の複勝1点）')
    print('=' * 78)
    print(f'母集団 {len(rows)} レース（探索 {len(ex)} / 確認 {len(cf)}）')
    print(f'除外: pop=99 を含む {drop["sentinel"]} / 配当なし {drop["payout"]} / 軸なし {drop["axis"]}')

    print('\n--- 中止条件 ---')
    stop = []
    ok = len(cf) >= MIN_CONFIRM
    print(f'1. 確認期 >= {MIN_CONFIRM}        : {len(cf)} {"OK" if ok else "STOP"}')
    if not ok: stop.append(1)
    pr = 100.0 * drop['payout'] / max(1, len(rows) + drop['payout'] + drop['sentinel'] + drop['axis'])
    ok = pr < 1.0
    print(f'2. 配当なし < 1%            : {pr:.2f}% {"OK" if ok else "STOP"}')
    if not ok: stop.append(2)
    h = hitrate(rows); ok = HIT_LO <= h <= HIT_HI
    print(f'3. 複勝的中率 {HIT_LO}-{HIT_HI}%     : {h:.2f}% {"OK" if ok else "STOP"}')
    if not ok: stop.append(3)
    print(f'7. センチネル除外           : pop=99 を含む {drop["sentinel"]} レースを外した OK')
    for ax in ('クラス', '頭数', '会場'):
        big = [k for k, s in table(ex, ax) if len(s) >= MIN_EXPLORE_N]
        ok = len(big) >= 2
        print(f'6. {ax} 探索 N>={MIN_EXPLORE_N} のビン>=2 : {len(big)} {"OK" if ok else "STOP"}')
        if not ok: stop.append(6)
    if stop:
        print('\n*** 中止条件が発火した。測定しない。 ***'); return

    base_cf, base_ex = roi(cf), roi(ex)
    print(f'\n絞らない全体: 探索 {base_ex:.2f}% / 確認 {base_cf:.2f}%（確認の的中 {hitrate(cf):.1f}%）')

    print('\n' + '=' * 78)
    print('判定（3軸・探索期でビンを選び確認期で測る）')
    print('=' * 78)
    verdicts = []
    for ax in ('クラス', '頭数', '会場'):
        cands = [(k, s) for k, s in table(ex, ax) if len(s) >= MIN_EXPLORE_N]
        pick, psub = max(cands, key=lambda kv: roi(kv[1]))
        csub = [r for r in cf if r[ax] == pick]
        d = roi(csub) - base_cf
        lo, hi = boot_diff(csub, cf)
        am, asd, a95 = control_a(cf, ax, len(csub))
        bd, bw = control_b(csub, cf)
        lim = 2 * asd / (SHUFFLE ** 0.5)
        c1, c2 = not (lo <= 0 <= hi), d >= EFFECT_MIN
        print(f'\n■ {ax} → 探索で選んだビン「{pick}」（探索 {roi(psub):.2f}% / N={len(psub)}）')
        print(f'   確認 {roi(csub):.2f}% / N={len(csub)} / 的中 {hitrate(csub):.1f}%')
        print(f'   差 {d:+.2f}pt   95%CI [{lo:+.2f}, {hi:+.2f}]')
        print(f'   基準1 CIが0を含まない : {"PASS" if c1 else "FAIL"}')
        print(f'   基準2 点差 >= +{EFFECT_MIN}pt   : {"PASS" if c2 else "FAIL"}')
        print(f'   対照群A 帰無 mean {am:+.3f}pt (線 {lim:.3f}) '
              f'{"0中心 OK" if abs(am) < lim else "0中心でない NG"} / 95%点 {a95:+.2f}pt '
              f'→ 実測は{"超えた" if d > a95 else "超えない"}')
        print(f'   対照群B ずれ {bd - bw:+.3f}pt（注入 {bw:+.1f}pt）'
              f'{" OK" if abs(bd - bw) < 0.5 else " NG"}')
        print(f'   判定: {"合格" if (c1 and c2) else "不合格"}')
        verdicts.append((ax, pick, roi(csub), d, lo, hi, c1 and c2))

    print('\n' + '=' * 78)
    print('全ビンの表（確認期・判定には使わない）')
    print('=' * 78)
    for ax in ('クラス', '頭数', '会場', '芝ダ', '距離', '馬場', 'R'):
        mark = '' if ax in ('クラス', '頭数', '会場') else '  [報告のみ]'
        print(f'\n[{ax}]{mark}')
        for k, s in sorted(table(cf, ax), key=lambda kv: -roi(kv[1])):
            e = [r for r in ex if r[ax] == k]
            print(f'   {k:10s} 確認N={len(s):5d} ROI {roi(s):6.2f}% 的中 {hitrate(s):5.1f}%'
                  f'  (探索 {roi(e):6.2f}% N={len(e)})')

    print('\n' + '=' * 78)
    print('まとめ')
    print('=' * 78)
    for ax, pick, r, d, lo, hi, p in verdicts:
        print(f'  {ax:5s} {pick:8s} {r:6.2f}%  差 {d:+6.2f}pt  CI[{lo:+6.2f},{hi:+6.2f}]  '
              f'{"合格" if p else "不合格"}')
    print(f'\n合格した軸: {sum(1 for v in verdicts if v[6])} / 3')


if __name__ == '__main__':
    sys.exit(main())
