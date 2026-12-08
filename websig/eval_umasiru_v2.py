# -*- coding: utf-8 -*-
"""websig/CRITERIA_UMASIRU_V2.md の測定段。

V1（`eval_umasiru.py`）からの違いは3つだけ:
  ① 窓が 2024-01-01〜2024-11-24（`popularity=99` が 0.00%・未読）
  ② 🔴 **センチネル検査**（中止条件7）: `popularity` の 99 と NULL の合計が 1% 超なら
     その列を使う指標（基準4・市場比較ゲート）を読まない。
     `docs/history_db_schema.md` L93「未取得時は99固定」を V1 で読まずに測定を1回壊した
  ③ 🔴 **母集団を記事の最多レースに一致した馬だけに絞る**（中止条件8）。
     型2 の推定量は「レース内の帯の差」なので同一レースが前提。V1 は 18% が別レースに散った
合格線（基準1〜5）と帯の分け方は `CRITERIA_RELIABILITY.md` §6 のまま。1つも動かさない。

取得段（fetch_umasiru.py）の parsed.json を history.db に結合して、
型2 の推定量（レース内のグレード帯の差）で基準1〜5 と市場比較ゲートを見る。

🔴 合格線は CRITERIA_RELIABILITY.md §6 の写し。新しい線を発明しない。
🔴 グレードのダミーを足すだけで出る下駄（2026-12-07 実測 +0.0019）は
   対照群A の平均を実測から引いて報告する。
🔴 本番の data/ には1バイトも書かない。

使い方: python3 websig/eval_umasiru.py
"""
import json
import os
import sqlite3
from collections import Counter, defaultdict

import numpy as np

CACHE = os.environ.get('UMASIRU_CACHE', '/tmp/claude-0/umasiru_cache_v2')
HIST = 'data/history.db'
TOP, MID, BOT = ('ＳＡ', 'Ｂ', 'ＣＤ')      # §4 の帯（取得前に固定）
JOIN_AHEAD = 7                              # lastmod +0〜+7日
SPLIT = '2024-06-01'                        # 基準5（前半 01〜05 / 後半 06〜11）
KFOLD = 5
SHUFFLE = 200
INJECT = 0.20
SEED = 20261208
MIN_N = 1000
DATE_MAX = '2024-11-24'   # history.db は 2024-11-25〜12-31 のレースが無い
SENTINEL_MAX = 0.01     # 中止条件7
SPILL_MAX = 0.20        # 中止条件8
POP_BINS = ((1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (6, 8), (9, 99))


def band(g):
    return TOP if g in TOP else (BOT if g in BOT else MID)


def pop_tertile(p):
    return 0 if p <= 3 else (1 if p <= 7 else 2)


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
    return th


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


def load_and_join():
    """記事ごとに最多レースを決め、そのレースに結合した馬だけを返す。"""
    with open(os.path.join(CACHE, 'parsed.json'), encoding='utf-8') as f:
        d = json.load(f)
    con = sqlite3.connect(HIST)
    con.row_factory = sqlite3.Row
    rows, late, nojoin, spill, vocab = [], 0, 0, 0, Counter()
    for a in d['articles']:
        lm = a['lastmod']
        cand = []
        for h in a['horses']:
            vocab[h['grade']] += 1
            hit = list(con.execute(
                """SELECT race_id, date, race_name, place, popularity, fukusho_payout
                   FROM horse_history
                   WHERE horse_name=? AND date>=? AND date<=date(?, '+%d day')
                     AND date<=? ORDER BY date LIMIT 1""" % JOIN_AHEAD,
                (h['name'], lm, lm, DATE_MAX)))
            if hit:
                r = hit[0]
                if r['place'] is None or r['popularity'] is None:
                    nojoin += 1
                    continue
                cand.append({'rid': r['race_id'], 'date': r['date'],
                             'race_name': r['race_name'] or '', 'name': h['name'],
                             'grade': h['grade'], 'band': band(h['grade']),
                             'y': 1 if int(r['place']) <= 3 else 0,
                             'win': 1 if int(r['place']) == 1 else 0,
                             'pop': int(r['popularity']),
                             'fuku': r['fukusho_payout'] or 0,
                             'lastmod': lm, 'url': a['url']})
                continue
            back = list(con.execute(
                """SELECT 1 FROM horse_history
                   WHERE horse_name=? AND date>=date(?, '-%d day') AND date<?
                   LIMIT 1""" % JOIN_AHEAD, (h['name'], lm, lm)))
            if back:
                late += 1
            else:
                nojoin += 1
        if not cand:
            continue
        # 🟢 V2: 最多レースだけ採る（型2 は同一レースが前提）
        main_rid = Counter(c['rid'] for c in cand).most_common(1)[0][0]
        keep = [c for c in cand if c['rid'] == main_rid]
        spill += len(cand) - len(keep)
        rows.extend(keep)
    con.close()
    return d['stats'], rows, late, nojoin, spill, vocab


def rate(s, key='y'):
    return float(np.mean([r[key] for r in s])) if s else float('nan')


def se(s, key='y'):
    if not s:
        return float('nan')
    p = rate(s, key)
    return float((p * (1 - p) / len(s)) ** 0.5)


def gap(rows):
    """最上位帯 − 最下位帯（pt）。"""
    a = [r for r in rows if r['band'] == TOP]
    c = [r for r in rows if r['band'] == BOT]
    if not a or not c:
        return float('nan')
    return (rate(a) - rate(c)) * 100


def design(rows, with_grade):
    n = len(rows)
    cols = [np.ones(n)]
    names = ['切片']
    for i in range(1, len(POP_BINS)):
        lo, hi = POP_BINS[i]
        cols.append(np.array([1.0 if pop_bin(r['pop']) == i else 0.0 for r in rows]))
        names.append(f'人気{lo}' + (f'-{hi}' if hi != lo else '') + ('+' if hi == 99 else ''))
    if with_grade:
        for g in 'ＳＡＣＤ':          # Ｂ を基準に落とす
            if any(r['grade'] == g for r in rows):
                cols.append(np.array([1.0 if r['grade'] == g else 0.0 for r in rows]))
                names.append(f'評価{g}')
    return np.column_stack(cols), names


def cv_auc(rows, with_grade, seed, override=None):
    rr = rows if override is None else [
        dict(r, grade=override[(r['rid'], r['name'])],
             band=band(override[(r['rid'], r['name'])])) for r in rows]
    rids = sorted({r['rid'] for r in rr})
    rng = np.random.default_rng(seed)
    order = list(rids); rng.shuffle(order)
    fold = {rid: i % KFOLD for i, rid in enumerate(order)}
    y = np.array([r['y'] for r in rr], float)
    X, _ = design(rr, with_grade)
    f = np.array([fold[r['rid']] for r in rr])
    pred = np.zeros(len(rr))
    for k in range(KFOLD):
        tr, te = f != k, f == k
        pred[te] = sig(X[te] @ fit_logit(X[tr], y[tr]))
    return auc(pred, y)


def main():
    rng = np.random.default_rng(SEED)
    stats, rows, late, nojoin, spill, vocab = load_and_join()
    print('### 取得段のまとめ')
    for k, v in stats.items():
        print(f'  {k:<14} {v}')

    print('\n### 中止条件')
    nm = stats['mentions'] or 1
    c6 = stats['failed'] / max(1, stats['fetched'] + stats['failed']) <= 0.10
    print(f'6. 取得失敗 {stats["failed"]}/{stats["fetched"]+stats["failed"]} <= 10% … '
          f'{"✅" if c6 else "🔴 発火"}')
    c3 = stats['oikiri_empty'] / max(1, stats['oikiri']) <= 0.10
    print(f'3. 追い切り記事で評価0件 {stats["oikiri_empty"]}/{stats["oikiri"]} <= 10% … '
          f'{"✅" if c3 else "🔴 発火"}')
    other = sum(v for g, v in vocab.items() if g not in 'ＳＡＢＣＤ')
    c4 = other / nm <= 0.05
    print(f'4. 語彙 Ｓ/Ａ/Ｂ/Ｃ/Ｄ 以外 {other}/{nm} <= 5% … {"✅" if c4 else "🔴 発火"}'
          f'  実測の語彙 {dict(vocab)}')
    c2 = late / nm <= 0.10
    print(f'2. 🔴 lastmod より前にレースがある（記事がレース後に更新）'
          f' {late}/{nm} = {late/nm*100:.1f}% <= 10% … {"✅" if c2 else "🔴 発火"}')
    c1 = len(rows) >= MIN_N
    print(f'1. 結合できた言及 {len(rows)} >= {MIN_N} … {"✅" if c1 else "🔴 発火"}'
          f'  （結合できず {nojoin} / 最多レース外で落とした {spill}）')
    c8 = spill / max(1, len(rows) + spill) <= SPILL_MAX
    print(f'8. 🟢 最多レース外で落とした割合 '
          f'{spill/max(1,len(rows)+spill)*100:.1f}% <= {SPILL_MAX*100:.0f}% … '
          f'{"✅" if c8 else "🔴 発火"}')
    # 🔴 中止条件7: popularity のセンチネル（99）と NULL
    con = sqlite3.connect(HIST)
    tot = con.execute('SELECT COUNT(*) FROM horse_history WHERE date BETWEEN ? AND ?',
                      ('2024-01-01', DATE_MAX)).fetchone()[0]
    bad = con.execute('''SELECT COUNT(*) FROM horse_history
                         WHERE date BETWEEN ? AND ?
                           AND (popularity=99 OR popularity IS NULL)''',
                      ('2024-01-01', DATE_MAX)).fetchone()[0]
    con.close()
    j99 = sum(1 for r in rows if r['pop'] == 99)
    c7 = (bad / max(1, tot) <= SENTINEL_MAX) and (j99 / max(1, len(rows)) <= SENTINEL_MAX)
    print(f'7. 🟢 popularity のセンチネル(99)+NULL  窓全体 {bad}/{tot} = '
          f'{bad/max(1,tot)*100:.2f}% / 結合した言及 {j99}/{len(rows)} = '
          f'{j99/max(1,len(rows))*100:.2f}%  <= {SENTINEL_MAX*100:.0f}% … '
          f'{"✅" if c7 else "🔴 発火（基準4・市場比較ゲートを読まない）"}')
    if not (c1 and c2 and c3 and c4 and c6 and c7 and c8):
        print('\n🔴 中止条件が発火したので指標を読まない')
        if not c1:
            per = len(rows) / max(1, stats['oikiri'])
            print(f'  参考: 1記事あたり結合 {per:.1f} 言及。'
                  f'{MIN_N} に届くには約 {int(MIN_N/max(per,0.01))} 記事が必要')
        return

    print(f'\n### 母集団  言及 {len(rows)} / レース {len({r["rid"] for r in rows})} / '
          f'期間 {min(r["date"] for r in rows)}〜{max(r["date"] for r in rows)}')
    print('  帯の内訳:', {b: sum(1 for r in rows if r['band'] == b) for b in (TOP, MID, BOT)})
    print('  評価ごと:', dict(Counter(r['grade'] for r in rows)))

    # ---------- 基準1・3（帯ごとの3着内率）----------
    print('\n### 基準1・3  帯ごとの3着内率')
    print(f'{"帯":<6}{"N":>6}{"3着内":>9}{"SE":>7}{"1着":>8}{"平均人気":>9}{"複勝回収":>10}')
    for b in (TOP, MID, BOT):
        s = [r for r in rows if r['band'] == b]
        if not s:
            continue
        roi = sum(r['fuku'] for r in s if r['y']) / (len(s) * 100) * 100
        print(f'{b:<6}{len(s):>6}{rate(s)*100:>8.1f}%{se(s)*100:>6.1f}'
              f'{rate(s,"win")*100:>7.1f}%{np.mean([r["pop"] for r in s]):>9.2f}'
              f'{roi:>9.1f}%')
    print('  （参考・合否に使わない）評価ごと')
    for g in 'ＳＡＢＣＤ':
        s = [r for r in rows if r['grade'] == g]
        if s:
            print(f'    {g}  N={len(s):>5}  3着内 {rate(s)*100:>5.1f}%  '
                  f'平均人気 {np.mean([r["pop"] for r in s]):>5.2f}')
    g1 = gap(rows)
    b1 = g1 >= 5.0
    print(f'\n基準1  最上位({TOP}) − 最下位({BOT}) = {g1:+.2f}pt >= +5.0 … '
          f'{"✅" if b1 else "❌"}')
    r_top, r_mid, r_bot = (rate([r for r in rows if r['band'] == b]) for b in (TOP, MID, BOT))
    b3 = r_top > r_mid > r_bot
    print(f'基準3  単調性 {r_top*100:.1f}% > {r_mid*100:.1f}% > {r_bot*100:.1f}% … '
          f'{"✅" if b3 else "❌"}')

    # ---------- 基準4（市場統制）----------
    print('\n### 基準4  市場人気3分位の各分位内')
    print(f'{"分位":<10}{"N":>6}{"最上位":>10}{"最下位":>10}{"差":>9}')
    diffs = []
    for t, lbl in enumerate(('人気1-3', '人気4-7', '人気8+')):
        s = [r for r in rows if pop_tertile(r['pop']) == t]
        a = [r for r in s if r['band'] == TOP]
        c = [r for r in s if r['band'] == BOT]
        if len(a) < 20 or len(c) < 20:
            print(f'{lbl:<10}{len(s):>6}  N不足（最上位{len(a)} / 最下位{len(c)}）')
            continue
        d = (rate(a) - rate(c)) * 100
        diffs.append(d)
        print(f'{lbl:<10}{len(s):>6}{rate(a)*100:>9.1f}%{rate(c)*100:>9.1f}%{d:>+8.1f}pt')
    b4 = bool(diffs) and all(d > 0 for d in diffs) and np.mean(diffs) >= 3.0
    print(f'基準4  各分位同符号 かつ 平均 {np.mean(diffs) if diffs else float("nan"):+.2f}pt '
          f'>= +3.0 … {"✅" if b4 else "❌"}')

    # ---------- 基準5（安定性）----------
    print('\n### 基準5  前半（〜05月）/ 後半（06月〜）')
    halves = []
    for lbl, sub in (('前半', [r for r in rows if r['date'] < SPLIT]),
                     ('後半', [r for r in rows if r['date'] >= SPLIT])):
        gg = gap(sub)
        halves.append(gg)
        print(f'  {lbl}  言及 {len(sub):>5}  差 {gg:+.2f}pt')
    b5 = all(h >= 5.0 for h in halves if h == h)
    print(f'基準5  両方 >= +5.0pt … {"✅" if b5 else "❌"}')

    print(f'\n→ 基準1〜5: {"**すべて通った**" if (b1 and b3 and b4 and b5) else "**不合格**"}'
          f'（1:{b1} 3:{b3} 4:{b4} 5:{b5}・基準2 は N={len(rows)} で ✅）')

    # ---------- 市場比較ゲート ----------
    a_mkt = cv_auc(rows, False, SEED)
    a_both = cv_auc(rows, True, SEED)
    print('\n### 市場比較ゲート（3着内 AUC・レース単位5分割CV）')
    print(f'  市場単独       {a_mkt:.4f}'
          + ('   🔴 0.75 未満。人気の列を疑う（カード §5）' if a_mkt < 0.75 else ''))
    print(f'  市場＋評価     {a_both:.4f}   ΔAUC {a_both-a_mkt:+.4f}')

    # ---------- 対照群A ----------
    by_race = defaultdict(list)
    for r in rows:
        by_race[r['rid']].append(r)
    n_gap, n_auc = [], []
    for _ in range(SHUFFLE):
        ov = {}
        for rid, s in by_race.items():
            gs = [x['grade'] for x in s]
            rng.shuffle(gs)
            for x, g in zip(s, gs):
                ov[(rid, x['name'])] = g
        shuffled = [dict(r, grade=ov[(r['rid'], r['name'])],
                         band=band(ov[(r['rid'], r['name'])])) for r in rows]
        n_gap.append(gap(shuffled))
        n_auc.append(cv_auc(rows, True, SEED, ov) - a_mkt)
    n_gap = np.array([x for x in n_gap if x == x]); n_auc = np.array(n_auc)
    lg = 2 * n_gap.std() / len(n_gap) ** .5
    la = 2 * n_auc.std() / len(n_auc) ** .5
    print(f'\n### 対照群A（評価をレース内でシャッフル {SHUFFLE} 回）')
    print(f'  帯の差   帰無 {n_gap.mean():+.3f}pt / std {n_gap.std():.3f} / 線 {lg:.3f} … '
          f'{"✅ 0中心" if abs(n_gap.mean()) < lg else "🔴 0中心にならず"}')
    print(f'  ΔAUC    帰無 {n_auc.mean():+.5f} / std {n_auc.std():.5f} / 線 {la:.5f} … '
          f'{"✅ 0中心" if abs(n_auc.mean()) < la else "🔴 0中心にならず"}')
    print(f'  🔴 下駄を引いた ΔAUC = {a_both-a_mkt:+.4f} − ({n_auc.mean():+.5f}) = '
          f'**{a_both-a_mkt-n_auc.mean():+.4f}**')
    print(f'  実測 ΔAUC {a_both-a_mkt:+.5f} は帰無の95%点 {np.percentile(n_auc,95):+.5f} を '
          f'{"超える" if (a_both-a_mkt) > np.percentile(n_auc,95) else "超えない"}')
    print(f'  実測 帯の差 {g1:+.2f}pt は帰無の95%点 {np.percentile(n_gap,95):+.2f}pt を '
          f'{"超える" if g1 > np.percentile(n_gap,95) else "超えない"}')

    # ---------- 対照群B ----------
    print(f'\n### 対照群B  注入の復元（最上位帯の3着外を {INJECT*100:.0f}% 反転）')
    for inj, tag in ((0.0, '本物が無いとき'), (INJECT, f'注入 {INJECT*100:.0f}%')):
        rs = np.random.default_rng(SEED + 7)
        rr = [dict(r) for r in rows]
        for r in rr:
            if r['band'] == TOP and r['y'] == 0 and rs.random() < inj:
                r['y'] = 1
        print(f'  {tag:<16} 帯の差 {gap(rr):+.2f}pt（実測 {g1:+.2f}pt からの変化 '
              f'{gap(rr)-g1:+.2f}pt）')

    # ---------- 副指標 ----------
    print('\n### 副指標（報告のみ・合否に使わない）')
    allroi = sum(r['fuku'] for r in rows if r['y']) / (len(rows) * 100) * 100
    print(f'  複勝1点の回収率  言及全部 {allroi:.1f}%')
    for b in (TOP, MID, BOT):
        s = [r for r in rows if r['band'] == b]
        if s:
            print(f'    {b}  {sum(r["fuku"] for r in s if r["y"])/(len(s)*100)*100:.1f}%')
    cls = Counter('重賞/特別' if any(k in r['race_name'] for k in
                  ('ステークス', 'カップ', '賞', '記念', 'S')) else 'その他'
                  for r in rows)
    print(f'  レース名の内訳（粗い判定）: {dict(cls)}')


if __name__ == '__main__':
    main()
