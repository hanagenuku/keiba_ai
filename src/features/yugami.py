"""ゆがみレーダー: 市場が売りすぎ／買い足りない「馬の条件」を直近12か月の複勝回収率で見つける。

- 物差しは**回収率のずれ**（同じ人気×頭数帯との差）。3着内率は使わない
  （人気以上に来ても、同じ人気順位の中でオッズが下がっていれば得にならない）。
- 🔴 学習（表づくり）も当日の判定も `tag_frame()` の1本だけを通す（North Star #3）。
  当日の出走馬は「着順の無い行」として過去走の後ろに足して同じ関数にかける。
- オッズはモデルの特徴量に入れない。rl_rank・◎・確率・conf は変えない。
事前登録と結果: `yugami/CRITERIA.md` / `yugami/RESULTS.md`
"""
import itertools
import json
import os
import sqlite3

import numpy as np
import pandas as pd

WINDOW_MONTHS = 12
MIN_N = 300
PAY_CAP = 1000.0           # 選ぶときだけ払戻を頭打ちにする（高配当1本で選ばれるのを防ぐ）
POP_LO, POP_HI = 2, 9      # 表を作る母集団＝相手の候補になりうる馬
JOCKEY_PRIOR_N, JOCKEY_PRIOR_P = 50, 0.21
LOCAL = ('札幌', '函館', '福島', '新潟', '小倉')
LEFT = ('東京', '中京', '新潟')
_CLASS = (('新馬', 0), ('未勝利', 0), ('1勝', 1), ('2勝', 2), ('3勝', 3), ('OP', 4), ('オープン', 4),
          ('G1', 4), ('G2', 4), ('G3', 4), ('リステッド', 4), ('重賞', 4))
COLS = ['race_id', 'date', 'racecourse', 'distance', 'surface', 'horse_num', 'horse_name', 'jockey',
        'weight_load', 'sex', 'age', 'corner_all', 'agari_rank', 'time_diff_sec', 'place', 'popularity',
        'fukusho_payout', 'race_class']


def class_rank(v):
    s = str(v or '')
    return next((float(r) for k, r in _CLASS if k in s), np.nan)


def load_history(hist_path):
    conn = sqlite3.connect(hist_path)
    try:
        df = pd.read_sql(
            'SELECT ' + ','.join(f'h.{c}' for c in COLS[:-1]) + ', r.race_class FROM horse_history h '
            "LEFT JOIN race_history r ON r.race_id=h.race_id WHERE h.surface IN ('芝','ダート')", conn)
    finally:
        conn.close()
    return df


def _norm_jockey(s):
    return s.fillna('').astype(str).str.replace(r'[▲△☆★◇\s]', '', regex=True)


def tag_frame(df):
    """1行=1出走 の表に、条件（ファミリーごとに1水準）の列 `F_*` を付けて返す。

    過去走は必ず「その馬の前の行」から取り、当該レースの着順・通過順・上がりは条件に使わない。
    """
    x = df.reset_index(drop=True).copy()
    x['date'] = pd.to_datetime(x['date'])
    for c in ('distance', 'horse_num', 'weight_load', 'age', 'agari_rank', 'time_diff_sec', 'place',
              'popularity', 'fukusho_payout'):
        x[c] = pd.to_numeric(x[c], errors='coerce')
    grp = x.groupby('race_id')['horse_num']
    x['n'], hmax = grp.transform('size'), grp.transform('max')
    x['rel'] = (x.horse_num - 1) / (hmax - 1).clip(lower=1)
    first = pd.to_numeric(x.corner_all.astype(str).str.extract(r'(\d+)')[0], errors='coerce')
    x['fr'] = (first - 1) / (x.n - 1).clip(lower=1)
    x['cl'] = x.race_class.map(class_rank)
    x['jk'] = _norm_jockey(x.jockey)
    done = x[x.place.notna()]
    j = done.assign(t=(done.place <= 3) * 1.).groupby(['jk', 'date']).t.agg(['sum', 'size'])
    # 当日の行にも引けるよう、全 (騎手,日) に展開してから「その日より前」の累計を取る
    j = j.reindex(pd.MultiIndex.from_frame(x[['jk', 'date']].drop_duplicates()), fill_value=0).sort_index()
    cs = j.groupby(level=0).cumsum() - j
    jr = (cs['sum'] + JOCKEY_PRIOR_P * JOCKEY_PRIOR_N) / (cs['size'] + JOCKEY_PRIOR_N)
    x = x.join(jr.rename('jr'), on=['jk', 'date'])
    x['_i'] = np.arange(len(x))
    x = x.sort_values(['horse_name', 'date'], kind='stable')
    g = x.groupby('horse_name')
    q = {c: g[c].shift(1) for c in ('date', 'racecourse', 'distance', 'surface', 'rel', 'fr', 'place',
                                    'popularity', 'jk', 'jr', 'weight_load', 'agari_rank', 'time_diff_sec',
                                    'cl', 'n')}
    d2, s2 = g.distance.shift(2), g.surface.shift(2)
    gap = (x.date - q['date']).dt.days
    gap1, gap2 = gap.groupby(x.horse_name).shift(1), gap.groupby(x.horse_name).shift(2)
    run = g.cumcount()
    has = q['date'].notna()

    def sel(name, conds):
        o = pd.Series(None, index=x.index, dtype=object)
        for label, m in conds:
            o[has & m.fillna(False).astype(bool) & o.isna()] = label
        x['F_' + name] = o

    def cut(name, s, bins, labels):
        x['F_' + name] = pd.cut(s, bins, labels=labels).astype(object).where(has)

    qpop = q['popularity'].where(q['popularity'].between(1, 18))      # 99=未取得
    dd, same = x.distance - q['distance'], x.surface == q['surface']
    sel('距離', [('400m以上の延長', dd >= 400), ('距離延長(400m未満)', dd > 0), ('同距離', dd == 0),
               ('400m以上の短縮', dd <= -400), ('距離短縮(400m未満)', dd < 0)])
    sel('芝ダ', [('芝→ダート', ~same & (x.surface == 'ダート')), ('ダート→芝', ~same & (x.surface == '芝')),
               ('芝ダ同じ', same)])
    sel('距離戻し', [('2走前の距離に戻す', (x.distance == d2) & (dd != 0) & (x.surface == s2))])
    lo, ql = x.racecourse.isin(LOCAL), q['racecourse'].isin(LOCAL)
    sc = x.racecourse == q['racecourse']
    sel('場替わり', [('同じ競馬場', sc), ('ローカル→中央場所', ~lo & ql), ('中央場所→ローカル', lo & ~ql),
                 ('その他の場替わり', ~sc)])
    lf, qf = x.racecourse.isin(LEFT), q['racecourse'].isin(LEFT)
    sel('回り', [('右→左回り', lf & ~qf), ('左→右回り', ~lf & qf)])
    cut('枠', x.rel, [-1, 1 / 3, 2 / 3, 2], ['内', '中', '外'])
    sel('枠替わり', [('外→内枠', (q['rel'] > 2 / 3) & (x.rel < 1 / 3)), ('内→外枠', (q['rel'] < 1 / 3) & (x.rel > 2 / 3))])
    cut('前走脚質', q['fr'], [-1, .0001, .33, .66, 2], ['前走逃げ', '前走先行', '前走差し', '前走追込'])
    cut('間隔', gap, [0, 14, 34, 69, 179, 9999], ['中1週以内', '中2〜4週', '中5〜9週', '中10〜25週', '半年以上の休み明け'])
    sel('叩き', [('休み明け2戦目', (gap1 >= 70) & (gap < 70)), ('休み明け3戦目', (gap2 >= 70) & (gap1 < 70) & (gap < 70))])
    jd, ch = x.jr - q['jr'], x.jk != q['jk']
    sel('騎手', [('継続騎乗', ~ch), ('騎手強化', ch & (jd >= .05)), ('格下の騎手に替わり', ch & (jd <= -.05)), ('騎手同格替わり', ch)])
    w = x.weight_load - q['weight_load']
    sel('斤量', [('斤量2kg以上減', w <= -2), ('斤量2kg以上増', w >= 2)])
    cd = x.cl - q['cl']
    sel('クラス', [('昇級', cd > 0), ('降級', cd < 0), ('同クラス', cd == 0)])
    cut('年齢', x.age, [0, 2, 3, 4, 5, 20], ['2歳', '3歳', '4歳', '5歳', '6歳以上'])
    sel('性別', [('牝馬', x.sex == '牝'), ('牡・セン馬', x.sex.isin(['牡', 'セ', 'せん', 'セン', '騸']))])
    cut('前走着順', q['place'], [0, 1, 3, 5, 9, 18], ['前走1着', '前走2〜3着', '前走4〜5着', '前走6〜9着', '前走10着以下'])
    sel('前走着差', [('前走0.3秒差以内の負け', (q['place'] > 1) & (q['time_diff_sec'] <= .3)), ('前走2秒以上の大敗', q['time_diff_sec'] >= 2)])
    sel('人気裏切り', [('前走3番人気以内で6着以下', (qpop <= 3) & (q['place'] >= 6)), ('前走7番人気以下で3着内', (qpop >= 7) & (q['place'] <= 3))])
    cut('前走上がり', q['agari_rank'], [0, 1, 3, 6, 18], ['前走上がり1位', '前走上がり2〜3位', '前走上がり4〜6位', '前走上がり7位以下'])
    sel('頭数変化', [('5頭以上の頭数減', x.n - q['n'] <= -5), ('5頭以上の頭数増', x.n - q['n'] >= 5)])
    t, d = x.surface == '芝', x.distance
    sel('コース', [('芝1400m以下', t & (d <= 1400)), ('芝1500〜1800m', t & (d <= 1800)), ('芝1900〜2200m', t & (d <= 2200)),
                ('芝2300m以上', t), ('ダート1400m以下', d <= 1400), ('ダート1500〜1800m', d <= 1800), ('ダート1900m以上', d > 1800)])
    x['F_競馬場'] = x.racecourse.astype(object).where(has)
    x['F_季節'] = x.date.dt.month.map(lambda m: '冬春夏秋'[(m % 12) // 3]).astype(object).where(has)
    cut('キャリア', run, [0, 1, 3, 9, 99], ['2戦目', '3〜4戦目', '5〜10戦目', '11戦以上'])
    return x.sort_values('_i').drop(columns='_i').reset_index(drop=True)


def families(x):
    return [c for c in x.columns if c.startswith('F_')]


def eligible(x):
    """表づくりに使える行（8頭以上・全馬の人気が有効・3着内全員に複勝払戻・前走あり）。"""
    top = x.place <= 3
    bad = (top & ~(x.fukusho_payout > 0)) | ~x.popularity.between(1, 18) | x.place.isna()
    nbad = bad.groupby(x.race_id).transform('sum')
    ntop = top.groupby(x.race_id).transform('sum')
    return (x.n >= 8) & (nbad == 0) & (ntop >= 3) & x['F_枠'].notna()


def residuals(x):
    """(選定用の残差, 実払戻の残差)。同じ人気×頭数帯の平均、さらにその期間の平均を引く。"""
    pay = x.fukusho_payout.where(x.place <= 3, 0.).fillna(0.)
    key = [x.popularity, pd.cut(x.n, [7, 10, 13, 16, 18], labels=False)]
    out = []
    for v in (pay.clip(upper=PAY_CAP), pay):
        out.append((v - v.groupby(key).transform('mean')).to_numpy(float))
    return out[0], out[1]


def signal_masks(x):
    """単独と2つの組み合わせの (名前, 行番号) を列挙する。"""
    single = []
    for f in families(x):
        for lab in sorted(x[f].dropna().unique()):
            single.append((f, lab, (x[f] == lab).to_numpy()))
    for f, lab, m in single:
        yield lab, np.flatnonzero(m)
    for (f1, a, m1), (f2, b, m2) in itertools.combinations(single, 2):
        if f1 != f2:
            yield f'{a} × {b}', np.flatnonzero(m1 & m2)


def pick_lists(names, n, s, sd, k, min_t):
    """(おいしい, 売れすぎ) の添字。t = 残差合計 / (sd*sqrt(N))。"""
    t = np.where(n >= MIN_N, s / (sd * np.sqrt(np.maximum(n, 1))), 0.)
    up, dn = np.argsort(-t, kind='stable')[:k], np.argsort(t, kind='stable')[:k]
    return [i for i in up if t[i] >= max(min_t, 1e-9)], [i for i in dn if t[i] <= -max(min_t, 1e-9)], t


def horse_labels(x):
    """各行の {水準名の集合}。"""
    fs = families(x)
    return [frozenset(v for v in r if isinstance(v, str)) for r in x[fs].itertuples(index=False, name=None)]


def label_tuples(x):
    """各行の水準名を**ファミリーの順**に並べたもの（組の名前 'A × B' を signal_masks と同じ順で作るため）。"""
    return [tuple(v for v in r if isinstance(v, str)) for r in x[families(x)].itertuples(index=False, name=None)]


def match(labels, names):
    return [nm for nm in names if all(p in labels for p in nm.split(' × '))]


# ── 毎月の一覧と採点 ────────────────────────────────────────────────────────
# 🔴 買い目の順番には使わない（2026-12-24 に測って不合格・`yugami/RESULTS.md`）。表示と記録だけ。
TOP_K = 10
KEEP_MONTHS = 24
NOTE = ('直近12か月で、同じ人気の馬より複勝回収率が高かった／低かった条件です。'
        '過去の検証では、これで相手を選んでも成績は良くなりませんでした。'
        '参考表示で、印と買い目には使っていません。')


def log_path(base_dir):
    return os.path.join(base_dir, 'data', 'yugami_log.json')


def load_log(base_dir):
    try:
        with open(log_path(base_dir), encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError):
        return {'months': {}}


def _save_log(base_dir, log):
    keep = sorted(log['months'])[-KEEP_MONTHS:]
    log['months'] = {k: log['months'][k] for k in keep}
    if log.get('watch'):
        old = (keep[0] if keep else '').replace('-', '')
        log['watch'] = {k: v for k, v in sorted(log['watch'].items()) if k[:6] >= old}
    path = log_path(base_dir)
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(log, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def _prepare(tagged):
    e = tagged[eligible(tagged)].reset_index(drop=True)
    u, v = residuals(e)
    return e, u, v, e.popularity.between(POP_LO, POP_HI).to_numpy()


def build_month(prep, month):
    """`month`('YYYY-MM') の一覧。**その月より前の12か月だけ**で作る。"""
    e, u, v, pool = prep
    start = pd.Timestamp(month + '-01')
    w = pool & (e.date < start).to_numpy() & (e.date >= start - pd.DateOffset(months=WINDOW_MONTHS)).to_numpy()
    if w.sum() < MIN_N:
        return None
    x = e[w].reset_index(drop=True)
    uu, vv = u[w] - u[w].mean(), v[w] - v[w].mean()
    names, idx = [], []
    for nm, i in signal_masks(x):
        if len(i) >= MIN_N:
            names.append(nm)
            idx.append(i)
    n = np.array([len(i) for i in idx])
    s = np.array([uu[i].sum() for i in idx])
    up, dn, _ = pick_lists(names, n, s, u[pool].std(), TOP_K, 0.)
    row = lambda i: {'name': names[i], 'n': int(n[i]), 'diff': round(float(vv[idx[i]].mean()), 1)}
    return {'up': [row(i) for i in up], 'down': [row(i) for i in dn], 'rows': int(w.sum())}


def score_month(prep, month, entry):
    """その月の実績で採点する（一覧は変えない）。該当馬が無ければ None。"""
    e, _u, v, pool = prep
    m = pool & (e.date.dt.strftime('%Y-%m') == month).to_numpy()
    if not m.any():
        return None
    x = e[m].reset_index(drop=True)
    vv = v[m] - v[m].mean()
    pay = x.fukusho_payout.where(x.place <= 3, 0.).fillna(0.).to_numpy(float)
    labels = horse_labels(x)
    out = {}
    for side in ('up', 'down'):
        nm = [r['name'] for r in entry[side]]
        i = np.array([bool(match(l, nm)) for l in labels])
        out[side] = ({'n': int(i.sum()), 'roi': round(float(pay[i].mean()), 1), 'diff': round(float(vv[i].mean()), 1)}
                     if i.any() else {'n': 0, 'roi': None, 'diff': None})
    return out


def update_log(base_dir, hist_path, month, score_back=2):
    """無い月の一覧を作り、直近の月を採点して保存する。既にある一覧は書き換えない。"""
    log = load_log(base_dir)
    hist = load_history(hist_path)
    prep = _prepare(tag_frame(hist))
    if month not in log['months']:
        entry = build_month(prep, month)
        if entry:
            log['months'][month] = entry
    for k in sorted(log['months'])[-(score_back + 1):]:
        sc = score_month(prep, k, log['months'][k])
        if sc:
            log['months'][k]['score'] = sc
    score_watch(log, hist)
    _save_log(base_dir, log)
    return log


def faded(log, month, back=6):
    """直近6か月の一覧に2回以上入ったのに、今月は消えた条件。"""
    ks = [k for k in sorted(log['months']) if k < month][-back:]
    out = {}
    for side in ('up', 'down'):
        now = {r['name'] for r in log['months'][month][side]}
        cnt = {}
        for k in ks:
            for r in log['months'][k][side]:
                cnt[r['name']] = cnt.get(r['name'], 0) + 1
        out[side] = [n for n, c in sorted(cnt.items(), key=lambda z: -z[1]) if c >= 2 and n not in now][:5]
    return out


# ── 当日の馬への当てはめ ────────────────────────────────────────────────────
def _iso(d):
    s = str(d).replace('-', '')
    return f'{s[:4]}-{s[4:6]}-{s[6:8]}'


def races_to_rows(races):
    """出馬表（本番の race dict）を `load_history` と同じ列の行にする。結果の列は空。"""
    rows = []
    for r in races:
        for h in r.get('horses') or []:
            num = h.get('num', h.get('post_position'))
            if num is None:
                continue
            rows.append({'race_id': r['id'], 'date': _iso(r['date']), 'racecourse': r.get('racecourse'),
                         'distance': r.get('distance'), 'surface': r.get('surface'), 'horse_num': num,
                         'horse_name': h.get('name'), 'jockey': h.get('jockey'), 'weight_load': h.get('weight_load'),
                         'sex': h.get('sex'), 'age': h.get('age'),
                         'race_class': r.get('race_class') or r.get('class')})
    return pd.DataFrame(rows, columns=COLS)


def tag_today(races, hist):
    """過去走の後ろに当日の出走馬を足して条件を付けた表と、当日の行の印。"""
    rows = races_to_rows(races)
    first = rows.date.min() if len(rows) else ''
    past = hist[hist.date.astype(str) < first]           # 当日以降の行は使わない
    x = tag_frame(pd.concat([past.astype(object), rows.astype(object)], ignore_index=True)) if len(rows) else None
    return x, (x.race_id.isin(set(rows.race_id)) & (x.date >= pd.Timestamp(first))) if len(rows) else None


def tag_races(races, hist):
    """{(race_id, 馬番): 水準名の集合}。"""
    x, now = tag_today(races, hist)
    if x is None:
        return {}
    x = x[now]
    return dict(zip(zip(x.race_id, x.horse_num.astype(int)), horse_labels(x)))


# ── ◎注意（弱い1番人気）と 拮抗 ────────────────────────────────────────────
# 定義は測ったとおり（`yugami/CRITERIA_WEAKFAV.md` 腕W2・`yugami/CRITERIA_BALANCED.md` 腕R）。
# 🔴 どちらも買い目への反映は不合格。表示と記録だけ。閾値を結果を見て動かさない。
FAV_MONTHS, FAV_MIN_N, FAV_SHRINK, FAV_Q = 24, 150, 300, .2
PAIR_SHRINK, PAIR_POP_HI, PAIR_ABILITY, PAIR_ODDS_RATIO = 2000, 8, 5, 1.3
WATCH_NOTE = {
    'fav': ('◎注意は、1番人気が期待外れになりやすい条件に多く当てはまるという意味です。'
            '過去の検証では、それでも6割近くは3着以内に来ました。印と買い目には使っていません。'),
    'pair': ('拮抗は、オッズが近い2頭のうち、オッズの高い側が能力上位で条件も良い組です。'
             '過去の検証では、高い側を選ぶと当たりは減り配当は増え、回収率はほぼ同じでした。印と買い目には使っていません。'),
}


def _score(labels, table):
    """当たる条件（単独＋2つ）の点の平均。table = {条件名: 点}。"""
    v = [table[n] for n in labels if n in table]
    v += [table[n] for a, b in itertools.combinations(labels, 2) if (n := f'{a} × {b}') in table]
    return float(np.mean(v)) if v else 0.0


def _table(x, u, min_n, shrink):
    d = u - u.mean()
    return {nm: float(d[i].sum() / (len(i) + shrink)) for nm, i in signal_masks(x) if len(i) >= min_n}


def watch_tables(prep, month):
    """(相手のゆがみ点の表, 1番人気の点の表, 弱いと呼ぶ境界)。`month` より前だけで作る。"""
    e, u, _v, pool = prep
    start = pd.Timestamp(month + '-01')
    before = (e.date < start).to_numpy()
    w = before & pool & (e.date >= start - pd.DateOffset(months=WINDOW_MONTHS)).to_numpy()
    pair = _table(e[w].reset_index(drop=True), u[w], MIN_N, PAIR_SHRINK) if w.any() else {}
    w = before & (e.popularity == 1).to_numpy() & (e.date >= start - pd.DateOffset(months=FAV_MONTHS)).to_numpy()
    if w.sum() < FAV_MIN_N:
        return pair, {}, None
    f = e[w].reset_index(drop=True)
    pay = f.fukusho_payout.where(f.place <= 3, 0.).fillna(0.).clip(upper=PAY_CAP)
    band = pd.cut(f.n, [7, 10, 13, 16, 18], labels=False)
    fav = _table(f, (pay - pay.groupby(band).transform('mean')).to_numpy(float), FAV_MIN_N, FAV_SHRINK)
    return pair, fav, float(np.quantile([_score(l, fav) for l in label_tuples(f)], FAV_Q))


def _odds(h):
    try:
        o = float(h.get('odds') or 0)
    except (TypeError, ValueError):
        return 0.0
    return o if o >= 1.0 else 0.0


def watch_race(horses, labels, tables, ability):
    """1レースの {'fav': {...}|None, 'pairs': [...]}。labels/ability は {馬番: ...}。"""
    pair, fav, cut = tables
    out = {'fav': None, 'pairs': []}
    hs = sorted((h for h in horses if _odds(h) and isinstance(h.get('pop'), int)), key=lambda h: h['pop'])
    if len(hs) < 8:
        return out                                        # 測ったのは8頭以上だけ
    top = hs[0]
    lab = labels.get(top['n'])
    if top['pop'] == 1 and lab and cut is not None and _score(lab, fav) <= cut:
        names = [n for n in lab if n in fav] + [n for a, b in itertools.combinations(lab, 2) if (n := f'{a} × {b}') in fav]
        why = [n for n in sorted(names, key=fav.get) if fav[n] < 0][:2]
        if why:
            out['fav'] = {'n': top['n'], 'name': top['name'], 'why': why, 'honmei': top.get('rl_rank') == 1}
    for a, b in zip(hs, hs[1:]):
        if a['pop'] < 2 or b['pop'] > PAIR_POP_HI or b['pop'] != a['pop'] + 1:
            continue
        la, lb = labels.get(a['n']), labels.get(b['n'])
        if (la and lb and _odds(b) / _odds(a) <= PAIR_ODDS_RATIO and ability.get(b['n'], 99) <= PAIR_ABILITY
                and _score(lb, pair) > _score(la, pair)):
            out['pairs'].append({'low': a['n'], 'low_name': a['name'], 'high': b['n'], 'high_name': b['name']})
    return out


def ability_ranks(horses, ratings):
    """{馬番: PLレーティングのレース内順位}（同値は馬番順。学習・測定と同じ `field_features`）。"""
    hs = sorted(horses, key=lambda h: h['n'])
    return {h['n']: f['rl_f_pl_rating_rank'] for h, f in zip(hs, ratings.field_features([h['name'] for h in hs]))}


def score_watch(log, hist):
    """記録した ◎注意・拮抗 に着順と複勝払戻を付け、累計を作る。"""
    w = log.get('watch') or {}
    todo = [k for k, z in w.items() if 'res' not in z]
    if todo:
        h = hist[hist.race_id.isin(todo)]
        for rid, g in h.groupby('race_id'):
            pl = {int(n): (int(p), int(y or 0)) for n, p, y in zip(g.horse_num, g.place, g.fukusho_payout.fillna(0)) if p == p}
            z = w[rid]
            need = [z['fav_n']] + [n for p in z['pairs'] for n in p]
            z['res'] = {str(n): list(pl.get(n, (None, None))) for n in dict.fromkeys(need)}
    def agg(rows):
        rows = [r for r in rows if r and r[0]]
        return {'n': len(rows), 'top3': round(100 * sum(r[0] <= 3 for r in rows) / len(rows), 1) if rows else None,
                'roi': round(sum(r[1] for r in rows if r[0] <= 3) / len(rows), 1) if rows else None}
    done = [z for z in w.values() if 'res' in z]
    log['watch_total'] = {
        'weak': agg([z['res'].get(str(z['fav_n'])) for z in done if z['weak']]),
        'other': agg([z['res'].get(str(z['fav_n'])) for z in done if not z['weak']]),
        'pair_low': agg([z['res'].get(str(p[0])) for z in done for p in z['pairs']]),
        'pair_high': agg([z['res'].get(str(p[1])) for z in done for p in z['pairs']])}
    return log


def attach_to_app(app_data, races, base_dir, hist_path, skip_ids=()):
    """latest.json に、その月の一覧（`yugami`）と各レースの該当馬・◎注意・拮抗（`race['yugami']`）を足す。

    🔴 印・rl_rank・確率・買い目には触らない（`tests/test_yugami.py` が固定）。
    skip_ids: 発走済みのレース。確定オッズが混ざるので記録しない。
    """
    if not races:
        return 0
    from src.features.pl_rating import PLRatings, load_ratings
    day = _iso(races[0]['date'])
    month = day[:7]
    x, now = tag_today(races, load_history(hist_path))
    if x is None:
        return 0
    prep = _prepare(x[~now].reset_index(drop=True))
    log = load_log(base_dir)
    if month not in log['months']:
        entry = build_month(prep, month)
        if entry:
            log['months'][month] = entry
    entry = log['months'].get(month)
    if not entry:
        return 0
    tables = watch_tables(prep, month)
    ratings = load_ratings(base_dir, today=day) or PLRatings()
    up, dn = [r['name'] for r in entry['up']], [r['name'] for r in entry['down']]
    t = x[now]
    tags = {}
    for rid, num, lab in zip(t.race_id, t.horse_num.astype(int), label_tuples(t)):
        tags.setdefault(rid, {})[num] = lab
    watch = log.setdefault('watch', {})
    hit = 0
    for lst in (app_data.get('races') or {}).values():
        for r in lst:
            rid, hs = r.get('race_id'), r.get('horses') or []
            if rid not in tags:
                continue
            rows = []
            for h in hs:
                pop = h.get('pop')
                if not isinstance(pop, int) or not POP_LO <= pop <= POP_HI:
                    continue
                lab = tags[rid].get(h.get('n'), ())
                a, b = match(lab, up), match(lab, dn)
                if bool(a) != bool(b):                    # 両方に当たる馬は中立
                    rows.append({'n': h['n'], 'name': h['name'], 'side': 'up' if a else 'down', 'why': (a or b)[0]})
            z = watch_race(hs, tags[rid], tables, ability_ranks(hs, ratings) if ratings.theta else {})
            r['yugami'] = {'horses': rows, 'fav': z['fav'], 'pairs': z['pairs']}
            hit += len(rows)
            fav = next((h for h in hs if h.get('pop') == 1 and _odds(h)), None)
            if fav and len(hs) >= 8 and rid not in watch and rid not in skip_ids:      # 最初の版だけ残す
                watch[rid] = {'fav_n': fav['n'], 'weak': bool(z['fav']), 'pairs': [[p['low'], p['high']] for p in z['pairs']]}
    _save_log(base_dir, log)
    prev = [k for k in sorted(log['months']) if k < month and log['months'][k].get('score')][-1:]
    app_data['yugami'] = {'month': month, 'up': entry['up'], 'down': entry['down'], 'faded': faded(log, month),
                          'last_score': dict(log['months'][prev[0]]['score'], month=prev[0]) if prev else None,
                          'watch_total': log.get('watch_total'), 'note': NOTE, 'watch_note': WATCH_NOTE}
    return hit
