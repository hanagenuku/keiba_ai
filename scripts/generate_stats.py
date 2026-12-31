#!/usr/bin/env python3
"""keiba.db / history.db から stats.json を生成してアプリ向けに公開する"""
import json
import math
import os
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.utils.db import get_db_path, get_history_db_path


# 軸(AI順位)1頭ベースの「影の買い目」。shadow.py が記録しているのと同じ組み合わせ。
# いずれも **1点買い**なので、回収率 = 払戻合計 / (点数 × 100円)。
SHADOW_BETS = (
    ('単勝',   'tansho',     1),
    ('複勝',   'fukusho',    1),
    ('馬連',   'umaren',     2),
    ('ワイド', 'wide',       2),
    ('三連複', 'sanrenpuku', 3),
)


def _stats_epoch():
    """成績ページの累計の起点（`scope.STATS_EPOCH`）。読めなければ None。

    🔴 **これは「商品の成績」だけにかける。** AI研究側の測定
    （`calc_divergence_analysis` / `calc_odds_movement_analysis` / `calc_model_kpi`）
    には絶対にかけないこと。あちらは AUC・log-loss・乖離の測定で、数日分に
    切ると何も測れなくなる（North Star #1 の「2本立てを混ぜない」）。

    None を返すのは `src/product/scope.py` を読めない環境だけで、そのときは
    従来どおり全期間を数える（＝クリア前と同じ挙動に落ちる）。
    """
    try:
        from src.product import scope
        return getattr(scope, 'STATS_EPOCH', None)
    except Exception:
        return None


def _dividend_map(conn):
    """race_id → 券種 → {組番: 払戻} を作る。

    🔴 **的中と払戻は `race_dividends` を正とする**（2026-10-02 に確定した規則）。
       `shadow_bets` の `shadow_*_hit` / `shadow_*_payout` 列は使わない。
       実データで3種類の壊れ方が見つかったため（2026-10-20 の監査）:

       ① 複勝: 7頭以下のレースは複勝が2着までしか発売されない。
          `shadow.py` は `rl1 in top3` で的中にしているので、3着に入った馬を
          **的中・払戻0円**として記録していた（4件）。払戻表に行が無い＝
          その買い目は当たっていない、が正しい。
       ② 三連複: 2026-07-19 以前の9件で、払戻表には行があるのに
          `shadow_sanrenp_payout` が NULL。当時のパーサが取りこぼし、
          後から `backfill_dividends.py` が払戻表だけ埋め直したため。
       ③ ワイド: 22レースで払戻行そのものが無い（スクレイプ漏れ）。
          これは①と違い「当たっているが配当が分からない」ので**評価不能**。
    """
    out = {}
    for r in conn.execute(
            'SELECT race_id, bet_type, combo, payout FROM race_dividends'):
        out.setdefault(r['race_id'], {}).setdefault(r['bet_type'], {})[
            str(r['combo'])] = r['payout']
    return out


def _combo_key(row, n):
    """軸から n 頭ぶんの組番を作る。払戻表と同じ昇順ハイフン連結。

    🔴 昇順にしないと当たりを取りこぼす。実データで `bets` 側が
       馬連「10-8」を払戻表の「8-10」と突き合わせられず、
       **唯一の的中なのに回収0%**と表示していた（2026-10-20 の監査）。
    """
    nums = [row['rl1_num'], row['rl2_num'], row['rl3_num']][:n]
    if any(x is None for x in nums) or len(set(nums)) != n:
        return None
    return '-'.join(str(x) for x in sorted(nums))


def _bet_stats(rows, divs, label, bet_type, n):
    """1グループ×1券種の的中・回収を測る。

    ⚠ 回収率は必ず **上位配当を抜いた値**（1本抜き・3本抜き）と一緒に返す。
      100%を超えるセルは例外なく高配当1〜2本で作られている、というのが
      このプロジェクトの繰り返しの実測（2026-07-27 / 08-08 / 08-15 / 08-20）。
      素の回収率だけを出すと「このセルは買える」という読み方を招く。
    """
    pays, n_eval, n_na = [], 0, 0
    for r in rows:
        table = divs.get(r['race_id'], {}).get(bet_type)
        key = _combo_key(r, n)
        if key is None or not table:
            n_na += 1          # その券種が未発売 or 払戻を取れていない＝評価不能
            continue
        n_eval += 1
        if key in table:
            pays.append(float(table[key] or 0))
    pays.sort(reverse=True)

    def _roi(cut):
        if not n_eval:
            return None
        return round(sum(pays[cut:]) / (n_eval * 100) * 100, 1)

    return {
        'type':      label,
        'races':     n_eval,
        'hit':       len(pays),
        'hit_rate':  round(len(pays) / n_eval * 100, 1) if n_eval else None,
        'roi':       _roi(0),
        'roi_cut1':  _roi(1),
        'roi_cut3':  _roi(3),
        'na':        n_na,
        'top_pay':   int(pays[0]) if pays else None,
        # 🔴 2026-12-19: 実額を一緒に返す。3本しかない日の「166.7%」は
        #    中身が「¥500 ÷ ¥300」で、％だけ見ると率のように読めてしまう。
        #    しかも的中が3本以下だと「3本抜き」が出せず打ち消しも無い。
        'stake':     n_eval * 100,
        'pay':       int(sum(pays)),
        '_pay':      sum(pays),
        '_pays':     pays,
    }


def _group(rows, divs, label):
    """1グループぶん（券種別＋全券種の累計）。

    🔴 2026-12-16: 全券種の行にも `roi_cut1` / `roi_cut3` を付けた。
       それまで総合行だけ素の回収率しか無く、画面は「—」を出していた。
       会場別（推奨レース × 競馬場）はこの総合行しか使わないので、
       函館 273.5% のようなセルに高配当を抜いた値を並べられなかった。
    """
    bets = [_bet_stats(rows, divs, lb, bt, n) for lb, bt, n in SHADOW_BETS]
    tot_n = sum(b['races'] for b in bets)
    tot_h = sum(b['hit'] for b in bets)
    # 累計の回収率は「全券種を1点ずつ買った」合計。各券種の払戻合計を足し上げる
    tot_pay = sum(b.pop('_pay') for b in bets)
    all_pays = sorted((x for b in bets for x in b.pop('_pays')), reverse=True)

    def _tot_roi(cut):
        if not tot_n:
            return None
        return round(sum(all_pays[cut:]) / (tot_n * 100) * 100, 1)

    return {
        'label': label,
        'races': len(rows),
        'bets':  bets,
        'total': {
            'type':     '累計（全券種）',
            'races':    tot_n,
            'hit':      tot_h,
            'hit_rate': round(tot_h / tot_n * 100, 1) if tot_n else None,
            'roi':      _tot_roi(0),
            'roi_cut1': _tot_roi(1),
            'roi_cut3': _tot_roi(3),
            'stake':    tot_n * 100,
            'pay':      int(tot_pay),
        },
    }


def _axis_conf_map(conn):
    """レースごとの `conf`（レース信頼度）を race_predictions から復元する。

    `conf` は `app_json.race_confidence()` = **軸(rl_rank==1)の3着内確率**で、
    `latest.json` にしか出力されずDBには保存されていない。ただし
    `race_predictions.fuku_prob` が軸の `top3_prob`（0〜1）そのものなので、
    同じ式で復元できる。

    ✅ 別経路での突合（North Star #8）: 2026-10-18 の34レースで
       `latest.json` の `conf` と**34/34 完全一致**した（不一致0・欠損0）。

    ⚠ `race_predictions` は同一 race_id を上書きするので、ここで得られるのは
      **その日の最後の refresh 時点**の conf。朝の記事を作った時点の値とは
      数ポイントずれることがある（11:30/14:00 の追い更新でオッズが動くため）。
    """
    out = {}
    for r in conn.execute(
            'SELECT race_id, fuku_prob FROM race_predictions WHERE rl_rank = 1'):
        p = r['fuku_prob']
        if p is None:
            continue
        out[r['race_id']] = min(99, max(0, int(round(float(p) * 100))))
    return out


def _axis_place_map(conn):
    """race_id → 軸(rl_rank==1)の {馬番・馬名・人気・着順}。

    `_axis_conf_map` と同じ行（rl_rank==1）から取る。使う側は
    `shadow_bets.rl1_num` と馬番が一致したときだけ使う:
    予想を上書きした回に片方だけ古い馬を指すのを防ぐため。
    """
    out = {}
    for r in conn.execute(
            'SELECT race_id, horse_num, horse_name, popularity, actual_place '
            'FROM race_predictions WHERE rl_rank = 1'):
        out[r['race_id']] = {
            'num':   r['horse_num'],
            'name':  r['horse_name'],
            'pop':   r['popularity'],
            'place': r['actual_place'],
        }
    return out


def _horse_place_map(conn):
    """race_id → {馬番: {name, pop, place}}。記事の版の軸の着順を引くのに使う。

    `_axis_place_map` は rl_rank==1 の行だけなので、軸が動いた日は
    「記事に出した馬」の着順が引けない（2026-12-19 の中山10R）。
    """
    out = {}
    for r in conn.execute(
            'SELECT race_id, horse_num, horse_name, popularity, actual_place '
            'FROM race_predictions'):
        out.setdefault(r['race_id'], {})[r['horse_num']] = {
            'num': r['horse_num'], 'name': r['horse_name'],
            'pop': r['popularity'], 'place': r['actual_place'],
        }
    return out


def _article_axis_map(conn):
    """race_id → **記事に出したときの**軸と相手（2026-12-19）。

    🔴 なぜ必要か（2026-12-19 の中山10R）:
       朝の記事は ◎1 シャローファースト（conf 70）で出したのに、成績ページは
       ◎7 タケルムサシ（conf 68）と記録していた。10:55 の追い更新で軸が
       市場1番人気に追従して動いたため。記事を読んだ人の◎は2着、記録側の◎は
       1着で、同じレースの成績が2通りある状態だった。

    🔑 **実測で記事レースの 21.1%（166本中35本）で軸が動いている。**
       稀な例外ではないので、記事レースの集計は「記事に出した版」で行う。
       （全レース・推奨レースの集計は従来どおり最後の版のまま。あちらは
       「AIの順位そのものの当たり具合」を見るもので、記事とは別の問い。）

    `prediction_snapshots` はその日の**最初の refresh を 'refresh'**、
    以降の追い更新を 'refresh_<時>' で持つ（実データで確認）。記事はその日
    最初の refresh の `latest.json` から作るので 'refresh' が記事の版。
    """
    out = {}
    for r in conn.execute(
            "SELECT race_id, horse_num, horse_name, rl_rank, fuku_prob "
            "FROM prediction_snapshots WHERE snapshot = 'refresh' AND rl_rank <= 3"):
        e = out.setdefault(r['race_id'], {})
        e[r['rl_rank']] = (r['horse_num'], r['horse_name'], r['fuku_prob'])
    return out


def _as_article_row(r, art):
    """`shadow_bets` の行を「記事に出した版」の軸に差し替えた dict にする。

    差し替えられないとき（その日の 'refresh' が無い等）は元の行をそのまま返す。
    ⚠ `conf` は別に持つ（`_article_conf`）。ここでは軸と相手だけを入れ替える。
    """
    e = art.get(r['race_id'])
    if not e or 1 not in e:
        return r, False
    d = {k: r[k] for k in r.keys()}
    moved = (d.get('rl1_num') != e[1][0])
    d['rl1_num'], d['rl1_name'] = e[1][0], e[1][1]
    d['rl2_num'] = e[2][0] if 2 in e else None
    d['rl3_num'] = e[3][0] if 3 in e else None
    return d, moved


def _article_conf(art, race_id, fallback):
    """記事に出したときの conf（`prediction_snapshots` の軸の fuku_prob）。"""
    e = art.get(race_id)
    if not e or 1 not in e or e[1][2] is None:
        return fallback
    return min(99, max(0, int(round(float(e[1][2]) * 100))))


def _race_row(r, conf, is_rec, is_main, divs, axis, places=None, moved=False):
    """レース1本ぶんの表示用の行。

    🔴 当日分の一覧（`latest_day.races`）と直近一覧（`recent`）は**この1つの
       実装を共有する**。2026-11-10 に同じ量を2か所で数えて件数が食い違った
       （τ=0.60 の 134 と 124.3）ので、行の作り方を分けない。
    """
    hits = {}
    for lb, bt, n in SHADOW_BETS:
        table = divs.get(r['race_id'], {}).get(bt)
        key = _combo_key(r, n)
        if key is None or not table:
            hits[lb] = None                      # 評価不能
        else:
            hits[lb] = int(table[key]) if key in table else 0
    # 🔴 馬名は `shadow_bets.rl1_name`（馬番と同じ行に書かれる）を正とする。
    #    人気・着順は `race_predictions` の軸行からだが、**馬番が一致した
    #    ときだけ**使う。別の馬の着順を◎の着順として出さないため。
    a = axis.get(r['race_id']) or {}
    if a.get('num') != r['rl1_num']:
        # 🔴 2026-12-19: 記事の版の軸は `race_predictions` の rl_rank==1 と
        #    別の馬のことがある（追い更新で軸が動いた日）。馬番で引き直す。
        a = ((places or {}).get(r['race_id']) or {}).get(r['rl1_num']) or {}
    return {
        'date':  r['date'], 'venue': r['racecourse'], 'num': r['race_num'],
        'cls':   r['race_class'],
        'conf':  conf,
        'rec':   1 if is_rec else 0,
        'main':  1 if is_main else 0,
        # 朝の記事の◎と、その日の最後の版の◎が別の馬だったか
        'axis_moved': 1 if moved else 0,
        'rl':    [r['rl1_num'], r['rl2_num'], r['rl3_num']],
        'axis':  {'num':  r['rl1_num'],
                  'name': r['rl1_name'] or a.get('name'),
                  'pop':  a.get('pop'),
                  'place': a.get('place')},
        'result': [r['winner_num'], r['second_num'], r['third_num']],
        'pays':  hits,
    }


SHOWN_SOURCES = (
    ('morning', 'アプリの買い目（軸1頭ベース）'),
    ('article_steady', '記事の堅実コース'),
    ('article_aggr', '記事の勝負コース'),
)
_JP = {'tansho': '単勝', 'fukusho': '複勝', 'wide': 'ワイド', 'umaren': '馬連',
       'sanrenpuku': '三連複', 'sanrentan': '三連単'}


def _shown_group(label, races):
    """races: {race_id: [行]}。レース単位の的中（どれか1点でも当たり）と、実額の回収率。"""
    if not races:
        return {'label': label, 'races': 0}
    inv = sum(r['amount'] or 0 for rs in races.values() for r in rs)
    pay_by_race = {k: sum(r['payout'] or 0 for r in rs) for k, rs in races.items()}
    pay = sum(pay_by_race.values())
    hit = sum(1 for rs in races.values() if any(r['is_hit'] == 1 for r in rs))
    cut = sorted(pay_by_race.values(), reverse=True)[3:]
    by_type = []
    for bt, jp in _JP.items():
        sub = {k: [r for r in rs if r['bet_type'] == bt] for k, rs in races.items()}
        sub = {k: v for k, v in sub.items() if v}
        if not sub:
            continue
        ti = sum(r['amount'] or 0 for rs in sub.values() for r in rs)
        tp = sum(r['payout'] or 0 for rs in sub.values() for r in rs)
        th = sum(1 for rs in sub.values() if any(r['is_hit'] == 1 for r in rs))
        pts = sum(len(rs) for rs in sub.values())
        # 🔴 回収率は必ず「3本抜き」と並べる（払戻の大きい3レースを除いた値）
        tcut = sorted((sum(r['payout'] or 0 for r in rs) for rs in sub.values()),
                      reverse=True)[3:]
        by_type.append({'type': jp, 'races': len(sub), 'hit': th,
                        'hit_rate': round(th / len(sub) * 100, 1),
                        'points_per_race': round(pts / len(sub), 1),
                        'invest': int(ti), 'payout': int(tp),
                        'roi': round(tp / ti * 100, 1) if ti else None,
                        'roi_cut3': (round(sum(tcut) / ti * 100, 1)
                                     if ti and len(sub) > 3 else None)})
    return {'label': label, 'races': len(races), 'hit': hit,
            'hit_rate': round(hit / len(races) * 100, 1),
            'invest': int(inv), 'payout': int(pay),
            'roi': round(pay / inv * 100, 1) if inv else None,
            'roi_cut3': round(sum(cut) / inv * 100, 1) if inv and len(pay_by_race) > 3 else None,
            'bets': by_type}


def calc_shown_bets(conn):
    """実際に出した買い目（朝の版）の的中と回収率（2026-11-24）。

    博士「今まで、推奨買い目の的中率と思って見てたよ」。`scope_accuracy` は
    AI上位馬を各券種1点ずつ買った**参考値**で、画面の軸1頭ベース買い目とも
    記事の2コースとも別物だった。こちらは displayed_bets の
    'morning'（アプリ）/ 'article_steady' / 'article_aggr'（記事）を、
    **出した点数・金額どおり**に race_dividends で決済した値を集める。

    - 的中はレース単位（そのレースで出した券種のどれか1点でも当たれば的中）
    - 回収率は実額（アプリは画面の金額、記事は1点100円）。必ず「3本抜き」と並べる
    - 決済が済んでいないレース（is_hit=-1 が1行でもある）は数えない
    - 「記事の対象」はその日の規則（scope.article_ids_for_day）で数える
    """
    try:
        from src.product import scope
    except Exception:
        scope = None
    try:
        # 🔴 累計の起点より前は数えない（2026-12-31 ユーザー指示「累計は一旦クリア」）。
        #    行は消していない。下限を上げているだけ。
        _ep = _stats_epoch()
        rows = conn.execute(
            "SELECT date, race_id, racecourse, race_num, snapshot, bet_type, amount, is_hit, payout "
            "FROM displayed_bets WHERE snapshot IN ('morning','article_steady','article_aggr')"
            + (" AND date >= ?" if _ep else ""),
            ((_ep,) if _ep else ())
        ).fetchall()
    except Exception:
        return None
    if not rows:
        # 🔴 累計をクリアした直後は起点以降の開催日がまだ無いので 0 行になる。
        #    None を返すと画面がカードごと消えるか、「データ蓄積中（土日結果取得後に
        #    表示されます）」という**嘘の理由**が出る。起点を入れた印を返して、
        #    画面に本当の理由を出させる。
        _ep2 = _stats_epoch()
        if _ep2:
            return {'epoch': _ep2, 'pending': True}
        return None
    confs = _axis_conf_map(conn)
    by_src = defaultdict(lambda: defaultdict(list))
    meta = {}
    for r in rows:
        by_src[r['snapshot']][r['race_id']].append(r)
        meta[r['race_id']] = (r['date'], r['racecourse'], r['race_num'])
    # 決済済みのレースだけ
    for src in by_src:
        by_src[src] = {k: v for k, v in by_src[src].items() if all(x['is_hit'] in (0, 1) for x in v)}

    target = set()
    from src.utils.db import load_race_grades
    grades = load_race_grades(conn)
    if scope is not None:
        by_day = defaultdict(list)
        for rid, (d, v, n) in meta.items():
            by_day[d].append({'race_id': rid, 'r': n, 'conf': confs.get(rid), '_venue': v or '不明',
                              'grade': grades.get(rid, '')})
        # 🔴 規則は開催日で切り替える（`scope.article_ids_for_day`）。
        #    ここで `day_selection` を直に呼ぶと、2026-11-20 以前の買い目まで
        #    今日の規則で「記事の対象」に数えてしまう（2026-11-24）。
        for d, rs in by_day.items():
            target |= scope.article_ids_for_day(d, rs)

    def _sources(filter_ids=None):
        out = []
        for key, label in SHOWN_SOURCES:
            races = by_src.get(key) or {}
            if filter_ids is not None:
                races = {k: v for k, v in races.items() if k in filter_ids}
            out.append({'key': key, 'label': label,
                        'groups': [_shown_group('全レース', races),
                                   _shown_group('記事に載せたレース（その日の規則で判定）',
                                                {k: v for k, v in races.items() if k in target})]})
        return out

    settled = {k for src in by_src.values() for k in src}
    if not settled:
        return None
    dates = sorted({meta[k][0] for k in settled})
    last = dates[-1]
    return {
        'period': {'from': dates[0], 'to': last},
        'days': len(dates),
        'sources': _sources(),
        'latest_day': {'date': last, 'sources': _sources({k for k in settled if meta[k][0] == last})},
    }


def calc_scope_accuracy(conn):
    """商品の対象範囲（推奨レース ＋ 9〜11R）の的中実績。

    🟢 **2026-11-08 にユーザーが「その日全体からの推奨レース表示に変えてください」**
       と指示した（成績ページの「うち推奨（信頼度66以上）」が 9〜11R の**入れ子**に
       なっていて、その日の推奨レースのうち 9〜11R に入るものしか出ていなかった）。
       実例 2026-11-08: その日の推奨は 5本あるのに、カードには 2本しか出ていなかった。

       🔴 これは 2026-11-04 の改正（`scope.article_kind`）への**追従漏れ**。
          あのとき記事側は「有料＝推奨（レース番号を問わない）／
          無料＝9〜11R の推奨漏れ」に変えたのに、集計側はこの関数が
          2026-10-20 に作った 9〜11R 中心の入れ子のままだった。
          → グループを `article_kind` の3分岐と同じ形に揃える:
              推奨レース（レース番号を問わない）／9〜11R の推奨漏れ／全レース

       ⚠ `scope.in_scope()` は**触っていない**（集合として同一のまま）。
          `danger_log` が `in_scope` を上書き禁止の台帳に書いているため、
          意味が動くと過去の記録と黙って比べられなくなる（row 40 と同じ理由）。
       ⚠ `scope_races`（＝カードの「うち商品の対象 N R」）も変わらない。
          対象 = 推奨 ∪ 9〜11R で、改正前後で同じ集合。

    ユーザー依頼（2026-10-19 → 10-20 に全券種へ拡張）:
        「各競馬場9から11レース及び自信のある推奨レースの的中実績、
          9から11レースに関しては、その中に推奨レースがあるならそれがわかるように」
        「複勝以外の的中率と回収率も。それの累積も。全レースの的中率と回収率も」

    🔑 範囲の判定は `src/product/scope.py` を**そのまま呼ぶ**（ここで作り直さない）。
       レース番号は `scope.is_main_race`、推奨の閾値は `scope.FLAT_MIN_CONF`（=66）。
       2026-10-16 の「危険な人気馬」で、判定条件を2箇所に分けると記事と台帳が
       静かに食い違うと分かっているため。

    🔴 「推奨」は**商品側の固定値 conf >= 66**であって、本番の `rec`
       （軸の3着内確率>=0.55 のうちその日の上位6本）ではない
       （2026-10-06 ユーザー決定）。`shadow_bets.was_recommended` も使わない
       （あちらは `rec` 由来で、しかも 2026-08-31 まで全行0だった）。

    ⚠ 期間は shadow_bets が持つ範囲（＝予想を出した全レース・walk-forward）。
      この間にモデルを2回入れ替えている（2026-08-21 / 09-15）ので、
      累積の数字は「今のモデルの実力」そのものではない。期間は `period` で出す。
    """
    try:
        from src.product import scope
    except Exception as e:  # 商品レイヤーが無い環境では出さない
        print(f'⚠ scope_accuracy スキップ（src/product/scope.py を読めない）: {e}')
        return None

    rows = conn.execute(
        '''SELECT date, race_id, racecourse, race_num, race_class,
                  rl1_num, rl1_name, rl2_num, rl3_num,
                  winner_num, second_num, third_num
           FROM shadow_bets'''
        + (' WHERE date >= ?' if _stats_epoch() else '')
        + ' ORDER BY date',
        ((_stats_epoch(),) if _stats_epoch() else ())
    ).fetchall()
    if not rows:
        # 🔴 累計をクリアした直後は起点以降の開催日がまだ無いので 0 行になる。
        #    None を返すと画面がカードごと消えるか、「データ蓄積中（土日結果取得後に
        #    表示されます）」という**嘘の理由**が出る。起点を入れた印を返して、
        #    画面に本当の理由を出させる。
        _ep2 = _stats_epoch()
        if _ep2:
            return {'epoch': _ep2, 'pending': True}
        return None

    confs = _axis_conf_map(conn)
    divs = _dividend_map(conn)
    axis = _axis_place_map(conn)

    # 軸が無い行（オッズ全滅等でRL1を決められなかった回）と conf を復元できない行は
    # 「不的中」ではなく**評価不能**なので母集団から除く。除いた数は画面に出す。
    usable, no_axis, no_conf = [], 0, 0
    for r in rows:
        if r['rl1_num'] is None:
            no_axis += 1
            continue
        if r['race_id'] not in confs:
            no_conf += 1
            continue
        usable.append(r)
    if not usable:
        # ⚠ ここは「起点より前しか無い」ではなく「行はあるが軸・conf が無くて
        #    評価不能」でも通る。pending（＝累計クリアが理由）を返すと嘘になるので
        #    返さない。起点で0行になった場合は上の `not rows` が先に拾う。
        return None

    def _is_main(r):
        return scope.is_main_race({'r': r['race_num']})

    def _is_rec(r):
        return confs[r['race_id']] >= scope.FLAT_MIN_CONF

    main = [r for r in usable if _is_main(r)]
    rec  = [r for r in usable if _is_rec(r)]
    # 9〜11R のうち推奨に入らなかったぶん（＝ article_kind の FREE）
    missed = [r for r in main if not _is_rec(r)]
    thr  = scope.FLAT_MIN_CONF

    # ── 記事に載せたレース（＝商品の対象）────────────────────────────
    # 🟢 2026-11-24 ユーザー指示「記事の対象レースに合わせて」。
    #    それまで当日分カード・日別・直近一覧は「推奨 ∪ 9〜11R」を対象にしており、
    #    記事に出した6本（各場11R＋平場の上位2本）と別物が並んでいた。
    # 🔴 規則は日付で切り替える（`scope.article_ids_for_day`）。過去の開催日を
    #    今日の規則で塗り替えると、「この日はどのレースを出したか」が嘘になる。
    from src.utils.db import load_race_grades
    grades = load_race_grades(conn)       # 重賞（2026-11-25〜）は信頼度に関係なく記事に載る
    by_day = defaultdict(list)
    for r in usable:
        by_day[r['date']].append({'race_id': r['race_id'], 'r': r['race_num'],
                                  'conf': confs[r['race_id']], '_venue': r['racecourse'] or '不明',
                                  'grade': grades.get(r['race_id'], '')})
    article_ids_by_day = {d: scope.article_ids_for_day(d, rs)
                          for d, rs in by_day.items()}
    article_ids = set().union(*article_ids_by_day.values()) if article_ids_by_day else set()

    def _is_article(r):
        return r['race_id'] in article_ids

    # 🔴 2026-12-19: 記事レースだけ「記事に出した版」の軸で集計する。
    #    追い更新（11:30/14:00）で軸が市場1番人気に追従して動くことがあり、
    #    記事を読んだ人の◎と記録の◎が別の馬になっていた（中山10R）。
    #    実測で記事レース583本中35本（6.0%）。集計への影響は小さい
    #    （全券種の回収 90.1% → 90.8%）が、1本1本の行は別物になる。
    #    ⚠ 推奨レース・全レースの集計は**従来どおり最後の版**のまま。
    #      あちらは「AIの順位そのものの当たり具合」を見るもので別の問い。
    article_axis = _article_axis_map(conn)
    horse_places = _horse_place_map(conn)
    article_rows, article_moved = [], 0
    for r in usable:
        if not _is_article(r):
            continue
        d, moved = _as_article_row(r, article_axis)
        article_rows.append(d)
        article_moved += 1 if moved else 0

    groups = [
        _group(article_rows, divs, '記事に載せたレース（その日の規則で判定）'),
        _group(rec, divs, f'推奨レース（信頼度{thr}以上）'),
        _group([r for r in rec if _is_main(r)], divs, '　うち9〜11R'),
        _group([r for r in rec if not _is_main(r)], divs, '　うち平場（9〜11R以外）'),
        _group(missed, divs, '9〜11R の推奨漏れ'),
        _group(usable, divs, '全レース'),
    ]

    # 競馬場別 9〜11R（★＝推奨の本数）
    by_venue = []
    venues = defaultdict(list)
    for r in main:
        venues[r['racecourse'] or '不明'].append(r)
    for venue, rs in venues.items():
        g = _group(rs, divs, venue)
        g['venue'] = venue
        g['rec_races'] = sum(1 for r in rs if _is_rec(r))
        g['by_num'] = [
            {'num': num,
             'races': len([r for r in rs if r['race_num'] == num]),
             'rec': sum(1 for r in rs if r['race_num'] == num and _is_rec(r)),
             'hit': _bet_stats([r for r in rs if r['race_num'] == num],
                               divs, '複勝', 'fukusho', 1)['hit']}
            for num in scope.MAIN_RACE_NUMS
        ]
        by_venue.append(g)
    by_venue.sort(key=lambda d: -d['races'])

    # 月別の単月と累計（全券種を1点ずつ買った場合）
    monthly, cum_n, cum_h, cum_pay = [], 0, 0, 0.0
    months = sorted({(r['date'] or '')[:7] for r in usable if r['date']})
    for m in months:
        rs = [r for r in usable if (r['date'] or '').startswith(m)]
        gt = _group(rs, divs, m)
        g = gt['total']
        pay = sum(_bet_stats(rs, divs, lb, bt, n)['_pay']
                  for lb, bt, n in SHADOW_BETS)
        cum_n += g['races']
        cum_h += g['hit']
        cum_pay += pay
        monthly.append({
            'month':    m,
            'races':    len(rs),
            'bets':     g['races'],
            'hit':      g['hit'],
            'hit_rate': g['hit_rate'],
            'roi':      g['roi'],
            'cum_bets': cum_n,
            'cum_hit':  cum_h,
            'cum_rate': round(cum_h / cum_n * 100, 1) if cum_n else None,
            'cum_roi':  round(cum_pay / (cum_n * 100) * 100, 1) if cum_n else None,
        })

    # ── 当日分（最新の開催日）と日別サマリ ───────────────────────────
    # ユーザー依頼（2026-10-31）:「累計は累計、当日分は日付など一目でわかるように」。
    # これまでカード全体が累計で、日付はグレーの小さな期間表記しか無かった。
    #
    # 🔴 払戻をまだ1件も引けていない日は「全部ハズレ」ではなく **結果待ち**。
    #    夜の結果取得が走る前に 0% と出すと、当日朝に見た人が外れたと誤読する。
    #    `settled` で区別し、画面側はそのとき数字を出さない。
    day_dates = sorted({r['date'] for r in usable if r['date']})

    def _day_rows(d):
        return [r for r in usable if r['date'] == d]

    def _venues_of(rs):
        return sorted({r['racecourse'] or '不明' for r in rs})

    def _settled(rs):
        return any(divs.get(r['race_id']) for r in rs)

    daily = []
    for d in reversed(day_dates[-12:]):          # 新しい順・直近12開催日
        rs = _day_rows(d)
        gt = _group(rs, divs, d)['total']
        daily.append({
            'date':        d,
            'venues':      _venues_of(rs),
            'races':       len(rs),
            'scope_races': len([r for r in rs if _is_article(r)]),
            'bets':        gt['races'],
            'hit':         gt['hit'],
            'hit_rate':    gt['hit_rate'],
            'roi':         gt['roi'],
            'settled':     _settled(rs),
        })

    latest_day = None
    if day_dates:
        d = day_dates[-1]
        rs = _day_rows(d)
        latest_day = {
            'date':        d,
            'venues':      _venues_of(rs),
            'races':       len(rs),
            'scope_races': len([r for r in rs if _is_article(r)]),
            'settled':     _settled(rs),
            'groups': [
                _group([r for r in rs if _is_article(r)], divs, '記事に載せたレース'),
                _group(rs, divs, '全レース'),
            ],
            # ユーザー依頼（2026-11-14）:「その日の全ての推奨レースをまとめた
            # 結果表示をしてくれ」→ 2026-11-24「記事の対象レースに合わせて」。
            # **記事に出したレースだけ**を会場・R順に並べる。
            'race_list': sorted(
                [_race_row(_as_article_row(r, article_axis)[0],
                           _article_conf(article_axis, r['race_id'],
                                         confs[r['race_id']]),
                           _is_rec(r), _is_main(r), divs, axis,
                           horse_places, _as_article_row(r, article_axis)[1])
                 for r in rs if _is_article(r)],
                key=lambda d: (d['venue'] or '', d['num'] or 0)),
        }

    # 直近の対象レース一覧（記事に載せたレース）。★が付いた行は信頼度66以上。
    recent = []
    for r in reversed(usable):
        if not _is_article(r):
            continue
        d, moved = _as_article_row(r, article_axis)
        recent.append(_race_row(
            d, _article_conf(article_axis, r['race_id'], confs[r['race_id']]),
            _is_rec(r), _is_main(r), divs, axis, horse_places, moved))
        if len(recent) >= 40:
            break

    dates = [r['date'] for r in usable if r['date']]
    return {
        'conf_strong': thr,
        'main_nums':   list(scope.MAIN_RACE_NUMS),
        'bet_types':   [lb for lb, _, _ in SHADOW_BETS],
        'period':      {'from': min(dates) if dates else None,
                        'to':   max(dates) if dates else None},
        'races':       len(usable),
        'excluded':    {'no_axis': no_axis, 'no_conf': no_conf},
        # 記事の版と最後の版で◎が別の馬だった記事レースの本数
        'article_axis_moved': article_moved,
        'groups':      groups,
        'by_venue':    by_venue,
        'monthly':     monthly,
        'latest_day':  latest_day,
        'daily':       daily,
        'recent':      recent,
    }


def _top_pays(rows, divs):
    """券種ごとに「その集合でいちばん高かった的中」を1件返す（2026-12-16）。

    `_bet_stats` の `top_pay` は金額だけなので、どのレースだったかが分からない。
    ここでは金額とレースを一緒に返す。同額なら会場名・レース番号の順で先に出る方。
    """
    out = []
    for lb, bt, n in SHADOW_BETS:
        best = None
        for r in rows:
            table = divs.get(r['race_id'], {}).get(bt)
            key = _combo_key(r, n)
            if key is None or not table or key not in table:
                continue
            pay = int(float(table[key] or 0))
            cand = {'type': lb, 'pay': pay, 'venue': r['racecourse'],
                    'num': r['race_num'], 'combo': key,
                    'horse': r['rl1_name'], 'race_id': r['race_id']}
            if best is None or pay > best['pay']:
                best = cand
        out.append(best or {'type': lb, 'pay': None})
    return out


def _venue_groups(rows, divs, is_rec=None):
    """競馬場ごとに1グループ。本数の多い順。"""
    venues = defaultdict(list)
    for r in rows:
        venues[r['racecourse'] or '不明'].append(r)
    out = []
    for venue, rs in sorted(venues.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        g = _group(rs, divs, venue)
        g['venue'] = venue
        if is_rec is not None:
            g['rec_races'] = sum(1 for r in rs if is_rec(r))
        out.append(g)
    return out


def _article_real_bets(conn, article_ids, today=None):
    """記事の2コースで**実際に出した買い目**を、出した点数・金額どおりに決済する。

    🔴 2026-12-20 ユーザー指示。それまで ③ も「AI上位の馬を各券種1点ずつ」の
       参考値で作っていた。博士「え？推奨3レースあって、1レース三連複1点の
       買い目なの？」——実際の記事の三連複は ◎からの流しで **1レース平均6.8点**
       （阪神1R なら10点）であり、1点ではない。
       記事レースは買い目が実在するので、③④は**本物で数える**。

    ⚠ ①② の推奨レースは参考値のまま。推奨のうち記事に載らないぶんには
      買い目そのものが無いので、原理的に参考値でしか出せない。

    - `displayed_bets` の 'article_steady'（堅実＝単勝・複勝・ワイド）と
      'article_aggr'（勝負＝馬連・三連複・三連単）。その日最初の版（keep_first）
    - 決済が済んでいないレース（`is_hit=-1` が1行でもある）は数えない
    - 的中はレース単位（そのレースで出した券種のどれか1点でも当たれば的中）
    """
    try:
        _ep = _stats_epoch()
        rows = conn.execute(
            "SELECT date, race_id, snapshot, bet_type, amount, is_hit, payout "
            "FROM displayed_bets WHERE snapshot IN ('article_steady','article_aggr')"
            + (" AND date >= ?" if _ep else ""),
            ((_ep,) if _ep else ())
        ).fetchall()
    except Exception:
        return None
    if not rows:
        return None
    by_race = defaultdict(list)
    dates = {}
    for r in rows:
        if r['race_id'] not in article_ids:
            continue
        by_race[r['race_id']].append(r)
        dates[r['race_id']] = r['date']
    # 決済済みだけ
    by_race = {k: v for k, v in by_race.items()
               if all(x['is_hit'] in (0, 1) for x in v)}
    if not by_race:
        return None
    todays = {k: v for k, v in by_race.items() if dates.get(k) == today}
    return {
        'today': _shown_group('本日', todays),
        'cum':   _shown_group('累計', by_race),
    }


def _article_real_top_pay(conn, article_ids, today):
    """本日の記事の買い目のうち、券種ごとにいちばん高かった的中1件。"""
    try:
        rows = conn.execute(
            "SELECT race_id, racecourse, race_num, bet_type, combo, payout, is_hit "
            "FROM displayed_bets WHERE snapshot IN ('article_steady','article_aggr') "
            "AND date = ? AND is_hit = 1", (today,)
        ).fetchall()
    except Exception:
        return None
    best = {}
    for r in rows:
        if r['race_id'] not in article_ids:
            continue
        jp = _JP.get(r['bet_type'], r['bet_type'])
        pay = int(float(r['payout'] or 0))
        if jp not in best or pay > best[jp]['pay']:
            best[jp] = {'type': jp, 'pay': pay, 'venue': r['racecourse'],
                        'num': r['race_num'], 'combo': r['combo'],
                        'race_id': r['race_id']}
    order = ['単勝', '複勝', 'ワイド', '馬連', '三連複', '三連単']
    return [best.get(k, {'type': k, 'pay': None}) for k in order]


def calc_scoreboard(conn):
    """成績ページの見出しを4区分にまとめる（2026-12-16 ユーザー指示）。

    ユーザー依頼: 別チャットで作っている地方競馬のアプリと同じ並びにする。
        ① 推奨レースの本日の結果と累計（各券種別に回収率・的中率）
        ② 推奨レースの本日の結果と累計（各競馬場）
        ③ 記事レースの本日の結果と累計（各券種別に回収率・的中率）
        ④ 本日の的中馬券の最高払戻（各券種別）

    🔴 **基準は `scope_accuracy` と同じ「AI上位の馬を各券種1点ずつ買った参考値」。**
       実際に出した買い目（アプリの軸1頭ベース／記事の2コース）ではない。
       2026-11-24 に博士が「今まで、推奨買い目の的中率と思って見てたよ」と
       言った取り違えを繰り返さないよう、`basis` に明記して画面にも出す。
       実際の買い目の実績は `shown_bets`（別カード）が持っている。
       推奨レースのうち記事に載らなかったぶんには買い目自体が無いので、
       ①② は原理的にこの参考値でしか出せない。

    🔴 範囲の判定は `src/product/scope.py` をそのまま呼ぶ。
       - 推奨 = `conf >= scope.FLAT_MIN_CONF`（=66・商品側の固定値）
       - 記事 = `scope.article_ids_for_day`（**日付で規則が切り替わる**）
       ここで `day_selection` を直に呼ばない（過去の開催日を今日の規則で
       塗り替えると「この日はどのレースを出したか」が嘘になる・2026-11-24）。

    🔴 回収率は素の値だけを出さない。`_group` が `roi_cut1`/`roi_cut3` を
       一緒に返すので画面もそれを並べる。100%を超えるセルは例外なく
       高配当1〜2本で作られている、というのがこのプロジェクトの繰り返しの実測。

    🔴 払戻をまだ1件も引けていない日は「全部ハズレ」ではなく**結果待ち**。
       `settled` で区別し、画面はそのとき数字を出さない。
    """
    try:
        from src.product import scope
    except Exception as e:
        print(f'⚠ scoreboard スキップ（src/product/scope.py を読めない）: {e}')
        return None

    rows = conn.execute(
        '''SELECT date, race_id, racecourse, race_num, race_class,
                  rl1_num, rl1_name, rl2_num, rl3_num,
                  winner_num, second_num, third_num
           FROM shadow_bets'''
        + (' WHERE date >= ?' if _stats_epoch() else '')
        + ' ORDER BY date',
        ((_stats_epoch(),) if _stats_epoch() else ())
    ).fetchall()
    if not rows:
        # 🔴 累計をクリアした直後は、起点以降の開催日がまだ無いので 0 行になる。
        #    これは「成績が無い」のであって「集計に失敗した」のではない。
        #    画面が黙ってカードを消さないよう、起点だけ入れた印を返す
        #    （`today` を入れないので表そのものは出ない）。
        _ep = _stats_epoch()
        if _ep:
            return {'epoch': _ep, 'pending': True}
        return None

    confs = _axis_conf_map(conn)
    divs = _dividend_map(conn)

    usable = [r for r in rows
              if r['rl1_num'] is not None and r['race_id'] in confs]
    if not usable:
        # ⚠ 上の `not usable` と同じ理由で pending を返さない（評価不能でも通る）。
        return None

    from src.utils.db import load_race_grades
    grades = load_race_grades(conn)
    by_day = defaultdict(list)
    for r in usable:
        by_day[r['date']].append({'race_id': r['race_id'], 'r': r['race_num'],
                                  'conf': confs[r['race_id']],
                                  '_venue': r['racecourse'] or '不明',
                                  'grade': grades.get(r['race_id'], '')})
    article_ids = set()
    for d, rs in by_day.items():
        article_ids |= scope.article_ids_for_day(d, rs)

    def _is_rec(r):
        return confs[r['race_id']] >= scope.FLAT_MIN_CONF

    def _is_article(r):
        return r['race_id'] in article_ids

    day_dates = sorted({r['date'] for r in usable if r['date']})
    today = day_dates[-1] if day_dates else None
    today_rows = [r for r in usable if r['date'] == today]

    rec_all = [r for r in usable if _is_rec(r)]
    rec_today = [r for r in today_rows if _is_rec(r)]
    # 🔴 記事レースは「記事に出した版」の軸で集計する（2026-12-19）。
    #    追い更新で軸が動いた日に、記事を読んだ人の◎と別の馬で数えないため。
    #    推奨レースは従来どおり最後の版（別の問いなので揃えない）。
    article_axis = _article_axis_map(conn)
    art_all = [_as_article_row(r, article_axis)[0]
               for r in usable if _is_article(r)]
    art_today = [_as_article_row(r, article_axis)[0]
                 for r in today_rows if _is_article(r)]
    art_moved_today = sum(1 for r in today_rows if _is_article(r)
                          and _as_article_row(r, article_axis)[1])
    # ③④は実際に出した買い目で作る（取れなければ参考値に落ちる）
    article_real = _article_real_bets(conn, article_ids, today)
    article_top = _article_real_top_pay(conn, article_ids, today) if article_real else None

    def _settled(rs):
        return any(divs.get(r['race_id']) for r in rs)

    return {
        'basis': ('AI上位の馬を各券種1点ずつ買った場合の参考値。'
                  '実際に出した買い目の実績ではありません'),
        'article_basis': ('記事レースは「朝の記事に出した版」の軸で数えています'
                          '（追い更新で軸が動いた日に、記事と別の馬で数えないため）'),
        # ⚠ この文字列は HTML にそのまま入る。markdown の ** は効かないので使わない。
        'article_basis_real': ('③④は<b>記事に実際に出した買い目</b>（堅実＝単勝・複勝・'
                               'ワイド／勝負＝馬連・三連複・三連単）を、出した点数・'
                               '金額どおりに決済した値です。①②の参考値とは別物'),
        'conf_strong': scope.FLAT_MIN_CONF,
        'bet_types': [lb for lb, _, _ in SHADOW_BETS],
        # 🔴 累計の起点（2026-12-31 ユーザー指示でクリアした）。画面に出す。
        #    これより前の開催日は数えていない（データは消していない）。
        'epoch': _stats_epoch(),
        'period': {'from': day_dates[0] if day_dates else None, 'to': today},
        'days': len(day_dates),
        'today': {
            'date': today,
            'settled': _settled(today_rows),
            'races': len(today_rows),
            'rec_races': len(rec_today),
            'article_races': len(art_today),
            'article_axis_moved': art_moved_today,
            'venues': sorted({r['racecourse'] or '不明' for r in today_rows}),
        },
        # ① 推奨レース × 券種
        'rec_by_bet': {
            'today': _group(rec_today, divs, '本日'),
            'cum':   _group(rec_all, divs, '累計'),
        },
        # ② 推奨レース × 競馬場
        'rec_by_venue': {
            'today': _venue_groups(rec_today, divs),
            'cum':   _venue_groups(rec_all, divs),
        },
        # ③ 記事レース × 券種
        #    🔴 2026-12-20 ユーザー指示で**実際に出した買い目**に差し替えた。
        #    取れないとき（古い日・displayed_bets が無い）は参考値に落とす。
        'article_by_bet': article_real or {
            'today': _group(art_today, divs, '本日'),
            'cum':   _group(art_all, divs, '累計'),
        },
        'article_is_real_bets': bool(article_real),
        # ④ 本日の的中の最高払戻（券種別）。推奨・記事それぞれ
        #    記事は③と揃えて**実際に出した買い目**から取る。
        'today_top_pay': {
            'rec':     _top_pays(rec_today, divs),
            'article': article_top or _top_pays(art_today, divs),
            'all':     _top_pays(today_rows, divs),
        },
    }


def calc_divergence_analysis(conn):
    """AI予測 vs 市場オッズの乖離分析 + 結果との相関。

    馬ごとに「AI確率 / 市場確率」の比率を算出し、その比率帯別に
    実際の的中率（1着率・3着内率）を集計する。
    AIが市場より高く評価した馬が実際に走ったか？を定量化。

    Returns dict for stats.json, or None if data insufficient.
    """
    rows = conn.execute('''
        SELECT date, race_id, racecourse, race_num,
               horse_num, horse_name, popularity,
               tansho_odds, rl_rank, win_prob, cal_prob, fuku_prob,
               actual_place
        FROM race_predictions
        WHERE actual_place IS NOT NULL
          AND tansho_odds IS NOT NULL AND tansho_odds > 0
          AND win_prob IS NOT NULL AND win_prob > 0
    ''').fetchall()

    if len(rows) < 20:
        return None

    races = defaultdict(list)
    for r in rows:
        races[r['race_id']].append(dict(r))

    races = {k: v for k, v in races.items() if len(v) >= 4}
    if not races:
        return None

    records = []
    for race_id, horses in races.items():
        raw_mkt = [1.0 / h['tansho_odds'] for h in horses]
        mkt_total = sum(raw_mkt)
        if mkt_total <= 0:
            continue
        mkt_probs = [p / mkt_total for p in raw_mkt]

        for i, h in enumerate(horses):
            ai_p = h['win_prob']
            mkt_p = mkt_probs[i]
            ratio = ai_p / mkt_p if mkt_p > 0.001 else 0
            records.append({
                'date': h['date'],
                'race_id': race_id,
                'racecourse': h.get('racecourse', ''),
                'horse_num': h['horse_num'],
                'horse_name': h.get('horse_name', ''),
                'popularity': h.get('popularity', 99),
                'rl_rank': h.get('rl_rank', 99),
                'ai_prob': round(ai_p, 4),
                'mkt_prob': round(mkt_p, 4),
                'ratio': round(ratio, 3),
                'tansho_odds': h['tansho_odds'],
                'actual_place': h['actual_place'],
                'won': h['actual_place'] == 1,
                'top3': h['actual_place'] <= 3,
            })

    if not records:
        return None

    def _ratio_bucket(r):
        if r < 0.5:   return 'AI<<市場(<0.5x)'
        if r < 0.8:   return 'AI<市場(0.5-0.8x)'
        if r < 1.2:   return '一致(0.8-1.2x)'
        if r < 2.0:   return 'AI>市場(1.2-2.0x)'
        if r < 3.0:   return 'AI>>市場(2.0-3.0x)'
        return 'AI>>>市場(3.0x+)'

    bucket_order = [
        'AI<<市場(<0.5x)', 'AI<市場(0.5-0.8x)', '一致(0.8-1.2x)',
        'AI>市場(1.2-2.0x)', 'AI>>市場(2.0-3.0x)', 'AI>>>市場(3.0x+)',
    ]

    buckets = defaultdict(list)
    for rec in records:
        buckets[_ratio_bucket(rec['ratio'])].append(rec)

    def _tansho_roi(recs):
        """全頭に単勝100円を賭けた場合の実回収率(%)。

        「バケット平均オッズ×勝率」の概算はバケット内で実際に勝つ馬が
        低オッズ側に偏る分だけ上振れするため、勝ち馬の実オッズの合計で
        厳密に計算する（払戻 = Σ won×odds×100 / 投資 = n×100）。
        """
        n = len(recs)
        if n == 0:
            return 0.0
        payout = sum(r['tansho_odds'] for r in recs if r['won'])
        return round(payout / n * 100, 1)

    bucket_stats = []
    for bname in bucket_order:
        br = buckets.get(bname, [])
        if not br:
            continue
        n = len(br)
        wins = sum(1 for r in br if r['won'])
        top3s = sum(1 for r in br if r['top3'])
        bucket_stats.append({
            'bucket': bname,
            'count': n,
            'win_rate': round(wins / n * 100, 1),
            'top3_rate': round(top3s / n * 100, 1),
            'tansho_roi': _tansho_roi(br),
            'avg_ai_prob': round(sum(r['ai_prob'] for r in br) / n, 4),
            'avg_mkt_prob': round(sum(r['mkt_prob'] for r in br) / n, 4),
        })

    # ── 人気帯×RL帯マトリクス ──────────────────────────────────────────
    # 「市場1番人気なのにRL5」「市場5番人気なのにRL1」のような順位の食い違いが
    # 実際の勝率・回収率にどう出るかをセル単位で蓄積する（2026-07-27導入）。
    def _rank_band(rank):
        if rank == 1:
            return '1'
        if rank <= 3:
            return '2-3'
        if rank <= 5:
            return '4-5'
        if rank <= 9:
            return '6-9'
        return '10+'

    band_order = ['1', '2-3', '4-5', '6-9', '10+']
    matrix_cells = defaultdict(list)
    for rec in records:
        pop, rl = rec['popularity'], rec['rl_rank']
        if pop is None or rl is None or pop >= 99 or rl >= 99:
            continue  # 順位不明の馬はマトリクスから除外
        matrix_cells[(_rank_band(pop), _rank_band(rl))].append(rec)

    rank_matrix = []
    for pop_band in band_order:
        for rl_band in band_order:
            cell = matrix_cells.get((pop_band, rl_band), [])
            if not cell:
                continue
            n = len(cell)
            wins = sum(1 for r in cell if r['won'])
            top3s = sum(1 for r in cell if r['top3'])
            rank_matrix.append({
                'pop_band': pop_band,
                'rl_band': rl_band,
                'count': n,
                'win_rate': round(wins / n * 100, 1),
                'top3_rate': round(top3s / n * 100, 1),
                'tansho_roi': _tansho_roi(cell),
            })

    ai_fav_wins = sum(1 for r in records if r['rl_rank'] == 1 and r['won'])
    ai_fav_total = sum(1 for r in records if r['rl_rank'] == 1)
    mkt_fav_wins = sum(1 for r in records if r['popularity'] == 1 and r['won'])
    mkt_fav_total = sum(1 for r in records if r['popularity'] == 1)

    agree = sum(1 for r in records
                if r['rl_rank'] == 1 and r['popularity'] == 1)
    disagree_total = ai_fav_total - agree
    disagree_ai_wins = sum(1 for r in records
                          if r['rl_rank'] == 1 and r['popularity'] != 1 and r['won'])
    disagree_mkt_wins = sum(1 for r in records
                           if r['popularity'] == 1 and r['rl_rank'] != 1 and r['won'])

    top_overvalued = sorted(
        [r for r in records if r['ratio'] >= 2.0],
        key=lambda x: -x['ratio'],
    )[:10]
    top_undervalued = sorted(
        [r for r in records if r['ratio'] <= 0.5],
        key=lambda x: x['ratio'],
    )[:10]

    def _simplify(r):
        return {
            'date': r['date'], 'racecourse': r['racecourse'],
            'horse': r['horse_name'], 'num': r['horse_num'],
            'ai': r['ai_prob'], 'mkt': r['mkt_prob'],
            'ratio': r['ratio'], 'place': r['actual_place'],
        }

    by_date = defaultdict(lambda: {'n': 0, 'ai_wins': 0, 'mkt_wins': 0,
                                    'agree': 0, 'disagree_ai': 0, 'disagree_mkt': 0})
    for r in records:
        d = r['date'][:10] if r['date'] else 'unknown'
        by_date[d]['n'] += 1
        if r['rl_rank'] == 1:
            if r['won']:
                by_date[d]['ai_wins'] += 1
            if r['popularity'] == 1:
                by_date[d]['agree'] += 1
            else:
                if r['won']:
                    by_date[d]['disagree_ai'] += 1
        if r['popularity'] == 1 and r['rl_rank'] != 1:
            if r['won']:
                by_date[d]['disagree_mkt'] += 1

    daily = [{'date': d, **v} for d, v in sorted(by_date.items())]

    return {
        'total_horses': len(records),
        'total_races': len(races),
        'bucket_stats': bucket_stats,
        'rank_matrix': rank_matrix,
        'ai_fav_win_rate': round(ai_fav_wins / ai_fav_total * 100, 1) if ai_fav_total else 0,
        'mkt_fav_win_rate': round(mkt_fav_wins / mkt_fav_total * 100, 1) if mkt_fav_total else 0,
        'agree_count': agree,
        'disagree_count': disagree_total,
        'disagree_ai_wins': disagree_ai_wins,
        'disagree_mkt_wins': disagree_mkt_wins,
        'top_overvalued': [_simplify(r) for r in top_overvalued],
        'top_undervalued': [_simplify(r) for r in top_undervalued],
        'daily': daily,
    }


def calc_odds_movement_analysis(conn):
    """朝オッズ→直前オッズの変動と結果の相関分析。

    race_predictions.tansho_odds（朝オッズ）と odds_snapshots（直前オッズ）を突合し、
    変動幅×結果の関係を集計する。

    Returns dict or None if insufficient data.
    """
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    if 'odds_snapshots' not in tables:
        return None

    rows = conn.execute('''
        SELECT rp.date, rp.race_id, rp.racecourse, rp.race_num,
               rp.horse_num, rp.horse_name, rp.popularity,
               rp.tansho_odds AS morning_odds, rp.rl_rank,
               rp.actual_place,
               os.tansho AS chokuzen_odds, os.captured_at
        FROM race_predictions rp
        INNER JOIN (
            SELECT race_id, horse_num, tansho, captured_at,
                   ROW_NUMBER() OVER (
                       PARTITION BY race_id, horse_num
                       ORDER BY captured_at DESC
                   ) AS rn
            FROM odds_snapshots
            WHERE tansho IS NOT NULL AND tansho >= 1.0
        ) os ON os.race_id = rp.race_id
              AND os.horse_num = rp.horse_num
              AND os.rn = 1
        WHERE rp.actual_place IS NOT NULL
          AND rp.tansho_odds IS NOT NULL AND rp.tansho_odds >= 1.0
    ''').fetchall()
    # 🔴 単勝オッズは最低1.0倍。> 0 だと 2026-06〜07 に混入した 0.1倍のゴミ値
    #    （_sanitize_win_odds 導入前）を拾い、「変動 +76000%」のような
    #    無意味な行が集計と表示に流れる。engine.MIN_VALID_WIN_ODDS と同じ 1.0 で弾く。

    if len(rows) < 10:
        return None

    records = []
    for r in [dict(row) for row in rows]:
        morning = r['morning_odds']
        chokuzen = r['chokuzen_odds']
        if morning <= 0 or chokuzen <= 0:
            continue
        change_pct = (chokuzen - morning) / morning * 100
        records.append({
            'date': r['date'],
            'race_id': r['race_id'],
            'racecourse': r.get('racecourse', ''),
            'horse_num': r['horse_num'],
            'horse_name': r.get('horse_name', ''),
            'popularity': r.get('popularity', 99),
            'rl_rank': r.get('rl_rank', 99),
            'morning_odds': round(morning, 1),
            'chokuzen_odds': round(chokuzen, 1),
            'change_pct': round(change_pct, 1),
            'abs_diff': round(morning - chokuzen, 2),
            'actual_place': r['actual_place'],
            'won': r['actual_place'] == 1,
            'top3': r['actual_place'] <= 3,
        })

    if not records:
        return None

    def _is_hot(pct, abs_diff):
        """index.html updateOddsAndEV() の 急騰(hot) バッジ判定条件と完全一致させる。"""
        return pct <= -30 and abs_diff >= 3.0

    def _is_warm(pct, abs_diff):
        """同、上昇(warm) バッジ判定条件と完全一致させる。"""
        return pct <= -20 and abs_diff >= 2.0

    def _move_bucket(pct, abs_diff):
        """朝→直前オッズの変動を分類する。急騰/上昇バケットは、アプリ画面の
        急騰/上昇バッジが実際に表示される条件（%下落かつオッズ差の絶対値）と
        完全に一致させている。%だけ見れば同じ範囲でも、オッズの絶対差が小さく
        バッジが出ない馬は「相当(バッジ対象外)」に分けて区別する
        （2026-07-22、集計側の閾値がアプリのバッジ条件とズレていたため是正）。
        """
        if pct <= -30:
            return '急騰(↓30%+)' if _is_hot(pct, abs_diff) else '急騰相当(バッジ対象外)'
        if pct <= -15:
            return '上昇(↓15-30%)' if _is_warm(pct, abs_diff) else '上昇相当(バッジ対象外)'
        if pct < 15:
            return '横ばい(±15%)'
        if pct < 30:
            return '下降(↑15-30%)'
        return '急落(↑30%+)'

    bucket_order = ['急騰(↓30%+)', '急騰相当(バッジ対象外)',
                     '上昇(↓15-30%)', '上昇相当(バッジ対象外)',
                     '横ばい(±15%)', '下降(↑15-30%)', '急落(↑30%+)']

    buckets = defaultdict(list)
    for rec in records:
        buckets[_move_bucket(rec['change_pct'], rec['abs_diff'])].append(rec)

    bucket_stats = []
    for bname in bucket_order:
        br = buckets.get(bname, [])
        if not br:
            continue
        n = len(br)
        wins = sum(1 for r in br if r['won'])
        top3s = sum(1 for r in br if r['top3'])
        bucket_stats.append({
            'bucket': bname,
            'count': n,
            'win_rate': round(wins / n * 100, 1),
            'top3_rate': round(top3s / n * 100, 1),
            'avg_change_pct': round(sum(r['change_pct'] for r in br) / n, 1),
        })

    big_risers = sorted(
        [r for r in records if r['change_pct'] <= -20],
        key=lambda x: x['change_pct'],
    )[:10]
    big_fallers = sorted(
        [r for r in records if r['change_pct'] >= 20],
        key=lambda x: -x['change_pct'],
    )[:10]

    def _simplify(r):
        return {
            'date': r['date'], 'racecourse': r['racecourse'],
            'horse': r['horse_name'], 'num': r['horse_num'],
            'morning': r['morning_odds'], 'chokuzen': r['chokuzen_odds'],
            'change': r['change_pct'], 'place': r['actual_place'],
        }

    ai_agrees_market = []
    ai_disagrees_market = []
    for r in records:
        # 「市場が急騰/上昇と判断した馬」の定義もアプリのバッジ条件と揃える
        is_surge = _is_hot(r['change_pct'], r['abs_diff']) or _is_warm(r['change_pct'], r['abs_diff'])
        if is_surge and r['rl_rank'] and r['rl_rank'] <= 3:
            ai_agrees_market.append(r)
        elif is_surge and (not r['rl_rank'] or r['rl_rank'] > 5):
            ai_disagrees_market.append(r)

    return {
        'total_horses': len(records),
        'bucket_stats': bucket_stats,
        'big_risers': [_simplify(r) for r in big_risers],
        'big_fallers': [_simplify(r) for r in big_fallers],
        'ai_agrees_rising': {
            'count': len(ai_agrees_market),
            'top3_rate': round(
                sum(1 for r in ai_agrees_market if r['top3']) /
                len(ai_agrees_market) * 100, 1
            ) if ai_agrees_market else 0,
        },
        'ai_ignores_rising': {
            'count': len(ai_disagrees_market),
            'top3_rate': round(
                sum(1 for r in ai_disagrees_market if r['top3']) /
                len(ai_disagrees_market) * 100, 1
            ) if ai_disagrees_market else 0,
        },
    }


def _save_divergence_weekly(divergence, odds_movement, base_dir):
    """divergence_weekly.json に週次蓄積する。"""
    path = os.path.join(base_dir, 'data', 'divergence_weekly.json')
    existing = []
    if os.path.exists(path):
        try:
            with open(path, encoding='utf-8') as f:
                existing = json.load(f)
        except Exception:
            existing = []

    today = datetime.now().strftime('%Y-%m-%d')
    entry = {
        'date': today,
        'divergence': divergence,
        'odds_movement': odds_movement,
    }

    existing_dates = {e['date'] for e in existing}
    if today in existing_dates:
        for i, e in enumerate(existing):
            if e['date'] == today:
                existing[i] = entry
                break
    else:
        existing.append(entry)

    existing.sort(key=lambda x: x['date'])

    with open(path, 'w', encoding='utf-8') as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)


def calc_model_kpi(conn):
    """AI vs 市場の log-loss を race_predictions から算出する。

    レースごとに:
      - AI確率 = win_prob（softmax出力、合計1）
      - 市場確率 = (1/tansho_odds) を同一レース内で正規化（合計1）
      - 正解 = actual_place == 1
    log-loss = -mean( y*log(p) + (1-y)*log(1-p) )

    Returns dict with overall + weekly breakdown, or None if data insufficient.
    """
    EPS = 1e-7

    rows = conn.execute('''
        SELECT date, race_id, horse_num, win_prob, tansho_odds, actual_place
        FROM race_predictions
        WHERE actual_place IS NOT NULL
          AND win_prob IS NOT NULL AND win_prob > 0
          AND tansho_odds IS NOT NULL AND tansho_odds > 0
    ''').fetchall()

    if not rows:
        return None

    races = defaultdict(list)
    for r in rows:
        races[r['race_id']].append(r)

    # 不完全なレース（馬が1頭しかない等）を除外
    races = {k: v for k, v in races.items() if len(v) >= 2}
    if not races:
        return None

    ai_losses = []
    mkt_losses = []
    weekly_data = defaultdict(lambda: {'ai_sum': 0.0, 'mkt_sum': 0.0, 'n': 0,
                                       'date': None, 'races': 0})

    for race_id, horses in races.items():
        raw_mkt = [1.0 / h['tansho_odds'] for h in horses]
        mkt_total = sum(raw_mkt)
        if mkt_total <= 0:
            continue

        mkt_probs = [p / mkt_total for p in raw_mkt]
        date = horses[0]['date']
        week = date[:10] if date else 'unknown'

        for i, h in enumerate(horses):
            y = 1.0 if h['actual_place'] == 1 else 0.0
            ai_p = max(min(h['win_prob'], 1.0 - EPS), EPS)
            mkt_p = max(min(mkt_probs[i], 1.0 - EPS), EPS)

            ai_ll = -(y * math.log(ai_p) + (1 - y) * math.log(1 - ai_p))
            mkt_ll = -(y * math.log(mkt_p) + (1 - y) * math.log(1 - mkt_p))

            ai_losses.append(ai_ll)
            mkt_losses.append(mkt_ll)

            wd = weekly_data[week]
            wd['ai_sum'] += ai_ll
            wd['mkt_sum'] += mkt_ll
            wd['n'] += 1
            wd['date'] = date

        weekly_data[week]['races'] += 1

    n_total = len(ai_losses)
    if n_total == 0:
        return None

    ai_avg = sum(ai_losses) / n_total
    mkt_avg = sum(mkt_losses) / n_total
    delta = ai_avg - mkt_avg

    weekly_list = []
    for week in sorted(weekly_data.keys()):
        wd = weekly_data[week]
        if wd['n'] == 0:
            continue
        w_ai = wd['ai_sum'] / wd['n']
        w_mkt = wd['mkt_sum'] / wd['n']
        weekly_list.append({
            'date': week,
            'races': wd['races'],
            'horses': wd['n'],
            'ai_logloss': round(w_ai, 4),
            'mkt_logloss': round(w_mkt, 4),
            'delta': round(w_ai - w_mkt, 4),
        })

    return {
        'total_races': len(races),
        'total_horses': n_total,
        'ai_logloss': round(ai_avg, 4),
        'mkt_logloss': round(mkt_avg, 4),
        'delta': round(delta, 4),
        'verdict': 'AI優位' if delta < -0.001 else ('市場優位' if delta > 0.001 else '同等'),
        'weekly': weekly_list,
    }


def _save_kpi_weekly(kpi, base_dir):
    """kpi_weekly.json に累積追記する（週ごとの最新値を上書き）。"""
    path = os.path.join(base_dir, 'data', 'kpi_weekly.json')
    existing = []
    if os.path.exists(path):
        try:
            with open(path, encoding='utf-8') as f:
                existing = json.load(f)
        except Exception:
            existing = []

    existing_dates = {e['date'] for e in existing}
    for w in kpi.get('weekly', []):
        if w['date'] not in existing_dates:
            existing.append(w)
            existing_dates.add(w['date'])
        else:
            for i, e in enumerate(existing):
                if e['date'] == w['date']:
                    existing[i] = w
                    break

    existing.sort(key=lambda x: x['date'])

    with open(path, 'w', encoding='utf-8') as f:
        json.dump(existing, f, ensure_ascii=False, indent=2)


def save_race_results(base_dir, n_days=4):
    """直近の開催日ぶんの「馬ごとの着順と配当」を data/race_results.json に書き出す。

    アプリの予想表に結果を重ねるための表示用ファイル。
    `latest.json` はレース**前**に作られるので結果を持てない。別ファイルにして
    アプリ側で race_id をキーに突き合わせる（latest.json は一切変えない）。

    🔴 `fukusho_payout` は3着内でも NULL/0 の行が約1.8%ある（スクレイプ漏れ）。
    2026-08-18③で「0円として集計すると実力を過小評価する」と実測済みなので、
    ここでも **0 を「0円」として書かない**。null にしてアプリ側で「-」と出す。

    ⚠ `tansho_payout` は1着馬にしか入らない（2着以下は0）。同じ理由で
    1着以外は null にする。
    """
    hist_path = get_history_db_path(base_dir)
    out = {'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M'),
           'dates': [], 'races': {}}
    if not os.path.exists(hist_path):
        return out
    try:
        conn = sqlite3.connect(hist_path)
        conn.row_factory = sqlite3.Row
        dates = [r['date'] for r in conn.execute(
            'SELECT DISTINCT date FROM race_history ORDER BY date DESC LIMIT ?',
            (int(n_days),)).fetchall()]
        if dates:
            ph = ','.join('?' * len(dates))
            rows = conn.execute(
                'SELECT race_id, horse_num, place, tansho_payout, fukusho_payout '
                f'FROM horse_history WHERE date IN ({ph}) AND place IS NOT NULL '
                'AND place > 0 AND place < 99', dates).fetchall()
            for r in rows:
                race = out['races'].setdefault(r['race_id'], {})
                place = int(r['place'])
                tan = r['tansho_payout'] or 0
                fuku = r['fukusho_payout'] or 0
                race[str(r['horse_num'])] = {
                    'place': place,
                    # 1着以外の単勝配当は存在しない。0を配当として書かない
                    'tan':  int(tan) if (place == 1 and tan > 0) else None,
                    # 3着内でも欠損する行があるので 0 は「不明」として null
                    'fuku': int(fuku) if (place <= 3 and fuku > 0) else None,
                }
        out['dates'] = dates
        conn.close()
    except Exception as e:
        print(f'⚠ race_results.json 生成失敗（表示のみ・予想には影響なし）: {e}')
        return out
    path = os.path.join(base_dir, 'data', 'race_results.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, separators=(',', ':'))
    print(f'✅ race_results.json 生成: {len(out["races"])}レース / {len(dates)}開催日')
    return out


def generate_stats(base_dir=None):
    base_dir = base_dir or ROOT
    db_path = get_db_path(base_dir)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    stats = {}

    # ── 実ベット: 週別ROI ────────────────────────────────────────────────
    bets = conn.execute(
        'SELECT date, bet_type, amount, is_hit, payout FROM bets WHERE is_hit >= 0 ORDER BY date'
    ).fetchall()

    weekly = {}
    for b in bets:
        week = b['date'][:7]  # YYYY-MM
        w = weekly.setdefault(week, {'invested': 0, 'recovered': 0, 'hit': 0, 'total': 0})
        w['invested']  += b['amount']
        w['recovered'] += b['payout']
        w['total']     += 1
        if b['is_hit'] == 1:
            w['hit'] += 1

    stats['weekly_roi'] = [
        {
            'month':    k,
            'invested': v['invested'],
            'recovered': v['recovered'],
            'roi':      round(v['recovered'] / v['invested'] * 100, 1) if v['invested'] else 0,
            'hit':      v['hit'],
            'total':    v['total'],
            'hit_rate': round(v['hit'] / v['total'] * 100, 1) if v['total'] else 0,
        }
        for k, v in sorted(weekly.items())
    ]

    # ── 結果取得ステータス ────────────────────────────────────────────────
    hist_path = get_history_db_path(base_dir)
    rs: dict = {'last_date': None, 'races': 0, 'venues': [],
                'workflow_run_at': None, 'workflow_result': None}
    if os.path.exists(hist_path):
        try:
            hconn = sqlite3.connect(hist_path)
            hconn.row_factory = sqlite3.Row
            row = hconn.execute('SELECT MAX(date) as d FROM race_history').fetchone()
            last_date = row['d'] if row else None
            if last_date:
                rows = hconn.execute(
                    'SELECT racecourse, COUNT(*) as cnt FROM race_history '
                    'WHERE date=? GROUP BY racecourse ORDER BY cnt DESC',
                    (last_date,)
                ).fetchall()
                rs['last_date'] = last_date
                rs['races'] = sum(r['cnt'] for r in rows)
                rs['venues'] = [{'name': r['racecourse'], 'races': r['cnt']} for r in rows]
            hconn.close()
        except Exception:
            pass

    # ⚠ ここで読む workflow_status.json は **1回前の実行結果**である。
    # ワークフローの「Write status」ステップは generate_stats より後に走るため、
    # 今まさに実行中の回のステータスはまだ書かれていない。
    # 2026-08-09に「20:10に結果取得したのに成績ページの最終実行が09:49のまま」
    # という混乱を招いた。アプリ側(index.html)は workflow_status.json を
    # その場で取り直して表示するので、以下はその取得に失敗した時の
    # フォールバック用に残しているだけ。**この値を根拠に判断しないこと。**
    wf_path = os.path.join(base_dir, 'data', 'workflow_status.json')
    if os.path.exists(wf_path):
        try:
            with open(wf_path, encoding='utf-8') as f:
                wf = json.load(f)
            rs['workflow_run_at'] = wf.get('updated_at')
            rs['workflow_result'] = wf.get('status')
        except Exception:
            pass
    stats['results_status'] = rs

    # ── 情報源の台帳（どの情報源をどう測って、いま何が本番に届いているか）──
    # 🔑 出すのは**測った数字とステータスだけ**。予測値や見込みは出さない
    #    （AI xx% バッジ・ROI予測150% と同じ事故を繰り返さないため）。
    try:
        from src.utils.source_registry import source_status
        stats['web_sources'] = source_status(base_dir)
    except Exception as e:
        print(f'⚠ 情報源台帳の読み込みに失敗（スキップ）: {e}')

    # ── モデルKPI: AI vs 市場 log-loss ────────────────────────────────────
    kpi = calc_model_kpi(conn)
    if kpi:
        stats['model_kpi'] = kpi
        _save_kpi_weekly(kpi, base_dir)

    # ── 商品の対象範囲（9〜11R ＋ 推奨レース）の的中実績 ──────────────────
    try:
        sa = calc_scope_accuracy(conn)
        if sa:
            stats['scope_accuracy'] = sa
    except Exception as e:
        print(f'⚠ scope_accuracy 生成失敗（表示のみ・他の集計は続行）: {e}')

    # ── 実際に出した買い目（朝の版）の実績（2026-11-24）──────────────────────
    try:
        sb = calc_shown_bets(conn)
        if sb:
            stats['shown_bets'] = sb
    except Exception as e:
        print(f'⚠ shown_bets 生成失敗（表示のみ・他の集計は続行）: {e}')

    # ── 成績ページの見出し4区分（2026-12-16 ユーザー指示）───────────────────
    try:
        board = calc_scoreboard(conn)
        if board:
            stats['scoreboard'] = board
    except Exception as e:
        print(f'⚠ scoreboard 生成失敗（表示のみ・他の集計は続行）: {e}')

    # ── AI vs 市場 乖離分析 ──────────────────────────────────────────────
    # 🔴 **stats.json には出さない**（＝画面に出さない）。
    #    唯一の表示先だった「人気×AI順位 実績マトリクス」は
    #    「成績表の良いセルだけ買う」という読み方を3度招いて3度否定された
    #    （2026-07-28 / 08-15② / 08-31）。測定としては価値があるので
    #    週次蓄積（divergence_weekly.json → rank_matrix_filter が読む）は続ける。
    div = calc_divergence_analysis(conn)

    # ── オッズ変動 × 結果 分析 ───────────────────────────────────────────
    odds_mv = calc_odds_movement_analysis(conn)
    if odds_mv:
        stats['odds_movement'] = odds_mv

    # 週次蓄積
    _save_divergence_weekly(div, odds_mv, base_dir)

    # ── 予想表に重ねる用の「馬ごとの着順・配当」 ─────────────────────────
    # stats.json とは別ファイル。失敗しても stats 生成自体は止めない。
    try:
        save_race_results(base_dir)
    except Exception as e:
        print(f'⚠ race_results.json 生成失敗（表示のみ）: {e}')

    stats['generated_at'] = datetime.now().strftime('%Y-%m-%d %H:%M')
    conn.close()

    out_path = os.path.join(base_dir, 'data', 'stats.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    sa = stats.get('scope_accuracy') or {}
    print(f'✅ stats.json 生成: {out_path}  '
          f'(的中実績 {sa.get("races", 0)}レース / 実ベット {len(bets)}件)')


if __name__ == '__main__':
    generate_stats(ROOT)
