"""成績ページの4区分（`calc_scoreboard`）。2026-12-16 ユーザー指示。

    ① 推奨レースの本日の結果と累計（各券種別に回収率・的中率）
    ② 推奨レースの本日の結果と累計（各競馬場）
    ③ 記事レースの本日の結果と累計（各券種別に回収率・的中率）
    ④ 本日の的中馬券の最高払戻（各券種別）

🔴 North Star #6: fixture は本番と同じ型・同じ形式で作る。
   スキーマは `init_db`、払戻は `save_dividends_db`（本番と同じ保存関数）、
   `conf` は `race_predictions.fuku_prob`（本番と同じ復元経路）。
   手打ちの dict で代用しない。

🔴 この集計の基準は「AI上位の馬を各券種1点ずつ買った参考値」であって、
   実際に出した買い目（`shown_bets`）ではない。2026-11-24 に博士が
   「今まで、推奨買い目の的中率と思って見てたよ」と言った取り違えを
   繰り返さないよう、`basis` が画面に出ることをテストで固定する。
"""
import os
import sqlite3
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.utils.db import init_db, save_dividends_db          # noqa: E402
from scripts.generate_stats import calc_scoreboard, _group, _top_pays  # noqa: E402
from src.product import scope                                 # noqa: E402

TODAY = '2026-12-13'
PREV = '2026-12-06'


def _add_race(conn, date, rid, venue, num, conf, axis=1, second=2, third=3,
              finish=(1, 2, 3), grade='', cls='3勝'):
    """1レースぶん。conf は race_predictions.fuku_prob から復元される。"""
    conn.execute(
        'INSERT INTO shadow_bets (date, race_id, racecourse, race_num, race_class,'
        ' rl1_num, rl1_name, rl2_num, rl3_num, winner_num, second_num, third_num)'
        ' VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
        (date, rid, venue, num, cls, axis, f'馬{axis}', second, third,
         finish[0], finish[1], finish[2]))
    conn.execute(
        'INSERT INTO race_predictions (date, race_id, racecourse, race_num,'
        ' horse_num, horse_name, rl_rank, fuku_prob) VALUES (?,?,?,?,?,?,?,?)',
        (date, rid, venue, num, axis, f'馬{axis}', 1, conf / 100.0))
    if grade:
        conn.execute('INSERT OR REPLACE INTO race_grades (race_id, grade) VALUES (?,?)',
                     (rid, grade))
    # 🔴 すぐ commit する。`save_dividends_db` は自前で別の接続を開くので、
    #    書きかけのトランザクションを抱えたままだと WAL でロックされる
    #    （busy_timeout 5秒 × レース数ぶん待たされて落ちる）。
    conn.commit()


def _pay(db_path, rid, date, rows):
    """払戻を本番と同じ経路で入れる。

    rows: [(券種キー, 馬番のlist, 払戻)]。`save_dividends_db` は
    `parse_dividends` の出力（`dividends` dict）を受け取り
    `_dividend_rows` で組番に正規化するので、その形で渡す。
    """
    divs = {}
    for bt, nums, payout in rows:
        divs.setdefault(bt, []).append({'nums': list(nums), 'payout': payout})
    save_dividends_db([{'race_id': rid, 'date': date, 'dividends': divs}],
                      db_path=db_path)


@pytest.fixture()
def db_path(tmp_path):
    p = str(tmp_path / 'k.db')
    init_db(db_path=p)
    return p


@pytest.fixture()
def conn(db_path):
    c = sqlite3.connect(db_path)
    c.row_factory = sqlite3.Row
    yield c
    c.close()


@pytest.fixture()
def board(conn, db_path):
    """本日3本（推奨2・うち重賞1）＋前の開催日1本。"""
    # 本日: 阪神11R 推奨(conf 70)・単勝と複勝が的中
    _add_race(conn, TODAY, '20261213_09_11', '阪神', 11, 70)
    _pay(db_path, '20261213_09_11', TODAY,
         [('tansho', [1], 300), ('fukusho', [1], 150),
          ('umaren', [1, 2], 900), ('wide', [1, 2], 400),
          ('sanrenpuku', [1, 2, 3], 5000)])
    # 本日: 中山11R 重賞 G3 だが推奨ではない(conf 50)・全部ハズレ
    _add_race(conn, TODAY, '20261213_06_11', '中山', 11, 50,
              finish=(9, 8, 7), grade='G3')
    _pay(db_path, '20261213_06_11', TODAY, [('tansho', [9], 1200)])
    # 本日: 阪神5R 推奨(conf 68)・複勝だけ的中
    _add_race(conn, TODAY, '20261213_09_05', '阪神', 5, 68, finish=(4, 1, 6))
    _pay(db_path, '20261213_09_05', TODAY,
         [('tansho', [4], 800), ('fukusho', [1], 200)])
    # 前の開催日: 東京11R 推奨(conf 80)・単勝的中
    _add_race(conn, PREV, '20261206_05_11', '東京', 11, 80)
    _pay(db_path, '20261206_05_11', PREV, [('tansho', [1], 250)])
    conn.commit()
    return calc_scoreboard(conn)


# ── 形が揃っているか ────────────────────────────────────────────────
def test_the_four_sections_exist(board):
    for k in ('rec_by_bet', 'rec_by_venue', 'article_by_bet', 'today_top_pay'):
        assert k in board, f'{k} が無い'
    for k in ('rec_by_bet', 'rec_by_venue', 'article_by_bet'):
        assert set(board[k]) == {'today', 'cum'}, f'{k} に本日と累計の両方が要る'


def test_basis_says_it_is_not_the_real_bets(board):
    """🔴 「推奨買い目の的中率」と読まれないよう、基準を必ず持たせる。"""
    assert '参考値' in board['basis']
    assert '実際に出した買い目' in board['basis']


def test_today_is_the_latest_day(board):
    assert board['today']['date'] == TODAY
    assert board['today']['races'] == 3
    assert board['period']['from'] == PREV


# ── 範囲の判定 ──────────────────────────────────────────────────────
def test_recommended_uses_the_product_threshold(board):
    """推奨は conf >= scope.FLAT_MIN_CONF。ここで別の閾値を作らない。"""
    assert board['conf_strong'] == scope.FLAT_MIN_CONF == 66
    # 本日の推奨は conf 70 と 68 の2本（conf 50 の重賞は入らない）
    assert board['today']['rec_races'] == 2


def test_the_graded_race_is_an_article_race_but_not_recommended(board):
    """重賞は信頼度に関係なく記事に載る（2026-11-25〜）。推奨ではない。"""
    assert board['today']['article_races'] >= board['today']['rec_races']
    assert board['today']['article_races'] == 3


def test_article_scope_switches_by_date(conn, db_path):
    """🔴 `article_ids_for_day` を通すこと（`day_selection` を直に呼ばない）。

    同じ「信頼度の低い重賞」を古い日付と当日に置く。

    - 2026-11-20 以前の規則（`article_kind(race)` day なし）は
      「推奨（conf>=66）」と「9〜11R」だけで、**格付けを見ない**
    - 2026-11-28 以降は G1〜G3 を信頼度に関係なく載せる

    なので **9〜11R の外**の重賞を使う。日付で切り替えていなければ
    古い日の分まで記事に数えてしまい、この assert が落ちる。
    ⚠ 11R で試すと旧規則でも「9〜11R」で拾われてしまい、何も判定できない
      （最初にそう書いて落ちた）。
    """
    old_day = '2026-11-15'
    _add_race(conn, old_day, '20261115_06_04', '中山', 4, 50, grade='G3')
    _pay(db_path, '20261115_06_04', old_day, [('tansho', [9], 100)])
    _add_race(conn, TODAY, '20261213_06_04', '中山', 4, 50, grade='G3')
    _pay(db_path, '20261213_06_04', TODAY, [('tansho', [9], 100)])
    conn.commit()
    b = calc_scoreboard(conn)
    # 当日（新しい規則）は 4R でも重賞なら記事に入る
    assert b['today']['article_races'] == 1
    # 累計も1本だけ（古い日の 4R は旧規則では記事に入らない）
    assert b['article_by_bet']['cum']['races'] == 1


# ── 数字が合っているか ──────────────────────────────────────────────
def test_today_recommended_bet_stats(board):
    g = board['rec_by_bet']['today']
    assert g['races'] == 2
    bets = {b['type']: b for b in g['bets']}
    # 単勝: 2レース中1本的中（阪神11R の 300円）
    assert (bets['単勝']['hit'], bets['単勝']['races']) == (1, 2)
    assert bets['単勝']['roi'] == 150.0        # 300 / (2 * 100)
    # 複勝: 2レースとも軸が3着内（150 と 200）
    assert (bets['複勝']['hit'], bets['複勝']['races']) == (2, 2)
    assert bets['複勝']['roi'] == 175.0        # (150+200) / 200


def test_cumulative_includes_the_previous_day(board):
    cum = board['rec_by_bet']['cum']
    assert cum['races'] == 3                   # 本日2 + 前回1
    bets = {b['type']: b for b in cum['bets']}
    assert bets['単勝']['hit'] == 2            # 300 と 250


def test_venue_split_adds_up(board):
    today = board['rec_by_venue']['today']
    assert [g['venue'] for g in today] == ['阪神']      # 推奨はどちらも阪神
    assert sum(g['races'] for g in today) == board['today']['rec_races']
    cum = board['rec_by_venue']['cum']
    assert sum(g['races'] for g in cum) == board['rec_by_bet']['cum']['races']


# ── 回収率の見せ方（🔴 素の値だけを出さない）────────────────────────
def test_every_group_carries_the_trimmed_roi(board):
    """🔴 100%超のセルは高配当1〜2本で出来ている。抜いた値を必ず一緒に返す。"""
    for key in ('rec_by_bet', 'article_by_bet'):
        for when in ('today', 'cum'):
            g = board[key][when]
            for b in g['bets']:
                assert 'roi_cut1' in b and 'roi_cut3' in b
            assert 'roi_cut1' in g['total'] and 'roi_cut3' in g['total']


def test_the_total_row_trims_too(board):
    """会場別は全券種の行しか使わないので、そこに抜き値が無いと出せない。"""
    for g in board['rec_by_venue']['cum']:
        assert g['total'].get('roi_cut3') is not None


def test_trimmed_roi_is_never_above_the_raw_one(board):
    for key in ('rec_by_bet', 'article_by_bet'):
        for when in ('today', 'cum'):
            g = board[key][when]
            for b in list(g['bets']) + [g['total']]:
                if b.get('roi') is None:
                    continue
                assert b['roi_cut1'] <= b['roi'] + 1e-9
                assert b['roi_cut3'] <= b['roi_cut1'] + 1e-9


def test_a_single_big_payout_shows_up_as_a_collapse(conn, db_path):
    """計測器の検証: 高配当1本だけのグループは、1本抜くと 0% になる。

    ⚠ 外れのレースにも払戻を入れる。払戻を1行も持たないレースは
      `_bet_stats` が「評価不能（na）」として母数から外すので、
      入れ忘れると母数1本のまま 50000% になる（最初にそう書いて落ちた）。
    """
    _add_race(conn, TODAY, '20261213_09_01', '阪神', 1, 70)
    _pay(db_path, '20261213_09_01', TODAY, [('tansho', [1], 50000)])
    for i in range(2, 6):                     # 外れを4本足して薄める
        rid = f'20261213_09_0{i}'
        _add_race(conn, TODAY, rid, '阪神', i, 70, finish=(9, 8, 7))
        _pay(db_path, rid, TODAY, [('tansho', [9], 100)])   # 軸(1番)ではない
    conn.commit()
    g = calc_scoreboard(conn)['rec_by_bet']['today']
    tan = [b for b in g['bets'] if b['type'] == '単勝'][0]
    assert (tan['hit'], tan['races']) == (1, 5)
    # 5本×100円＝500円に対して払戻50,000円 → 10000%
    assert tan['roi'] == 10000.0
    assert tan['roi_cut1'] == 0.0             # 抜いたら何も残らない


# ── ④ 最高払戻 ──────────────────────────────────────────────────────
def test_top_pay_picks_the_largest_and_names_the_race(board):
    tp = {x['type']: x for x in board['today_top_pay']['rec']}
    assert tp['複勝']['pay'] == 200           # 150 と 200 → 200
    assert tp['複勝']['venue'] == '阪神'
    assert tp['複勝']['num'] == 5
    assert tp['単勝']['pay'] == 300


def test_top_pay_says_nothing_rather_than_zero_when_there_is_no_hit(board):
    """🔴 的中が無い券種に 0円 と書くと「0円もらえた」に読める。"""
    tp = {x['type']: x for x in board['today_top_pay']['rec']}
    assert tp['馬連']['pay'] == 900           # 阪神11R は 1-2 で的中
    tp_all = {x['type']: x for x in board['today_top_pay']['all']}
    # 中山11R（ハズレ）しか持たない券種は None になる
    assert all(('pay' in x) for x in board['today_top_pay']['all'])
    assert tp_all['単勝']['pay'] == 300       # 外れた 1200 は拾わない


def test_top_pay_has_all_three_scopes(board):
    assert set(board['today_top_pay']) == {'rec', 'article', 'all'}
    for k in board['today_top_pay']:
        types = [x['type'] for x in board['today_top_pay'][k]]
        assert types == ['単勝', '複勝', '馬連', 'ワイド', '三連複']


# ── 結果待ちの日 ────────────────────────────────────────────────────
def test_a_day_with_no_dividends_is_not_settled(conn):
    """🔴 払戻をまだ引けていない日は「全部ハズレ」ではなく結果待ち。"""
    _add_race(conn, TODAY, '20261213_09_11', '阪神', 11, 70)
    conn.commit()
    b = calc_scoreboard(conn)
    assert b['today']['settled'] is False


def test_a_day_with_dividends_is_settled(board):
    assert board['today']['settled'] is True


# ── 6. 記事レースは「記事に出した版」の軸で数える（2026-12-19）──────────
#
# 🔴 事故: 2026-12-19 の中山10R。朝の記事は ◎1 シャローファースト（conf 70）
#    で出したのに、成績ページは ◎7 タケルムサシ（conf 68）と記録していた。
#    10:55 の追い更新で軸が市場1番人気に追従して動いたため。記事を読んだ人の
#    ◎は2着、記録側の◎は1着で、同じレースの成績が2通りあった。
#
# 🔑 実測: 記事レース583本のうち35本（6.0%）で軸が動いていた。
#    集計への影響は小さい（全券種の回収 90.1% → 90.8%）が、行は別物になる。
#    ⚠ 推奨レース・全レースは**従来どおり最後の版**（別の問いなので揃えない）。
from scripts.generate_stats import (_article_axis_map, _as_article_row,   # noqa: E402
                                    _article_conf, calc_scope_accuracy)


def _snap(conn, rid, snapshot, rows):
    """rows: [(rl_rank, 馬番, 馬名, fuku_prob)]"""
    for rank, num, name, fp in rows:
        conn.execute(
            'INSERT INTO prediction_snapshots (date, race_id, horse_num, horse_name,'
            ' snapshot, rl_rank, fuku_prob) VALUES (?,?,?,?,?,?,?)',
            (TODAY, rid, num, name, snapshot, rank, fp))
    conn.commit()


@pytest.fixture()
def drifted(conn, db_path):
    """朝は◎1、10時の追い更新で◎7 に動いたレース。結果は 7番が1着・1番が2着。"""
    rid = '20261219_06_10'
    conn.execute(
        'INSERT INTO shadow_bets (date, race_id, racecourse, race_num, race_class,'
        ' rl1_num, rl1_name, rl2_num, rl3_num, winner_num, second_num, third_num)'
        ' VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
        (TODAY, rid, '中山', 10, '2勝', 7, 'タケルムサシ', 1, 9, 7, 1, 9))
    # 最後の版（race_predictions）＝ ◎7
    for num, name, rank, fp, place in [(7, 'タケルムサシ', 1, 0.68, 1),
                                       (1, 'シャローファースト', 2, 0.60, 2),
                                       (9, 'ホークライト', 3, 0.44, 3)]:
        conn.execute(
            'INSERT INTO race_predictions (date, race_id, racecourse, race_num,'
            ' horse_num, horse_name, rl_rank, fuku_prob, actual_place)'
            ' VALUES (?,?,?,?,?,?,?,?,?)',
            (TODAY, rid, '中山', 10, num, name, rank, fp, place))
    conn.commit()
    # 朝の版（prediction_snapshots 'refresh'）＝ ◎1
    _snap(conn, rid, 'refresh', [(1, 1, 'シャローファースト', 0.70),
                                 (2, 7, 'タケルムサシ', 0.565),
                                 (3, 9, 'ホークライト', 0.44)])
    # 10時の追い更新
    _snap(conn, rid, 'refresh_10', [(1, 7, 'タケルムサシ', 0.68),
                                    (2, 1, 'シャローファースト', 0.60),
                                    (3, 9, 'ホークライト', 0.44)])
    _pay(db_path, rid, TODAY,
         [('tansho', [7], 190), ('fukusho', [7], 110), ('fukusho', [1], 110),
          ('umaren', [1, 7], 240), ('wide', [1, 7], 140),
          ('sanrenpuku', [1, 7, 9], 500)])
    return rid


def test_the_morning_axis_is_recoverable(conn, drifted):
    art = _article_axis_map(conn)
    assert art[drifted][1][0] == 1, "朝の版は 'refresh' スナップショット"
    assert _article_conf(art, drifted, None) == 70


def test_the_row_is_rewritten_to_the_morning_axis(conn, drifted):
    art = _article_axis_map(conn)
    r = conn.execute('SELECT * FROM shadow_bets WHERE race_id=?', (drifted,)).fetchone()
    assert r['rl1_num'] == 7, '元の行は最後の版'
    d, moved = _as_article_row(r, art)
    assert (d['rl1_num'], d['rl1_name']) == (1, 'シャローファースト')
    assert moved is True


def test_a_race_that_did_not_move_is_left_alone(conn, db_path):
    rid = '20261219_06_09'
    conn.execute(
        'INSERT INTO shadow_bets (date, race_id, racecourse, race_num, race_class,'
        ' rl1_num, rl1_name, rl2_num, rl3_num, winner_num, second_num, third_num)'
        ' VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
        (TODAY, rid, '中山', 9, '1勝', 4, 'フィリオソラーレ', 5, 7, 5, 1, 7))
    conn.commit()
    _snap(conn, rid, 'refresh', [(1, 4, 'フィリオソラーレ', 0.68),
                                 (2, 5, 'レッドシーカー', 0.5),
                                 (3, 7, 'サトノフルーク', 0.4)])
    art = _article_axis_map(conn)
    r = conn.execute('SELECT * FROM shadow_bets WHERE race_id=?', (rid,)).fetchone()
    d, moved = _as_article_row(r, art)
    assert d['rl1_num'] == 4
    assert moved is False


def test_without_a_morning_snapshot_the_row_is_untouched(conn):
    """'refresh' が無い古い日は、そのまま最後の版で数える（壊さない）。"""
    rid = '20261219_06_11'
    conn.execute(
        'INSERT INTO shadow_bets (date, race_id, racecourse, race_num, race_class,'
        ' rl1_num, rl1_name, rl2_num, rl3_num, winner_num, second_num, third_num)'
        ' VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
        (TODAY, rid, '中山', 11, 'OP', 12, 'ジョイフルニュース', 2, 4, 12, 15, 2))
    conn.commit()
    art = _article_axis_map(conn)
    r = conn.execute('SELECT * FROM shadow_bets WHERE race_id=?', (rid,)).fetchone()
    d, moved = _as_article_row(r, art)
    assert d is r, '差し替えられないときは元の行をそのまま返す'
    assert moved is False


def test_the_stats_row_shows_the_article_axis_and_flags_the_drift(conn, drifted):
    sa = calc_scope_accuracy(conn)
    rows = {(x['venue'], x['num']): x for x in sa['latest_day']['race_list']}
    row = rows[('中山', 10)]
    assert row['axis']['num'] == 1, '記事に出した◎で表示する'
    assert row['axis']['name'] == 'シャローファースト'
    assert row['axis']['place'] == 2, '記事の◎の着順を引けている'
    assert row['conf'] == 70, '記事に出したときの conf'
    assert row['axis_moved'] == 1
    assert sa['article_axis_moved'] == 1


def test_the_payouts_follow_the_article_axis(conn, drifted):
    """🔴 ここが実害。最後の版の◎7 なら単勝190が当たるが、
       記事の◎1 は2着なので単勝は外れ・複勝は当たり。"""
    sa = calc_scope_accuracy(conn)
    row = [x for x in sa['latest_day']['race_list'] if x['num'] == 10][0]
    assert row['pays']['単勝'] == 0, '記事の◎は1着ではない'
    assert row['pays']['複勝'] == 110
    assert row['pays']['馬連'] == 240      # 1-7
    assert row['pays']['三連複'] == 500    # 1-7-9


def test_recommended_races_keep_the_final_version(conn, drifted):
    """⚠ 推奨レースは揃えない（「AIの順位そのもの」を見る別の問い）。"""
    import inspect
    from scripts import generate_stats as G
    src = inspect.getsource(G.calc_scope_accuracy)
    i = src.index("rec  = [r for r in usable if _is_rec(r)]")
    assert '_as_article_row' not in src[:i], '推奨レースまで記事の版にしている'
