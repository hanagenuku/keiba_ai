"""成績ページの累計の起点（`scope.STATS_EPOCH`）。2026-12-31 ユーザー指示。

ユーザー:「今回から新年度になるので、累計は一旦クリアにして、1から記録してください」

ここで固定すること:
1. 起点より前の開催日は累計に入らない（①②③とも）
2. **行は消えていない**。起点を下げれば同じコードで前の期間が出る
3. 起点以降の開催日がまだ無いときは「集計失敗」ではなく **pending**
   （画面が黙ってカードを消さないように、起点だけ入れた印を返す）
4. 🔴 **AI研究側の測定にはかけない**（`calc_divergence_analysis` /
   `calc_odds_movement_analysis` / `calc_model_kpi`）。あちらは AUC・log-loss・
   乖離の測定で、数日分に切ると何も測れない（North Star #1・#7）

🔴 North Star #6: fixture は本番と同じ型・同じ形式で作る（`init_db` のスキーマ、
   `save_dividends_db` で払戻、`conf` は `race_predictions.fuku_prob` から復元）。
"""
import ast
import os
import sqlite3
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from scripts.generate_stats import calc_scoreboard, _stats_epoch  # noqa: E402
from src.product import scope                                     # noqa: E402
from src.utils.db import init_db, save_dividends_db                # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), '..')

OLD = '2026-12-27'      # クリア前の開催日
NEW = '2027-01-04'      # 新年度の最初の開催日
EPOCH = '2027-01-01'


def _add_race(conn, date, rid, venue, num, conf, finish=(1, 2, 3)):
    """1レースぶん。本番と同じ経路で conf が復元されるように入れる。"""
    conn.execute(
        'INSERT INTO shadow_bets (date, race_id, racecourse, race_num, race_class,'
        ' rl1_num, rl1_name, rl2_num, rl3_num, winner_num, second_num, third_num)'
        ' VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
        (date, rid, venue, num, '3勝', 1, 'アクシバ', 2, 3,
         finish[0], finish[1], finish[2]))
    # conf は `race_predictions.fuku_prob`（rl_rank=1 の行）から復元される
    for n, rank in ((1, 1), (2, 2), (3, 3)):
        conn.execute(
            'INSERT INTO race_predictions (race_id, date, racecourse, race_num,'
            ' horse_num, horse_name, rl_rank, win_prob, fuku_prob)'
            ' VALUES (?,?,?,?,?,?,?,?,?)',
            (rid, date, venue, num, n, f'ウマ{n}', rank, 0.3,
             (conf / 100.0) if rank == 1 else 0.2))
    # 🔴 `save_dividends_db` は自分で別の接続を開くので、ここで必ず commit する。
    #    書きかけのトランザクションを抱えたままだと WAL でロックされる
    #    （test_scoreboard.py の `_add_race` と同じ理由）。
    conn.commit()


def _pay(db_path, rid, date):
    """払戻を本番と同じ経路で入れる（`save_dividends_db` は parse_dividends の
    出力を受け取り、`_dividend_rows` で組番に正規化する）。"""
    divs = {
        'tansho':     [{'nums': [1], 'payout': 200}],
        'fukusho':    [{'nums': [1], 'payout': 110},
                       {'nums': [2], 'payout': 120},
                       {'nums': [3], 'payout': 130}],
        'umaren':     [{'nums': [1, 2], 'payout': 500}],
        'wide':       [{'nums': [1, 2], 'payout': 300}],
        'sanrenpuku': [{'nums': [1, 2, 3], 'payout': 900}],
    }
    save_dividends_db([{'race_id': rid, 'date': date, 'dividends': divs}],
                      db_path=db_path)


def _bets(conn, date, rid, venue, num, hit=1):
    """記事の2コースで実際に出した買い目（③④はこれで数える）。"""
    for snap, bt, combo in (('article_steady', 'tansho', '1'),
                            ('article_aggr', 'umaren', '1-2')):
        conn.execute(
            'INSERT INTO displayed_bets (date, race_id, racecourse, race_num,'
            ' snapshot, bet_type, combo, amount, is_hit, payout)'
            ' VALUES (?,?,?,?,?,?,?,?,?,?)',
            (date, rid, venue, num, snap, bt, combo, 100, hit,
             200 if hit else 0))
    conn.commit()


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


# ── 1. 起点より前の開催日は累計に入らない ──────────────────────────

def test_days_before_the_epoch_are_not_counted(conn, db_path, monkeypatch):
    monkeypatch.setattr(scope, 'STATS_EPOCH', EPOCH)
    _add_race(conn, OLD, '20261227_06_11', '中山', 11, 70)
    _pay(db_path, '20261227_06_11', OLD)
    _add_race(conn, NEW, '20270104_06_11', '中山', 11, 70)
    _pay(db_path, '20270104_06_11', NEW)

    bd = calc_scoreboard(conn)
    assert bd['period']['from'] == NEW, (
        f'起点より前の {OLD} が累計に入っている: {bd["period"]}')
    assert bd['days'] == 1
    assert bd['rec_by_bet']['cum']['races'] == 1, (
        '累計のレース数に起点より前が混ざっている')


def test_the_rows_are_still_there_if_the_epoch_is_lowered(conn, db_path, monkeypatch):
    """🔴 データは消していない。起点を下げれば同じコードで前の期間が出る。"""
    _add_race(conn, OLD, '20261227_06_11', '中山', 11, 70)
    _pay(db_path, '20261227_06_11', OLD)
    _add_race(conn, NEW, '20270104_06_11', '中山', 11, 70)
    _pay(db_path, '20270104_06_11', NEW)

    monkeypatch.setattr(scope, 'STATS_EPOCH', EPOCH)
    assert calc_scoreboard(conn)['rec_by_bet']['cum']['races'] == 1

    monkeypatch.setattr(scope, 'STATS_EPOCH', '2000-01-01')
    assert calc_scoreboard(conn)['rec_by_bet']['cum']['races'] == 2, (
        '起点を下げても前の期間が出てこない＝行が消えている')


def test_the_real_bets_also_respect_the_epoch(conn, db_path, monkeypatch):
    """③（記事レース＝実際に出した買い目）にも起点がかかる。"""
    monkeypatch.setattr(scope, 'STATS_EPOCH', EPOCH)
    for d, rid in ((OLD, '20261227_06_11'), (NEW, '20270104_06_11')):
        _add_race(conn, d, rid, '中山', 11, 70)
        _pay(db_path, rid, d)
        _bets(conn, d, rid, '中山', 11)

    bd = calc_scoreboard(conn)
    assert bd['article_is_real_bets'] is True
    assert bd['article_by_bet']['cum']['races'] == 1, (
        '実際に出した買い目の累計に起点より前が混ざっている: '
        f'{bd["article_by_bet"]["cum"]}')


# ── 2. 起点以降がまだ無いときは「失敗」ではなく pending ────────────

def test_before_the_first_day_it_is_pending_not_a_failure(conn, db_path, monkeypatch):
    """クリア直後（1/4 より前）は 0 行になる。カードを黙って消さない。"""
    monkeypatch.setattr(scope, 'STATS_EPOCH', EPOCH)
    _add_race(conn, OLD, '20261227_06_11', '中山', 11, 70)
    _pay(db_path, '20261227_06_11', OLD)

    bd = calc_scoreboard(conn)
    assert bd is not None, '起点以降が無いだけで None にしない（原因が画面に出ない）'
    assert bd.get('pending') is True
    assert bd.get('epoch') == EPOCH
    # `today` を入れないので表そのものは出ない（index.html は bd.today で分岐する）
    assert 'today' not in bd


def test_the_epoch_is_carried_to_the_screen(conn, db_path, monkeypatch):
    monkeypatch.setattr(scope, 'STATS_EPOCH', EPOCH)
    _add_race(conn, NEW, '20270104_06_11', '中山', 11, 70)
    _pay(db_path, '20270104_06_11', NEW)
    assert calc_scoreboard(conn)['epoch'] == EPOCH, (
        '累計の起点が stats.json に出ていないと、画面が「全期間」に見える')


def test_without_the_product_layer_it_counts_everything(conn, db_path, monkeypatch):
    """`scope.STATS_EPOCH` が無い環境ではクリア前と同じ挙動に落ちる。"""
    monkeypatch.delattr(scope, 'STATS_EPOCH', raising=False)
    assert _stats_epoch() is None
    _add_race(conn, OLD, '20261227_06_11', '中山', 11, 70)
    _pay(db_path, '20261227_06_11', OLD)
    assert calc_scoreboard(conn)['rec_by_bet']['cum']['races'] == 1


# ── 3. 🔴 AI研究側の測定には絶対にかけない ─────────────────────────

RESEARCH = ('calc_divergence_analysis', 'calc_odds_movement_analysis',
            'calc_model_kpi')


@pytest.mark.parametrize('fn', RESEARCH)
def test_the_research_analyses_are_not_clipped(fn):
    """AUC・log-loss・乖離の測定を累計の起点で切らない。

    切ると数日分しか残らず何も測れなくなる（North Star #1「AI研究と商品研究を
    混ぜない」・#7「小さいNの好成績を信じない」）。ユーザーが言った「累計を
    クリア」は**商品の成績**のことで、研究の測定期間のことではない。
    """
    src = open(os.path.join(ROOT, 'scripts', 'generate_stats.py'),
               encoding='utf-8').read()
    tree = ast.parse(src)
    node = next(n for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.name == fn)
    called = {c.func.id for c in ast.walk(node)
              if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)}
    assert '_stats_epoch' not in called, (
        f'{fn} が累計の起点で期間を切っている（研究の測定が壊れる）')
    assert 'STATS_EPOCH' not in ast.dump(node), (
        f'{fn} が STATS_EPOCH を参照している')


# ── 4. 3つの集計すべてが pending を返す（カードが黙って消えない）─────────

def test_all_three_settlement_views_report_pending(conn, db_path, monkeypatch):
    """🔴 `calc_scoreboard` だけ直して満足しない。

    事故: 2026-12-31 の1回目は `calc_scoreboard` にしか pending を入れず、
    `scope_accuracy` は**キーごと消え**（画面は「データ蓄積中・土日結果取得後に
    表示されます」という嘘の理由を出した。結果取得は走っている）、
    `shown_bets` は else が無いので**カードごと消えた**。
    """
    from scripts.generate_stats import calc_scope_accuracy, calc_shown_bets
    monkeypatch.setattr(scope, 'STATS_EPOCH', EPOCH)
    _add_race(conn, OLD, '20261227_06_11', '中山', 11, 70)
    _pay(db_path, '20261227_06_11', OLD)
    _bets(conn, OLD, '20261227_06_11', '中山', 11)

    for name, fn in (('scoreboard', calc_scoreboard),
                     ('scope_accuracy', calc_scope_accuracy),
                     ('shown_bets', calc_shown_bets)):
        got = fn(conn)
        assert got is not None, f'{name} が None（画面が理由を出せない）'
        assert got.get('pending') is True, f'{name} に pending が無い: {got}'
        assert got.get('epoch') == EPOCH, f'{name} に起点が無い: {got}'


def test_unevaluable_rows_are_not_called_pending(conn, db_path, monkeypatch):
    """⚠ 「行はあるが評価不能」を累計クリアのせいにしない。

    `not usable`（軸なし・conf 復元不能）は起点と無関係に通る。そこで pending を
    返すと「累計をクリアしたので空です」という**嘘の理由**が画面に出る。
    """
    from scripts.generate_stats import calc_scope_accuracy
    monkeypatch.setattr(scope, 'STATS_EPOCH', EPOCH)
    # 起点より後だが rl1_num も race_predictions も無い＝評価不能
    conn.execute(
        'INSERT INTO shadow_bets (date, race_id, racecourse, race_num, rl1_num)'
        " VALUES (?,?,?,?,NULL)", (NEW, '20270104_06_09', '中山', 9))
    conn.commit()

    for fn in (calc_scope_accuracy, calc_scoreboard):
        got = fn(conn)
        assert got is None or not got.get('pending'), (
            f'{fn.__name__} が評価不能を累計クリアのせいにしている: {got}')
