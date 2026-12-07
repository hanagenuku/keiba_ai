# -*- coding: utf-8 -*-
"""`race_predictions.solo_rank` が本番と同じ値で保存されること（2026-12-07 追加）。

🔴 なぜこのテストが要るか: `solo_rank`（アプリの「AI単」列）はどこにも保存されておらず、
   市場との乖離を**本番の値で**測れない状態が続いていた
   （`hitrate/EXPLORE_gap_followup.md` §3）。列を足したので、
   **保存値が `app_json._build_solo_ranks` と1頭も食い違わない**ことを固定する。
   式を2か所に書き写すと `conf` の再現で2度測定不能になったのと同じ事故になる。

North Star #6 に従い、DB は実際の sqlite3 ファイル・実際の `save_race_predictions` で書く。
"""
import os
import sqlite3
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.betting.app_json import _build_solo_ranks  # noqa: E402
from src.utils.db import init_db, save_race_predictions  # noqa: E402


def _race():
    return {'id': '20261207_05_11', 'date': '2026-12-07',
            'racecourse': '中山', 'race_num': 11}


def _field():
    """本番の `calc_all` が返す形（`num` と `ability_margin` を持つ）。"""
    return [
        {'num': 1, 'name': 'アルファ', 'ability_margin': 0.10, 'rl_rank': 3,
         'popularity': 2, 'win_odds': 4.1, 'win_prob': 0.20, 'cal_prob': 0.21,
         'top3_prob': 0.52},
        {'num': 2, 'name': 'ブラボー', 'ability_margin': 0.90, 'rl_rank': 1,
         'popularity': 1, 'win_odds': 2.3, 'win_prob': 0.38, 'cal_prob': 0.37,
         'top3_prob': 0.71},
        {'num': 3, 'name': 'チャーリー', 'ability_margin': 0.50, 'rl_rank': 2,
         'popularity': 4, 'win_odds': 9.8, 'win_prob': 0.11, 'cal_prob': 0.12,
         'top3_prob': 0.33},
    ]


def _saved(tmp_path, race, field):
    db = str(tmp_path / 'keiba.db')
    init_db(db_path=db)
    save_race_predictions(race, field, db_path=db)
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    rows = {r['horse_num']: r for r in con.execute(
        'SELECT horse_num, rl_rank, solo_rank FROM race_predictions')}
    con.close()
    return rows


def test_solo_rank_matches_app_json(tmp_path):
    """保存値が `_build_solo_ranks` と完全一致すること（別経路の突合）。"""
    field = _field()
    expect = _build_solo_ranks(field)
    assert expect == {2: 1, 3: 2, 1: 3}, '前提が崩れた（ability_margin 降順）'
    rows = _saved(tmp_path, _race(), field)
    assert len(rows) == 3
    for num, rank in expect.items():
        assert rows[num]['solo_rank'] == rank, (
            f'馬番{num}: 保存 {rows[num]["solo_rank"]} / app_json {rank}')


def test_rl_rank_is_untouched(tmp_path):
    """🔴 `solo_rank` を足しても `rl_rank` は1頭も変わらないこと。"""
    field = _field()
    rows = _saved(tmp_path, _race(), field)
    for h in field:
        assert rows[h['num']]['rl_rank'] == h['rl_rank']


def test_null_when_ability_margin_missing(tmp_path):
    """1頭でも `ability_margin` が無ければ全頭 NULL（別基準の順位を混ぜない）。"""
    field = _field()
    del field[1]['ability_margin']
    assert _build_solo_ranks(field) == {}
    rows = _saved(tmp_path, _race(), field)
    assert all(r['solo_rank'] is None for r in rows.values())


def test_null_when_num_key_absent(tmp_path):
    """🔴 `horse_num` しか持たない呼び方では NULL のまま通す（黙って別の値を書かない）。

    CLAUDE.md §3「学習と本番の推論でキーが違う」。`_build_solo_ranks` は `num` を
    必須にするので、`horse_num` だけの行で例外を投げたり 0 を書いたりしないこと。
    """
    field = [{'horse_num': 1, 'name': 'アルファ', 'ability_margin': 0.1, 'rl_rank': 2},
             {'horse_num': 2, 'name': 'ブラボー', 'ability_margin': 0.9, 'rl_rank': 1}]
    rows = _saved(tmp_path, _race(), field)
    assert len(rows) == 2
    assert all(r['solo_rank'] is None for r in rows.values())


def test_existing_db_gets_the_column(tmp_path):
    """列が無い既存DBでも `init_db` の ALTER TABLE で追加されること。"""
    db = str(tmp_path / 'old.db')
    con = sqlite3.connect(db)
    con.execute("""CREATE TABLE race_predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT, date TEXT, race_id TEXT,
        racecourse TEXT, race_num INTEGER, horse_num INTEGER, horse_name TEXT,
        popularity INTEGER, tansho_odds REAL, rl_rank INTEGER, win_prob REAL,
        cal_prob REAL, fuku_prob REAL, actual_place INTEGER, prediction_gap INTEGER,
        created_at TEXT)""")
    con.commit()
    con.close()
    init_db(db_path=db)
    con = sqlite3.connect(db)
    cols = [r[1] for r in con.execute('PRAGMA table_info(race_predictions)')]
    con.close()
    assert 'solo_rank' in cols, f'solo_rank が追加されていない: {cols}'
