"""ゆがみレーダー。学習と当日で条件が一致すること・未来を見ないこと・印と買い目を変えないこと。"""
import copy
import json
import os
import sqlite3

import numpy as np
import pandas as pd
import pytest

from src.features import yugami as Y


@pytest.fixture
def hist_path(tmp_path):
    """実際の sqlite に、2025-01〜2026-02 の週1開催・1日3レースを入れる。"""
    p = str(tmp_path / 'history.db')
    c = sqlite3.connect(p)
    c.execute('CREATE TABLE race_history (race_id TEXT, race_class TEXT)')
    c.execute('CREATE TABLE horse_history (' + ','.join(Y.COLS[:-1]) + ')')
    rng = np.random.default_rng(0)
    pool = [f'ウマ{i:03d}' for i in range(120)]
    for d in pd.date_range('2025-01-04', '2026-02-28', freq='7D'):
        rng.shuffle(pool)
        for r in range(3):
            rid = f'{d:%Y%m%d}_05_{r + 1:02d}'
            c.execute('INSERT INTO race_history VALUES (?,?)', (rid, ['未勝利', '1勝', 'OP'][r]))
            o = rng.permutation(12)
            for i in range(12):
                pl = int(o[i]) + 1
                c.execute('INSERT INTO horse_history VALUES (' + ','.join('?' * (len(Y.COLS) - 1)) + ')',
                          (rid, f'{d:%Y-%m-%d}', ['東京', '中山', '小倉'][r], int(rng.choice([1200, 1600, 2000])),
                           str(rng.choice(['芝', 'ダート'])) if i == 0 else None, i + 1, pool[r * 12 + i],
                           f'騎手 {rng.integers(9)}', 55. + rng.integers(4), '牡', 3, f'{rng.integers(1, 13)}-3',
                           pl, pl * .2, pl, int(rng.permutation(12)[0]) + 1, 200 if pl <= 3 else 0))
            c.execute('UPDATE horse_history SET surface=(SELECT surface FROM horse_history WHERE race_id=? AND horse_num=1),'
                      'distance=(SELECT distance FROM horse_history WHERE race_id=? AND horse_num=1) WHERE race_id=?', (rid,) * 3)
    c.commit()
    c.close()
    return p


def _card(hist, rid):
    """本番の出馬表と同じキー（num / post_position / id / YYYYMMDD / class）。"""
    g = hist[hist.race_id == rid]
    a = g.iloc[0]
    return {'id': rid, 'date': a.date.replace('-', ''), 'racecourse': a.racecourse, 'distance': int(a.distance),
            'surface': a.surface, 'class': {'1勝': '1勝クラス', 'OP': 'オープン'}.get(a.race_class, a.race_class),
            'horses': [{'num': int(h.horse_num), 'post_position': int(h.horse_num), 'name': h.horse_name,
                        'jockey': h.jockey.replace(' ', '\u3000'), 'weight_load': h.weight_load, 'sex': h.sex, 'age': h.age}
                       for h in g.itertuples()]}


def test_same_tags_on_the_day_as_in_the_table(hist_path):
    hist = Y.load_history(hist_path)
    x = Y.tag_frame(hist)
    lab = dict(zip(zip(x.race_id, x.horse_num), Y.horse_labels(x)))
    rids = [r for r in hist.race_id.unique() if r.startswith('20260228')]
    got = Y.tag_races([_card(hist, r) for r in rids], hist)
    assert len(got) == 36 and any(got.values())
    assert got == {k: lab[k] for k in got}


def test_result_of_the_race_does_not_change_its_own_tags(hist_path):
    hist = Y.load_history(hist_path)
    last = hist.date == hist.date.max()
    h2 = hist.copy()
    h2.loc[last, 'place'] = 13 - h2.loc[last, 'place']
    h2.loc[last, ['corner_all', 'agari_rank', 'time_diff_sec', 'fukusho_payout', 'popularity']] = ['1-1', 1, 9.9, 9999, 1]
    assert Y.horse_labels(Y.tag_frame(hist)) == Y.horse_labels(Y.tag_frame(h2))


def test_month_list_uses_only_the_past_and_is_never_rewritten(hist_path, tmp_path, monkeypatch):
    monkeypatch.setattr(Y, 'MIN_N', 60)
    hist = Y.load_history(hist_path)
    a = Y.build_month(Y._prepare(Y.tag_frame(hist[hist.date < '2026-02-01'])), '2026-02')
    b = Y.build_month(Y._prepare(Y.tag_frame(hist)), '2026-02')
    assert a['rows'] == b['rows'] and a['up'] and a['down']
    (tmp_path / 'data').mkdir()
    first = copy.deepcopy(Y.update_log(str(tmp_path), hist_path, '2026-02')['months']['2026-02'])
    assert first['score']['up']['n'] > 0
    c = sqlite3.connect(hist_path)
    c.execute("UPDATE horse_history SET fukusho_payout=900 WHERE place=1")
    c.commit()
    c.close()
    again = Y.update_log(str(tmp_path), hist_path, '2026-02')['months']['2026-02']
    assert again['up'] == first['up'] and again['down'] == first['down']


def test_attach_only_adds_yugami(hist_path, tmp_path, monkeypatch):
    monkeypatch.setattr(Y, 'MIN_N', 60)
    (tmp_path / 'data').mkdir()
    hist = Y.load_history(hist_path)
    cards = [_card(hist, r) for r in hist.race_id.unique() if r.startswith('20260228')]
    app = {'races': {'東京': [{'race_id': c['id'], 'conf': 70, 'gumbel_bets': [{'nums': [1, 2]}],
                             'horses': [{'n': h['num'], 'name': h['name'], 'pop': h['num'], 'rl_rank': h['num'], 'mark': ''}
                                        for h in c['horses']]} for c in cards]}}
    before = copy.deepcopy(app)
    assert Y.attach_to_app(app, cards, str(tmp_path), hist_path) > 0
    y = app.pop('yugami')
    rows = [z for r in app['races']['東京'] for z in r.pop('yugami')['horses']]
    assert app == before and y['note'] and y['month'] == '2026-02'
    assert all(Y.POP_LO <= z['n'] <= Y.POP_HI and z['side'] in ('up', 'down') and z['why'] for z in rows)
    json.dumps(y)


def _hs(odds):
    return [{'n': i + 1, 'name': f'馬{i + 1}', 'pop': i + 1, 'odds': o, 'rl_rank': i + 1} for i, o in enumerate(odds)]


def test_watch_rules():
    odds = [2.0, 5.0, 6.0, 9.0, 10.0, 20.0, 30.0, 50.0, 60.0]
    lab = {n: ('良い',) if n in (3, 5, 9) else ('悪い',) for n in range(1, 10)}
    t = ({'良い': 1., '悪い': -1.}, {'悪い': -2., '良い': 1.}, -1.5)
    ab = {n: n for n in range(1, 10)}
    z = Y.watch_race(_hs(odds), lab, t, ab)
    assert z['fav'] == {'n': 1, 'name': '馬1', 'why': ['悪い'], 'honmei': True}
    assert [(p['low'], p['high']) for p in z['pairs']] == [(2, 3), (4, 5)]     # 9番人気は使わない
    assert Y.watch_race(_hs(odds), lab, t, {**ab, 5: 6})['pairs'] == z['pairs'][:1]      # 能力6位は外す
    assert Y.watch_race(_hs([2., 5., 6.6] + odds[3:]), lab, t, ab)['pairs'] == z['pairs'][1:]   # 1.3倍を超えたら外す
    assert Y.watch_race(_hs(odds[:7]), lab, t, ab) == {'fav': None, 'pairs': []}
    assert Y.watch_race(_hs([0] * 9), lab, t, ab) == {'fav': None, 'pairs': []}   # オッズ未取得


def test_watch_record_keeps_first_version_and_is_scored(hist_path, tmp_path, monkeypatch):
    for k, v in (('MIN_N', 60), ('FAV_MIN_N', 10)):
        monkeypatch.setattr(Y, k, v)
    (tmp_path / 'data').mkdir()
    hist = Y.load_history(hist_path)
    rids = [r for r in hist.race_id.unique() if r.startswith('20260228')]
    cards = [_card(hist, r) for r in rids]
    mk = lambda f: {'races': {'東京': [{'race_id': c['id'], 'horses': [
        {'n': h['num'], 'name': h['name'], 'pop': f(h['num']), 'odds': 1.5 + f(h['num']), 'rl_rank': f(h['num'])} for h in c['horses']]} for c in cards]}}
    b = str(tmp_path)
    Y.attach_to_app(mk(lambda n: n), cards, b, hist_path, skip_ids={rids[2]})
    w = copy.deepcopy(Y.load_log(b)['watch'])
    assert set(w) == set(rids[:2]) and all(z['fav_n'] == 1 for z in w.values())
    Y.attach_to_app(mk(lambda n: 13 - n), cards, b, hist_path, skip_ids={rids[2]})
    assert Y.load_log(b)['watch'] == w
    log = Y.update_log(b, hist_path, '2026-02')
    t = log['watch_total']
    assert t['weak']['n'] + t['other']['n'] == 2 and all('res' in z for z in log['watch'].values())


def test_bets_do_not_read_yugami():
    """測って不合格（yugami/RESULTS.md）。買い目に配線するときは先に新しい事前登録が要る。"""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for f in ('src/product/tickets.py', 'src/product/marks.py', 'src/betting/axis_bets.py', 'src/betting/make_bets.py'):
        assert 'yugami' not in open(os.path.join(root, f), encoding='utf-8').read(), f
