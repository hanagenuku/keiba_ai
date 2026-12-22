"""`xpool/eval_xpool.py` の、データが無くても確かめられる部分。

🔴 盤は 2026-12-13 から溜まる。確認期の判定は測れないが、
   **組のキー表記の一致**と**控除率の使い分け**は今のうちに固定しておく。
   ここが黙ってずれると「1件も一致しない」か「別の券種の控除率で割る」になり、
   測定の結果が出てから気づくことになる。
"""
import importlib.util
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.betting import fair_price as fp                               # noqa: E402
from src.scraper import pool_odds as po                               # noqa: E402

_spec = importlib.util.spec_from_file_location(
    'eval_xpool', os.path.join(ROOT, 'xpool', 'eval_xpool.py'))
EV = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(EV)


# 16頭の単勝盤（`odds_snapshots` の実在の盤・20260627_02_04）
BOARD = {1: 12.3, 2: 7.8, 3: 112.3, 4: 12.7, 5: 6.3, 6: 102.8, 7: 22.8, 8: 7.5,
         9: 53.0, 10: 30.7, 11: 3.4, 12: 17.2, 13: 58.8, 14: 9.1, 15: 16.8,
         16: 46.8}


def race(bt, combos, pay=None):
    return {'id': 'R', 'cap': '2026-12-13 09:45:00', 'bt': bt, 'tan': BOARD,
            'combos': combos, 'pay': pay or {}, 'mtp': 3.0, 'n_horses': 16,
            'date': '20261213', 'tan_book': sum(1 / o for o in BOARD.values())}


def fair_board(bt, mult=1.0, side_gap=0.0):
    """公正オッズの `mult` 倍の盤を作る（R が厳密に mult になる）。"""
    fo = fp.fair_odds(BOARD, bet_types=(bt,))[bt]
    return {po.combo_key(k): (v * mult, v * mult * (1.0 + side_gap))
            for k, v in fo.items()}


# ── 1. 組のキー表記が盤と公正価格で一致する ─────────────────────────────

@pytest.mark.parametrize('bt', ['umaren', 'wide', 'umatan'])
def test_every_fair_combo_is_found_on_the_board(bt):
    """🔴 キーの作り方が違うと黙って1件も一致しない。"""
    r = race(bt, fair_board(bt))
    got = EV.ratios(r)
    want = len(fp.fair_probabilities(BOARD, bet_types=(bt,))[bt])
    assert len(got) == want > 0, bt


@pytest.mark.parametrize('bt,n', [('umaren', 120), ('wide', 120), ('umatan', 240)])
def test_combination_counts_for_16_horses(bt, n):
    assert len(EV.ratios(race(bt, fair_board(bt)))) == n


def test_umatan_keys_are_ordered_and_distinct():
    """🔴 馬単は順序つき。昇順に潰すと半分になる。"""
    keys = set(EV.ratios(race('umatan', fair_board('umatan'))))
    assert '1-2' in keys and '2-1' in keys


def test_a_combo_missing_from_the_board_is_skipped_not_guessed():
    b = fair_board('umaren')
    b.pop('1-2')
    got = EV.ratios(race('umaren', b))
    assert '1-2' not in got and len(got) == 119


# ── 2. R の計算（控除率の使い分け） ─────────────────────────────────────

@pytest.mark.parametrize('bt', ['umaren', 'wide', 'umatan'])
@pytest.mark.parametrize('mult', [0.8, 1.0, 1.29, 1.5, 2.0])
def test_r_equals_the_multiple_of_the_fair_price(bt, mult):
    got = EV.ratios(race(bt, fair_board(bt, mult)))
    for v in got.values():
        assert v == pytest.approx(mult, rel=1e-9)


def test_each_bet_type_uses_its_own_jra_takeout():
    """🔴 馬連 22.5% / ワイド 22.5% / 馬単 25.0%。取り違えると R がずれる。"""
    assert fp.TAKEOUT['umaren'] == 0.225
    assert fp.TAKEOUT['wide'] == 0.225
    assert fp.TAKEOUT['umatan'] == 0.250
    # 同じ確率・同じ実オッズなら、控除率が高い券種のほうが R は大きくなる
    probs = {bt: fp.fair_probabilities(BOARD, bet_types=(bt,))[bt]
             for bt in ('umaren', 'umatan')}
    assert probs['umaren'][(1, 2)] > 0 and probs['umatan'][(1, 2)] > 0


def test_min_side_is_used_by_default_and_max_side_on_request():
    """🔴 判定は min 側（保守的）。max は感度分析だけ。"""
    r = race('wide', fair_board('wide', 1.0, side_gap=0.5))
    assert all(v == pytest.approx(1.0) for v in EV.ratios(r, 'min').values())
    assert all(v == pytest.approx(1.5) for v in EV.ratios(r, 'max').values())
    assert EV.ratios(r) == EV.ratios(r, 'min')


# ── 3. k の下限は算数で決まる ───────────────────────────────────────────

@pytest.mark.parametrize('bt,line', [('umaren', 1.0 / 0.775),
                                     ('wide', 1.0 / 0.775),
                                     ('umatan', 1.0 / 0.750)])
def test_the_k_grid_never_goes_below_the_break_even_line(bt, line):
    """🔑 EV = (1−控除率) × R なので EV>1 ⟺ R > 1/(1−控除率)。"""
    assert min(EV.K_GRID[bt]) > line, (bt, min(EV.K_GRID[bt]), line)


def test_buying_at_the_break_even_multiple_gives_ev_one():
    """公正オッズの 1/(1−t) 倍で買うと期待値がちょうど1になる。"""
    for bt in ('umaren', 'wide', 'umatan'):
        t = fp.TAKEOUT[bt]
        probs = fp.fair_probabilities(BOARD, bet_types=(bt,))[bt]
        fo = fp.fair_odds(BOARD, bet_types=(bt,))[bt]
        for key in list(probs)[:5]:
            ev = probs[key] * fo[key] * (1.0 / (1.0 - t))
            assert ev == pytest.approx(1.0, rel=1e-9)


# ── 4. 買い方と集計 ────────────────────────────────────────────────────

def test_bet_race_buys_every_combo_above_k():
    r = race('umaren', fair_board('umaren', 1.6), pay={'1-2': 500.0})
    ret, stake, picks = EV.bet_race(r, 1.5)
    assert len(picks) == 120 and stake == pytest.approx(12000.0)
    assert ret == pytest.approx(500.0)


def test_r_exactly_on_k_is_decided_by_floating_point():
    """⚠ R がちょうど k のとき、丸めでどちらに転ぶかは組ごとに違う。

    公正オッズの 1.5 倍の盤を k=1.5 で買うと 120組のうち 105組しか拾わない
    （残りは R が 1.4999999999999998 になる）。
    🔴 コードに許容幅を足して直さない。許容幅の値は測定に効く任意の選択に
       なるし、**実データで R が k に厳密一致する確率は0**である
       （R は連続量で、k は {1.35, 1.5, 1.75, 2.0} の4点しかない）。
    ここに書き残すのは、後から「なぜ120でないのか」を調べ直さないため。
    """
    r = race('umaren', fair_board('umaren', 1.5))
    _, _, picks = EV.bet_race(r, 1.5)
    assert 0 < len(picks) < 120
    # ごくわずかに上なら全部拾う / ごくわずかに下なら1つも拾わない
    assert len(EV.bet_race(race('umaren', fair_board('umaren', 1.5 + 1e-9)),
                           1.5)[2]) == 120
    assert EV.bet_race(race('umaren', fair_board('umaren', 1.5 - 1e-6)),
                       1.5)[2] == []


def test_bet_race_buys_nothing_below_k():
    r = race('umaren', fair_board('umaren', 1.2))
    assert EV.bet_race(r, 1.35) == (0.0, 0.0, [])


def test_races_with_no_bet_are_excluded_from_the_roi():
    rows = [race('umaren', fair_board('umaren', 1.5), {'1-2': 300.0}),
            race('umaren', fair_board('umaren', 1.0))]
    pairs = EV.roi_rows(rows, 1.35)
    assert len(pairs) == 1


def test_injection_is_recovered_exactly():
    """対照群B の算数（注入した分だけ回収率が動く）。"""
    r = race('umaren', fair_board('umaren', 1.5), pay={'1-2': 1000.0})
    base, stake, _ = EV.bet_race(r, 1.35)
    inj, stake2, _ = EV.bet_race(r, 1.35, boost={'1-2'})
    assert stake2 == stake
    assert inj - base == pytest.approx(1000.0 * EV.INJECT)


# ── 5. 事前登録した定数が動いていないこと ───────────────────────────────

def test_preregistered_constants():
    assert EV.MIN_CONFIRM_RACES == 300
    assert (EV.MIN_POINTS, EV.MIN_BUYABLE) == (50, 50)
    assert EV.MAX_NEEDED_ROI == 150.0
    assert EV.BET_TYPES == ('umaren', 'wide', 'umatan')
    assert set(EV.ARMS.values()) == {15.0, 7.0, 3.0}


def test_each_board_goes_to_one_arm():
    """🔴 7分前を足した（12-14）。±6分の窓だと7分前の盤が A・B にも入る。"""
    assert EV.nearest_arm(14.5) == 15.0
    assert EV.nearest_arm(11.5) == 15.0
    assert EV.nearest_arm(10.5) == 7.0
    assert EV.nearest_arm(6.8) == 7.0
    assert EV.nearest_arm(5.5) == 7.0
    assert EV.nearest_arm(4.5) == 3.0
    assert EV.nearest_arm(1.7) == 3.0


def test_collector_takes_the_same_three_points():
    import importlib.util, os
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        'scripts', 'collect_odds.py')
    src = open(path, encoding='utf-8').read()
    assert 'POOL_TARGETS_MIN = (15.0, 7.0, 3.0)' in src
    assert EV.K_GRID == {'umaren': [1.35, 1.5, 1.75, 2.0],
                         'wide': [1.35, 1.5, 1.75, 2.0],
                         'umatan': [1.40, 1.5, 1.75, 2.0]}


def test_sanrenpuku_is_not_in_scope():
    """🔴 盤構造の記録が無いので対象外（#418）。"""
    assert 'sanrenpuku' not in EV.BET_TYPES
    assert 'sanrentan' not in EV.BET_TYPES
    assert 'sanrenpuku' not in po.SUPPORTED


# ── 非出走馬（2026-12-22） ──────────────────────────────────────────────
# 🔴 JRAのオッズページには取消馬の行が**オッズ付きで残る**（2026-12-20 に本番で
#    発見）。最初は「分母に入って歪むから盤から外す」つもりだったが、**測ったら
#    間違いだった**:
#
#        単勝Σ（72レース）  込み 1.2687 → 外すと 1.2467（中央値）
#        最悪の1レース        1.2690 → 0.9565（Σ<1 はありえない）
#
#    込みの 1.2687 は控除20%の正常な値そのもの。あのオッズは「その馬を含む
#    プール」が付けた値なので、外して正規化すると存在しなかった盤の確率になる。
#    **盤はそのまま使う。**
#
#    本当の欠陥は決済のほうで、非出走馬を含む馬券は JRA では**返還**される。
#    `race_dividends` に行が無いので 0円＝全損として数えていた。

def _scr_race(bt, combos, pay, scr):
    r = race(bt, combos, pay)
    r['scr'] = set(scr)
    return r


def test_a_bet_with_a_non_runner_is_refunded_not_lost():
    """🔴 本体。元本100円がそのまま戻る（0円＝全損にしない）。"""
    combos = fair_board('umaren', mult=2.0)
    c = po.combo_key((1, 2))
    r = _scr_race('umaren', {c: combos[c]}, pay={}, scr={2})
    ret, stake, picks = EV.bet_race(r, 1.5)
    assert picks == [c]
    assert stake == 100.0
    assert ret == 100.0, '返還なのに全損として数えている'


def test_a_real_loss_is_still_a_loss():
    """⚠ 返還と外れを取り違えない。非出走馬を含まない外れは0円のまま。"""
    combos = fair_board('umaren', mult=2.0)
    c = po.combo_key((1, 2))
    r = _scr_race('umaren', {c: combos[c]}, pay={}, scr={5})
    ret, stake, _ = EV.bet_race(r, 1.5)
    assert (ret, stake) == (0.0, 100.0)


def test_a_hit_that_also_contains_a_non_runner_cannot_happen_but_refunds():
    """非出走馬を含む組に払戻が付いていても、返還を優先する。

    ⚠ 実際には起きない（走っていない馬が3着内に入ることはない）が、
      払戻表の取り違えで値が入っていたときに静かに的中として数えない。
    """
    combos = fair_board('umaren', mult=2.0)
    c = po.combo_key((1, 2))
    r = _scr_race('umaren', {c: combos[c]}, pay={c: 9999.0}, scr={2})
    ret, _, _ = EV.bet_race(r, 1.5)
    assert ret == 100.0


def test_the_injection_control_does_not_boost_a_refund():
    """🔴 対照群B（注入の復元）は返還に乗せない。乗せると復元量がずれる。"""
    combos = fair_board('umaren', mult=2.0)
    c = po.combo_key((1, 2))
    r = _scr_race('umaren', {c: combos[c]}, pay={c: 1000.0}, scr={2})
    ret, _, _ = EV.bet_race(r, 1.5, boost={c})
    assert ret == 100.0, '返還に注入がかかっている'


def test_races_without_non_runners_are_untouched():
    """普通のレースの決済を1円も変えない。"""
    combos = fair_board('umaren', mult=2.0)
    c = po.combo_key((1, 2))
    plain = race('umaren', {c: combos[c]}, pay={c: 1200.0})
    assert EV.bet_race(plain, 1.5)[0] == 1200.0
    assert EV.bet_race(_scr_race('umaren', {c: combos[c]},
                                 pay={c: 1200.0}, scr=set()), 1.5)[0] == 1200.0


def test_the_board_itself_keeps_the_non_runner():
    """🔴 盤から外さない。外すと単勝Σが壊れる（実測で最悪 0.9565）。

    `load()` の SQL が `is_scratched` で**絞っていない**ことをソースで固定する。
    絞ると「取消馬を含むプールが付けたオッズ」を、その馬がいない前提で
    正規化することになる。
    """
    src = open(os.path.join(ROOT, 'xpool', 'eval_xpool.py'), encoding='utf-8').read()
    i = src.index('def load(')
    j = src.index('def ratios(')
    body = src[i:j]
    k = body.index("from odds_snapshots where tansho > 0")
    line = body[body.rindex('\n', 0, k) + 1:body.index('\n', k)]
    assert 'is_scratched' not in line, (
        f'単勝盤から取消馬を外している（単勝Σが壊れる）: {line.strip()}')


def test_market_win_probs_does_not_take_a_scratched_filter():
    """同じ間違いを `fair_price` 側でもやらない。"""
    import inspect
    sig = inspect.signature(fp.market_win_probs)
    assert 'scratched' not in sig.parameters, (
        '盤から取消馬を外す入口を作らない（単勝Σが壊れる）')
