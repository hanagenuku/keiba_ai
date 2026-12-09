"""`src/betting/fair_price.py` の検証。

🔴 North Star #6: 入力は**実機の盤の形**で書く。
   単勝オッズは `odds_snapshots` から取った実在のレースの盤をそのまま使い、
   範囲表記（ワイド・複勝の盤のセル）は `wide_book.parse_odds_cell` の
   実経路を通す。似ているが違う代用品は使わない。
"""

import itertools
import math

import pytest

from src.betting import fair_price as fp
from src.betting import pl_exact as pe
from src.betting import wide_book


# ── 実機の盤（`keiba.db` `odds_snapshots` の source='chokuzen'） ──────────
# 20260627_02_04 / 2026-06-27 11:04:11 / 16頭
BOARD_16 = {
    1: 12.3, 2: 7.8, 3: 112.3, 4: 12.7, 5: 6.3, 6: 102.8, 7: 22.8, 8: 7.5,
    9: 53.0, 10: 30.7, 11: 3.4, 12: 17.2, 13: 58.8, 14: 9.1, 15: 16.8, 16: 46.8,
}
# 20260704_02_12 / 2026-07-04 15:43:48 / 7頭
BOARD_7 = {1: 16.0, 2: 20.8, 3: 3.0, 4: 14.0, 5: 15.6, 6: 1.7, 7: 9.5}
# そのレースの確定着順と払戻（`race_dividends`）
BOARD_7_FINISH = (6, 4, 3)
BOARD_7_PAYOUTS = {
    ('tansho', '6'): 190, ('fukusho', '4'): 400, ('fukusho', '6'): 130,
    ('umaren', '4-6'): 1370, ('umatan', '6-4'): 1750,
    ('wide', '3-4'): 270, ('wide', '3-6'): 120, ('wide', '4-6'): 270,
    ('sanrenpuku', '3-4-6'): 440, ('sanrentan', '6-4-3'): 3120,
}

ALL_BOARDS = {'16頭': BOARD_16, '7頭': BOARD_7}


def _synth(n):
    """n 頭の盤（和の検算を頭数ごとに回すためだけに使う）。"""
    return {i + 1: round(2.0 + i * 1.7, 1) for i in range(n)}


# ── 1. 確率の和（指示書 §4-4） ────────────────────────────────────────────

def _expected_sums(n):
    return {
        'tansho': 1.0,
        'umaren': 1.0,
        'umatan': 1.0,
        'sanrenpuku': 1.0,
        'sanrentan': 1.0,
        'wide': 3.0 if n >= fp.MIN_FIELD_SIZE_WIDE else 0.0,
        'fukusho': (0.0 if n < fp.MIN_FIELD_SIZE_FUKUSHO
                    else 2.0 if n < fp.MIN_FIELD_SIZE_FUKUSHO_3RD else 3.0),
    }


@pytest.mark.parametrize('name,board', sorted(ALL_BOARDS.items()))
def test_probability_sums_on_real_boards(name, board):
    probs = fp.fair_probabilities(board)
    for bet_type, want in _expected_sums(len(board)).items():
        got = sum(probs[bet_type].values())
        assert got == pytest.approx(want, abs=1e-9), f'{name} {bet_type}'


@pytest.mark.parametrize('n', [3, 4, 5, 6, 7, 8, 9, 12, 16, 18])
def test_probability_sums_by_field_size(n):
    probs = fp.fair_probabilities(_synth(n))
    for bet_type, want in _expected_sums(n).items():
        got = sum(probs[bet_type].values())
        assert got == pytest.approx(want, abs=1e-9), f'{n}頭 {bet_type}'


@pytest.mark.parametrize('beta,lam2,lam3', [
    (1.0, 1.0, 1.0),
    (1.15, 0.81, 0.65),     # Benter 風の割引
    (0.90, 1.30, 1.10),     # 逆向き
    (1.00, 0.50, 0.40),     # 強い割引
])
def test_sums_are_preserved_under_discounting(beta, lam2, lam3):
    """🔑 入れ子の正規化が各段で1になるので、λ がどんな値でも和は保たれる。"""
    probs = fp.fair_probabilities(BOARD_16, beta=beta, lam2=lam2, lam3=lam3)
    for bet_type, want in _expected_sums(len(BOARD_16)).items():
        got = sum(probs[bet_type].values())
        assert got == pytest.approx(want, abs=1e-9), bet_type


def test_combination_counts(self_check=None):
    n = len(BOARD_16)
    probs = fp.fair_probabilities(BOARD_16)
    assert len(probs['tansho']) == n
    assert len(probs['fukusho']) == n
    assert len(probs['umaren']) == n * (n - 1) // 2
    assert len(probs['wide']) == n * (n - 1) // 2
    assert len(probs['umatan']) == n * (n - 1)
    assert len(probs['sanrenpuku']) == n * (n - 1) * (n - 2) // 6
    assert len(probs['sanrentan']) == n * (n - 1) * (n - 2)


# ── 2. 素の Harville では既存経路と厳密に一致（指示書 §4-4） ──────────────

@pytest.mark.parametrize('name,board', sorted(ALL_BOARDS.items()))
def test_matches_pl_exact_when_undiscounted(name, board):
    """β = λ2 = λ3 = 1 は `pl_exact.weights_from_win_odds` 経路と同じ量。"""
    probs = fp.fair_probabilities(board, beta=1.0, lam2=1.0, lam3=1.0)
    nums = sorted(board)
    w = pe.weights_from_win_odds([board[k] for k in nums])
    total = sum(w)

    for a, num in enumerate(nums):
        assert probs['tansho'][num] == pytest.approx(
            pe.win_prob(w, total, a), abs=1e-12)

    for a, b in itertools.combinations(range(len(nums)), 2):
        key = (nums[a], nums[b])
        assert probs['umaren'][key] == pytest.approx(
            pe.top2_set_prob(w, total, a, b), abs=1e-12)
        assert probs['wide'][key] == pytest.approx(
            pe.both_in_top3_prob(w, total, a, b), abs=1e-12)

    for a, b, c in itertools.combinations(range(len(nums)), 3):
        key = (nums[a], nums[b], nums[c])
        assert probs['sanrenpuku'][key] == pytest.approx(
            pe.top3_set_prob(w, total, a, b, c), abs=1e-12)


def test_market_win_probs_matches_pl_exact_weights():
    nums = sorted(BOARD_16)
    got = fp.market_win_probs(BOARD_16)
    want = pe.weights_from_win_odds([BOARD_16[k] for k in nums])
    for num, w in zip(nums, want):
        assert got[num] == pytest.approx(w, abs=1e-15)


# ── 3. 公正オッズ ────────────────────────────────────────────────────────

def test_fair_odds_uses_jra_takeout():
    """公正オッズ = (1 − 控除率) / 確率。控除率は JRA 公式の値。"""
    assert fp.TAKEOUT == {
        'tansho': 0.200, 'fukusho': 0.200, 'umaren': 0.225, 'wide': 0.225,
        'umatan': 0.250, 'sanrenpuku': 0.250, 'sanrentan': 0.275,
    }
    probs = fp.fair_probabilities(BOARD_16)
    odds = fp.fair_odds(BOARD_16)
    for bet_type, d in odds.items():
        for key, o in d.items():
            assert o == pytest.approx(
                (1.0 - fp.TAKEOUT[bet_type]) / probs[bet_type][key], rel=1e-12)


def test_fair_odds_are_not_rounded():
    """🔴 丸めると R = 実オッズ / 公正オッズ に系統誤差が入る。"""
    odds = fp.fair_odds(BOARD_16)
    vals = list(odds['sanrentan'].values())
    assert any(abs(v - round(v, 1)) > 1e-6 for v in vals)


def test_fair_odds_implied_book_equals_payout_rate():
    """Σ(1/公正オッズ) は券種の払戻率 (1 − 控除率) × 組数の期待本数になる。"""
    odds = fp.fair_odds(BOARD_16)
    for bet_type, d in odds.items():
        n_win = 3.0 if bet_type in ('fukusho', 'wide') else 1.0
        book = sum(1.0 / o for o in d.values())
        assert book == pytest.approx(n_win / (1.0 - fp.TAKEOUT[bet_type]),
                                     rel=1e-9), bet_type


# ── 4. 実機の盤の素性（North Star #6） ───────────────────────────────────

@pytest.mark.parametrize('name,board', sorted(ALL_BOARDS.items()))
def test_real_board_is_a_plausible_tansho_book(name, board):
    """単勝盤の Σ(1/o) は控除率20%なら約1.25。実機の盤がそうなっている。"""
    book = sum(1.0 / o for o in board.values())
    assert 1.10 <= book <= 1.45, f'{name} Σ={book}'


def test_real_payout_keys_all_exist_in_fair_odds():
    """実際に払戻が出た組が、公正オッズの側にも必ず存在する。

    🔴 7頭立てでもワイドは3組出る（実データ）。ワイドを8頭以上に限ると
       この突合が落ちる。
    """
    odds = fp.fair_odds(BOARD_7)
    for (bet_type, combo) in BOARD_7_PAYOUTS:
        nums = tuple(int(x) for x in combo.split('-'))
        key = nums[0] if len(nums) == 1 else (
            nums if bet_type in ('umatan', 'sanrentan') else tuple(sorted(nums)))
        assert key in odds[bet_type], f'{bet_type} {combo}'


def test_fukusho_pays_two_places_in_a_seven_horse_race():
    """🔴 実データ: 7頭立ての複勝の払戻は **2つ**（4 と 6）、ワイドは3組。"""
    n_fuku = sum(1 for bt, _ in BOARD_7_PAYOUTS if bt == 'fukusho')
    n_wide = sum(1 for bt, _ in BOARD_7_PAYOUTS if bt == 'wide')
    assert (n_fuku, n_wide) == (2, 3)
    probs = fp.fair_probabilities(BOARD_7)
    assert sum(probs['fukusho'].values()) == pytest.approx(2.0, abs=1e-9)
    assert sum(probs['wide'].values()) == pytest.approx(3.0, abs=1e-9)


# ── 5. 取消馬・欠けた盤 ──────────────────────────────────────────────────

def test_scratched_horses_are_dropped():
    """🔴 `is_scratched` は chokuzen では全行0なので、盤に無いことだけが手がかり。

    オッズが None / 0 / 負の馬番は落ち、残りで確率が1に正規化される。
    """
    board = dict(BOARD_16)
    board[3] = None
    board[6] = 0.0
    probs = fp.fair_probabilities(board)
    assert 3 not in probs['tansho'] and 6 not in probs['tansho']
    assert len(probs['tansho']) == len(BOARD_16) - 2
    assert sum(probs['tansho'].values()) == pytest.approx(1.0, abs=1e-12)
    assert sum(probs['wide'].values()) == pytest.approx(3.0, abs=1e-9)


@pytest.mark.parametrize('board', [{}, {1: None}, {1: 0.0, 2: -1.0}])
def test_empty_or_unusable_board_returns_empty(board):
    probs = fp.fair_probabilities(board)
    assert all(d == {} for d in probs.values())
    assert fp.fair_odds(board)['umaren'] == {}


def test_single_horse_board_has_only_tansho():
    probs = fp.fair_probabilities({7: 1.1})
    assert probs['tansho'] == {7: pytest.approx(1.0)}
    for bet_type in ('umaren', 'umatan', 'wide', 'sanrenpuku', 'sanrentan'):
        assert probs[bet_type] == {}


# ── 6. 範囲表記のセル（Step 3 の盤の形・North Star #6） ──────────────────

@pytest.mark.parametrize('cell,lo,hi', [
    ('2.7', 2.7, 2.7),
    ('1.2-1.4', 1.2, 1.4),
    ('11.3〜18.9', 11.3, 18.9),
    ('123.4 − 456.7', 123.4, 456.7),
])
def test_range_cells_parse_through_wide_book(cell, lo, hi):
    """ワイド・複勝の盤は範囲表記。Step 3 はこの実経路で min / max を取る。

    ⚠ 単勝の盤は単一値なので `fair_price` の入力は float でよい。
      範囲が出るのは**比べる相手**（他券種の実オッズ盤）の側である。
    """
    got = wide_book.parse_odds_cell(cell)
    assert got is not None, cell
    assert got[0] == pytest.approx(lo) and got[1] == pytest.approx(hi)


def test_range_cell_min_side_is_the_conservative_price():
    """🔴 指示書 §7-1: R は実オッズの **min 側**で出す（保守的）。"""
    lo, hi = wide_book.parse_odds_cell('1.2-1.4')
    fair = fp.fair_odds(BOARD_7)['wide'][(3, 4)]
    assert lo / fair <= hi / fair


# ── 7. 対数尤度（Step 2 の目的関数） ────────────────────────────────────

def test_log_likelihood_matches_the_product_of_the_three_stages():
    board, finish = BOARD_7, BOARD_7_FINISH
    got = fp.finish_log_likelihood(board, finish, beta=1.0, lam2=1.0, lam3=1.0)
    probs = fp.fair_probabilities(board, beta=1.0, lam2=1.0, lam3=1.0)
    assert got == pytest.approx(math.log(probs['sanrentan'][finish]), abs=1e-12)


def test_log_likelihood_is_none_when_the_finish_is_not_on_the_board():
    assert fp.finish_log_likelihood(BOARD_7, (6, 4, 99)) is None
    assert fp.finish_log_likelihood(BOARD_7, (6, 6, 4)) is None
    assert fp.finish_log_likelihood({1: 2.0, 2: 3.0}, (1, 2, 3)) is None


def test_log_likelihood_changes_with_the_discount_parameters():
    """較正する意味があること（パラメータが尤度を動かすこと）の確認。"""
    base = fp.finish_log_likelihood(BOARD_16, (11, 5, 2))
    other = fp.finish_log_likelihood(BOARD_16, (11, 5, 2),
                                     beta=1.15, lam2=0.81, lam3=0.65)
    assert base is not None and other is not None
    assert abs(base - other) > 1e-6


# ── 8. 🔴 モデルを混ぜていないこと ──────────────────────────────────────

def test_module_imports_only_math():
    """🔴 AI の確率・rating を混ぜた瞬間に「AI vs 市場」の検証に戻ってしまう。

    import を AST で見る（docstring や注釈での**言及**は許す。
    実際に読み込んでいるモジュールだけを禁じる）。
    """
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(fp))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name.split('.')[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split('.')[0])
    assert mods == {'math'}, f'fair_price が import しているのは {sorted(mods)}'


def test_no_model_identifier_is_read_in_code():
    """コード本体（docstring・コメントを除く）にモデル由来の名前が出てこない。"""
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(fp))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            continue
    banned = {'rl_rank', 'conf', 'cal_prob', 'fuku_prob', 'win_prob_raw',
              'rating', 'ratings', 'engine', 'np', 'joblib', 'pickle',
              'Booster', 'predict'}
    hit = names & banned
    assert not hit, f'fair_price のコードが {sorted(hit)} を読んでいる'
