"""成績ページの「的中実績（軸1頭ベース・全券種）」を固定する。

ユーザー依頼:
  2026-10-19「各競馬場9から11レース及び自信のある推奨レースの的中実績、
              9から11レースに関しては、その中に推奨レースがあるならわかるように」
  2026-10-20「複勝以外の的中率と回収率も。それの累積も。全レースの的中率と回収率も」

ここで固定したいのは数字ではなく**どの規則で測っているか**:

1. 範囲の判定は `src/product/scope.py` を呼ぶ。閾値を集計側で作り直さない
   （2026-10-16「危険な人気馬」で、判定条件が2箇所に分かれると記事と台帳が
     静かに食い違うと分かっている）。
2. 「推奨」は**商品側の固定値 conf >= 66**であって、本番の `rec` でも
   `shadow_bets.was_recommended` でもない（2026-10-06 ユーザー決定）。
3. `conf` は `race_predictions` の軸行から復元する。復元式は
   `app_json.race_confidence()` と同一でなければならない。
4. 🔴 **的中と払戻は `race_dividends` を正とする**。`shadow_*_hit` /
   `shadow_*_payout` 列は使わない（2026-10-20 の監査で3種類の壊れ方を確認）。
5. 🔴 **回収率は必ず「3本抜き」と並べて出す**。100%超のマスは例外なく
   高配当1〜2本で出来ている。
6. 軸が無い行は「不的中」ではなく**評価不能**として母集団から除く。
"""
import ast
import os
import sqlite3
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.generate_stats import (  # noqa: E402
    SHADOW_BETS, _axis_conf_map, _bet_stats, _combo_key, _dividend_map,
    calc_scope_accuracy,
)
from src.betting.app_json import race_confidence  # noqa: E402
from src.product import scope  # noqa: E402
from src.utils.db import init_db  # noqa: E402


@pytest.fixture(autouse=True)
def _ignore_stats_epoch(monkeypatch):
    """この章は集計の**中身**を測るので、累計の起点は外しておく。

    🔴 起点そのもの（`scope.STATS_EPOCH`・2026-12-31 にユーザー指示でクリア）は
       `tests/test_stats_epoch.py` が測る。ここで本番の値を使うと、年が変わる
       たびに fixture の日付を書き換えることになり、「集計のバグ」と
       「カレンダーのズレ」が区別できなくなる（規則が日付で切り替わることを
       見るテストは 2026年の日付でなければ意味がない）。
    """
    monkeypatch.setattr(scope, 'STATS_EPOCH', '2000-01-01')

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _db(tmp_path):
    """本番と同じスキーマのDBを作る（手打ちCREATEにしない。North Star #6）。"""
    os.makedirs(os.path.join(tmp_path, 'data'), exist_ok=True)
    init_db(str(tmp_path))
    conn = sqlite3.connect(os.path.join(tmp_path, 'data', 'keiba.db'))
    conn.row_factory = sqlite3.Row
    return conn


def _race(conn, race_id, venue, num, axis_top3, rl=(3, 4, 5),
          pays=None, date='2026-10-18'):
    """1レース分を本番と同じ3テーブルに書く。

    pays: {bet_type: {combo: payout}} をそのまま race_dividends へ。
          渡さない券種は「払戻表に行が無い」＝評価不能になる。
    """
    for rank, num_ in enumerate(rl, 1):
        conn.execute(
            'INSERT INTO race_predictions (date, race_id, racecourse, race_num, '
            'horse_num, rl_rank, fuku_prob) VALUES (?,?,?,?,?,?,?)',
            (date, race_id, venue, num, num_, rank,
             axis_top3 if rank == 1 else 0.1))
    conn.execute(
        'INSERT INTO shadow_bets (date, race_id, racecourse, race_num, '
        'rl1_num, rl2_num, rl3_num, was_recommended) VALUES (?,?,?,?,?,?,?,0)',
        (date, race_id, venue, num, rl[0], rl[1], rl[2]))
    for bt, combos in (pays or {}).items():
        for combo, pay in combos.items():
            conn.execute(
                'INSERT INTO race_dividends (race_id, date, bet_type, combo, '
                'payout) VALUES (?,?,?,?,?)', (race_id, date, bt, combo, pay))
    conn.commit()


def _all_pays(rl, tansho=None, fukusho=None, umaren=None, wide=None, san=None):
    """軸がちょうど当たる払戻表を作る。"""
    a, b, c = rl
    return {
        'tansho':     {str(a): tansho} if tansho else {},
        'fukusho':    {str(a): fukusho} if fukusho else {},
        'umaren':     {'-'.join(map(str, sorted([a, b]))): umaren} if umaren else {},
        'wide':       {'-'.join(map(str, sorted([a, b]))): wide} if wide else {},
        'sanrenpuku': {'-'.join(map(str, sorted([a, b, c]))): san} if san else {},
    }


class TestConfReconstruction:
    def test_matches_race_confidence(self, tmp_path):
        """復元式が app_json.race_confidence() と一致すること（North Star #8）。

        実データでも 2026-10-18 の34レースで latest.json の conf と 34/34 一致。
        """
        conn = _db(tmp_path)
        probs = [0.25, 0.555, 0.66, 0.664, 0.7, 0.999]
        for i, p in enumerate(probs):
            _race(conn, f'20261018_05_{i:02d}', '東京', 9, p)
        got = _axis_conf_map(conn)
        for i, p in enumerate(probs):
            scored = [{'rl_rank': 1, 'top3_prob': p}, {'rl_rank': 2, 'top3_prob': 0.1}]
            assert got[f'20261018_05_{i:02d}'] == race_confidence(scored)

    def test_ignores_non_axis_rows(self, tmp_path):
        conn = _db(tmp_path)
        _race(conn, '20261018_05_09', '東京', 9, 0.40, rl=(3, 4, 5))
        assert _axis_conf_map(conn)['20261018_05_09'] == 40


class TestScopeRulesComeFromScopeModule:
    @staticmethod
    def _code():
        """calc_scope_accuracy の**実行されるコードだけ**を返す。

        コメントと docstring は落とす（説明文に書いた 66 を「直書き」と
        誤検知しないため）。
        """
        src = open(os.path.join(BASE, 'scripts', 'generate_stats.py'),
                   encoding='utf-8').read()
        fn = next(n for n in ast.parse(src).body
                  if isinstance(n, ast.FunctionDef)
                  and n.name == 'calc_scope_accuracy')
        body = list(fn.body)
        if (isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)):
            body = body[1:]
        return '\n'.join(ast.unparse(n) for n in body)

    def test_threshold_is_not_hardcoded_in_stats(self):
        code = self._code()
        assert 'scope.FLAT_MIN_CONF' in code
        assert 'scope.is_main_race' in code
        assert 'scope.MAIN_RACE_NUMS' in code
        assert '66' not in code, '閾値を直書きしている。scope.FLAT_MIN_CONF を使うこと'

    def test_does_not_use_production_rec(self):
        """本番の rec / was_recommended に追従していないこと。"""
        code = self._code()
        assert 'was_recommended' not in code

    def test_flat_min_conf_is_tickets_conf_strong(self):
        from src.product import tickets
        assert scope.FLAT_MIN_CONF == tickets.CONF_STRONG == 66


class TestPayoutsComeFromDividends:
    """🔴 的中・払戻は race_dividends を正とする（shadow の列を信用しない）。"""

    def test_stats_never_reads_shadow_hit_columns(self):
        src = open(os.path.join(BASE, 'scripts', 'generate_stats.py'),
                   encoding='utf-8').read()
        head = src[:src.index('def calc_divergence_analysis')]
        code = '\n'.join(l for l in head.splitlines()
                         if not l.lstrip().startswith('#'))
        for col in ('shadow_fukusho_hit', 'shadow_tansho_hit',
                    'shadow_fukusho_payout', 'shadow_wide_payout'):
            assert col not in code, f'{col} を読んでいる。race_dividends を正とすること'

    def test_combo_key_is_sorted_ascending(self):
        """組番は昇順。実データで `bets` 側が馬連 10-8 を払戻表の 8-10 と
        突き合わせられず、唯一の的中なのに回収0%と表示していた。"""
        row = {'rl1_num': 10, 'rl2_num': 8, 'rl3_num': 3}
        assert _combo_key(row, 1) == '10'
        assert _combo_key(row, 2) == '8-10'
        assert _combo_key(row, 3) == '3-8-10'

    def test_combo_key_none_when_axis_incomplete(self):
        assert _combo_key({'rl1_num': 1, 'rl2_num': None, 'rl3_num': 3}, 2) is None
        assert _combo_key({'rl1_num': 1, 'rl2_num': 1, 'rl3_num': 3}, 2) is None

    def test_fukusho_without_a_payout_row_is_a_miss_not_a_hit(self, tmp_path):
        """7頭以下は複勝が2着までしか発売されない。3着は**外れ**。

        実データで4件、3着なのに「的中・払戻0円」と記録されていた
        （20260809_07_06 など）。払戻表に行があるかで判定する。
        """
        conn = _db(tmp_path)
        # 軸#3は3着に入ったが、複勝の払戻行は他の2頭ぶんしか無い
        _race(conn, '20261018_05_09', '東京', 9, 0.70, rl=(3, 4, 5),
              pays={'fukusho': {'4': 150, '5': 120},
                    'sanrenpuku': {'3-4-5': 900}})
        divs = _dividend_map(conn)
        rows = conn.execute('SELECT * FROM shadow_bets').fetchall()
        fuku = _bet_stats(rows, divs, '複勝', 'fukusho', 1)
        assert fuku['races'] == 1 and fuku['hit'] == 0, '3着を複勝的中にしない'
        san = _bet_stats(rows, divs, '三連複', 'sanrenpuku', 3)
        assert san['hit'] == 1, '三連複は当たっている'

    def test_missing_dividend_table_is_unevaluable_not_a_miss(self, tmp_path):
        """ワイドの払戻行が1行も無いレースは**評価不能**（不的中にしない）。

        実データで22レース。スクレイプ漏れであって外れではない。
        """
        conn = _db(tmp_path)
        _race(conn, '20261018_05_09', '東京', 9, 0.70, rl=(3, 4, 5),
              pays={'fukusho': {'3': 130}})       # wide の行が無い
        divs = _dividend_map(conn)
        rows = conn.execute('SELECT * FROM shadow_bets').fetchall()
        wide = _bet_stats(rows, divs, 'ワイド', 'wide', 2)
        assert wide['races'] == 0 and wide['na'] == 1


class TestAllBetTypesAndCumulative:
    def test_every_bet_type_has_hit_rate_and_recovery(self, tmp_path):
        """複勝以外も的中率と回収率を出す（2026-10-20 の依頼）。"""
        conn = _db(tmp_path)
        rl = (3, 4, 5)
        _race(conn, '20261018_05_09', '東京', 9, 0.70, rl=rl,
              pays=_all_pays(rl, tansho=300, fukusho=130, umaren=800,
                             wide=250, san=1500))
        sa = calc_scope_accuracy(conn)
        g = sa['groups'][0]
        assert [b['type'] for b in g['bets']] == list(sa['bet_types'])
        assert len(g['bets']) == len(SHADOW_BETS) == 5
        for b in g['bets']:
            assert b['hit'] == 1 and b['hit_rate'] == 100.0
            assert b['roi'] is not None and b['roi_cut3'] is not None

    def test_cumulative_row_sums_all_bet_types(self, tmp_path):
        conn = _db(tmp_path)
        rl = (3, 4, 5)
        _race(conn, '20261018_05_09', '東京', 9, 0.70, rl=rl,
              pays=_all_pays(rl, tansho=300, fukusho=130, umaren=800,
                             wide=250, san=1500))
        g = calc_scope_accuracy(conn)['groups'][0]
        t = g['total']
        assert t['races'] == 5 and t['hit'] == 5
        # 5点買って払戻合計 2980円 → 2980 / (5点×100円) = 596%
        assert t['roi'] == 596.0

    def test_monthly_cumulative_is_running_total(self, tmp_path):
        """「それの累積」＝その月までの累計。"""
        conn = _db(tmp_path)
        rl = (3, 4, 5)
        _race(conn, '20260905_05_09', '東京', 9, 0.70, rl=rl, date='2026-09-05',
              pays=_all_pays(rl, tansho=300, fukusho=130))
        _race(conn, '20261018_05_09', '東京', 9, 0.70, rl=rl, date='2026-10-18',
              pays=_all_pays(rl, tansho=0, fukusho=0))   # 払戻行はあるが全外れ
        m = calc_scope_accuracy(conn)['monthly']
        assert [x['month'] for x in m] == ['2026-09', '2026-10']
        assert m[0]['cum_bets'] == m[0]['bets']
        assert m[1]['cum_bets'] == m[0]['bets'] + m[1]['bets']
        assert m[1]['cum_hit'] == m[0]['hit'] + m[1]['hit']


class TestGrouping:
    def test_main_races_and_rec_marked_inside(self, tmp_path):
        """9〜11R の中の推奨が分かれること（依頼の核心）。"""
        conn = _db(tmp_path)
        thr = scope.FLAT_MIN_CONF / 100.0
        rl = (3, 4, 5)
        p = _all_pays(rl, tansho=300, fukusho=130, umaren=800, wide=250, san=900)
        _race(conn, '20261018_05_09', '東京', 9, thr + 0.04, rl=rl, pays=p)
        _race(conn, '20261018_05_10', '東京', 10, thr - 0.10, rl=rl, pays=p)
        _race(conn, '20261018_05_11', '東京', 11, thr - 0.20, rl=rl, pays=p)
        _race(conn, '20261018_05_03', '東京', 3, thr + 0.10, rl=rl, pays=p)
        _race(conn, '20261018_05_04', '東京', 4, thr - 0.30, rl=rl, pays=p)

        sa = calc_scope_accuracy(conn)
        g = {x['label'].strip(): x for x in sa['groups']}
        assert g[f'推奨レース（信頼度{scope.FLAT_MIN_CONF}以上）']['races'] == 2
        assert g['うち9〜11R']['races'] == 1
        assert g['うち平場（9〜11R以外）']['races'] == 1
        assert g['9〜11R の推奨漏れ']['races'] == 2
        assert g['全レース']['races'] == 5

        venue = {v['venue']: v for v in sa['by_venue']}['東京']
        assert venue['races'] == 3 and venue['rec_races'] == 1
        nums = {d['num']: d for d in venue['by_num']}
        assert sorted(nums) == list(scope.MAIN_RACE_NUMS)
        assert nums[9]['rec'] == 1 and nums[10]['rec'] == 0

        recent = {(r['num'], r['rec']) for r in sa['recent']}
        assert (9, 1) in recent and (10, 0) in recent and (3, 1) in recent
        assert 4 not in {r['num'] for r in sa['recent']}

    def test_conf_exactly_on_the_threshold_is_recommended(self, tmp_path):
        conn = _db(tmp_path)
        rl = (3, 4, 5)
        _race(conn, '20261018_05_01', '東京', 1, scope.FLAT_MIN_CONF / 100.0,
              rl=rl, pays=_all_pays(rl, fukusho=110))
        sa = calc_scope_accuracy(conn)
        rec = [g for g in sa['groups'] if g['label'].startswith('推奨レース')][0]
        assert rec['races'] == 1
        assert scope.in_scope({'r': 1, 'conf': scope.FLAT_MIN_CONF})[0] is True


class TestEvaluableRowsOnly:
    def test_race_without_axis_is_excluded_not_counted_as_miss(self, tmp_path):
        conn = _db(tmp_path)
        rl = (3, 4, 5)
        _race(conn, '20261018_05_09', '東京', 9, 0.60, rl=rl,
              pays=_all_pays(rl, fukusho=120))
        conn.execute(
            "INSERT INTO shadow_bets (date, race_id, racecourse, race_num, "
            "rl1_num) VALUES ('2026-10-18','20261018_05_10','東京',10,NULL)")
        conn.execute(
            "INSERT INTO race_predictions (date, race_id, racecourse, race_num, "
            "horse_num, rl_rank, fuku_prob) "
            "VALUES ('2026-10-18','20261018_05_10','東京',10,3,1,0.6)")
        conn.commit()
        sa = calc_scope_accuracy(conn)
        assert sa['excluded']['no_axis'] == 1
        assert sa['races'] == 1
        # 信頼度60（66未満）の9Rなので「9〜11R の推奨漏れ」に入る
        miss = [g for g in sa['groups'] if g['label'] == '9〜11R の推奨漏れ'][0]
        fuku = [b for b in miss['bets'] if b['type'] == '複勝'][0]
        assert fuku['races'] == 1 and fuku['hit_rate'] == 100.0

    def test_race_without_conf_is_excluded(self, tmp_path):
        conn = _db(tmp_path)
        conn.execute(
            "INSERT INTO shadow_bets (date, race_id, racecourse, race_num, "
            "rl1_num) VALUES ('2026-10-18','20261018_05_09','東京',9,3)")
        conn.commit()
        sa = calc_scope_accuracy(conn)
        assert sa is None or sa['excluded']['no_conf'] == 1


class TestRobustnessIsAlwaysShown:
    def test_cut3_is_computed_and_lower_when_one_payout_dominates(self, tmp_path):
        """高配当1本で作られた回収率が「3本抜き」で崩れること。"""
        conn = _db(tmp_path)
        rl = (3, 4, 5)
        for i in range(5):
            _race(conn, f'20261018_05_{i:02d}', '東京', 9, 0.70, rl=rl,
                  pays={'sanrenpuku': ({'3-4-5': 50000} if i == 0 else {'1-2-6': 100})})
        divs = _dividend_map(conn)
        rows = conn.execute('SELECT * FROM shadow_bets').fetchall()
        san = _bet_stats(rows, divs, '三連複', 'sanrenpuku', 3)
        assert san['roi'] == 10000.0        # 50000 / (5点×100)
        assert san['roi_cut3'] == 0.0       # 1本抜けば何も残らない
        assert san['top_pay'] == 50000


class TestAppRendering:
    @staticmethod
    def _card():
        html = open(os.path.join(BASE, 'index.html'), encoding='utf-8').read()
        i = html.index('参考：AI上位の馬を各券種1点ずつ買った場合')
        return html[i:html.index('// ── 直前オッズの変動', i)]

    def test_card_is_in_the_page(self):
        html = open(os.path.join(BASE, 'index.html'), encoding='utf-8').read()
        assert 'scope_accuracy' in html

    def test_card_shows_every_bet_type_and_the_cumulative_row(self):
        card = self._card()
        assert 'g.bets' in card and 'g.total' in card
        assert 'sa.monthly' in card and 'cum_roi' in card

    def test_card_warns_hit_rate_is_not_profit_and_shows_cut3(self):
        card = self._card()
        assert '的中率と回収率は別物' in card
        assert 'roi_cut3' in card and '3本抜き' in card

    def test_card_does_not_colour_recovery_rates(self):
        """回収率に緑（pos）を付けない。

        「成績表の良いセルだけ買う」は3度否定済みで、緑のセルがそれを呼んだ。
        """
        card = self._card()
        assert 'roi' in card
        assert "'pos'" not in card and 'class="pos"' not in card

    def test_removed_cards_are_gone(self):
        """ユーザー依頼（2026-10-20「今までの表示は要りません」）。

        消した表示が stats.json 側にも残っていないこと（溜めるだけにしない）。
        """
        html = open(os.path.join(BASE, 'index.html'), encoding='utf-8').read()
        src = open(os.path.join(BASE, 'scripts', 'generate_stats.py'),
                   encoding='utf-8').read()
        for key in ('rl_accuracy', 'by_type', 'upset_patterns', 'recent_races',
                    'divergence_analysis'):
            assert key not in html, f'{key} の表示が残っている'
            assert f"stats['{key}']" not in src, f'{key} を stats.json に出している'


class TestLatestDayIsSeparateFromCumulative:
    """ユーザー依頼（2026-10-31）:「累計は累計、当日分は日付など一目でわかるように」。

    それまでカード全体が累計で、日付はグレーの小さな期間表記しか無かった。
    ここで固定するのは「当日分と累計が混ざらないこと」と
    「結果がまだ無い日に 0% を出さないこと」の2点。
    """

    @staticmethod
    def _two_days(tmp_path):
        """2開催日ぶん。古い日は全部的中、新しい日は全部ハズレにして取り違えを検出する。"""
        conn = _db(tmp_path)
        # 10-24: 9R/10R とも軸が的中（複勝のみ払戻あり）
        for num in (9, 10):
            _race(conn, f'20261024_05_{num:02d}', '東京', num, 0.70, rl=(1, 2, 3),
                  pays=_all_pays((1, 2, 3), fukusho=200), date='2026-10-24')
        # 10-31: 払戻表に軸が載っていない＝ハズレ
        for num in (9, 10):
            _race(conn, f'20261031_05_{num:02d}', '京都', num, 0.70, rl=(1, 2, 3),
                  pays={'fukusho': {'7': 200}}, date='2026-10-31')
        return conn

    def test_latest_day_is_the_newest_race_day(self, tmp_path):
        sa = calc_scope_accuracy(self._two_days(tmp_path))
        assert sa['latest_day']['date'] == '2026-10-31'
        assert sa['latest_day']['venues'] == ['京都']
        assert sa['latest_day']['races'] == 2

    def test_latest_day_does_not_mix_in_other_days(self, tmp_path):
        """当日分に前の開催日の的中が混ざらないこと（この取り違えが一番こわい）。"""
        sa = calc_scope_accuracy(self._two_days(tmp_path))
        top = sa['latest_day']['groups'][0]
        assert top['label'] == '記事に載せたレース'
        fuku = [b for b in top['bets'] if b['type'] == '複勝'][0]
        assert fuku['races'] == 2
        assert fuku['hit'] == 0, '10-24 の的中が 10-31 に混ざっている'
        # 累計のほうは両日ぶん入っている
        cum = [g for g in sa['groups']
               if g['label'].startswith('推奨レース')][0]
        cum_fuku = [b for b in cum['bets'] if b['type'] == '複勝'][0]
        assert cum_fuku['races'] == 4 and cum_fuku['hit'] == 2

    def test_cumulative_period_still_covers_every_day(self, tmp_path):
        sa = calc_scope_accuracy(self._two_days(tmp_path))
        assert sa['period'] == {'from': '2026-10-24', 'to': '2026-10-31'}
        assert sa['races'] == 4

    def test_day_without_payouts_is_marked_unsettled_not_zero(self, tmp_path):
        """🔴 夜の結果取得前に「的中0%」と出さない。外れたと誤読させるため。"""
        conn = _db(tmp_path)
        _race(conn, '20261024_05_09', '東京', 9, 0.70, rl=(1, 2, 3),
              pays=_all_pays((1, 2, 3), fukusho=200), date='2026-10-24')
        _race(conn, '20261031_05_09', '京都', 9, 0.70, rl=(1, 2, 3),
              pays=None, date='2026-10-31')          # 払戻がまだ1件も無い
        sa = calc_scope_accuracy(conn)
        assert sa['latest_day']['date'] == '2026-10-31'
        assert sa['latest_day']['settled'] is False
        assert sa['daily'][0]['settled'] is False
        # 結果が入っている日は True
        assert [d for d in sa['daily'] if d['date'] == '2026-10-24'][0]['settled'] is True

    def test_daily_is_newest_first_and_counts_match(self, tmp_path):
        sa = calc_scope_accuracy(self._two_days(tmp_path))
        dates = [d['date'] for d in sa['daily']]
        assert dates == sorted(dates, reverse=True), '日別は新しい順'
        assert sum(d['races'] for d in sa['daily']) == sa['races']

    def test_daily_counts_the_product_scope_separately(self, tmp_path):
        """対象（9〜11R＋推奨）とその日の全レースを別に数えること。"""
        conn = _db(tmp_path)
        _race(conn, '20261031_05_09', '東京', 9, 0.70, rl=(1, 2, 3),
              pays=_all_pays((1, 2, 3), fukusho=200), date='2026-10-31')
        _race(conn, '20261031_05_01', '東京', 1, 0.40, rl=(1, 2, 3),   # 平場・信頼度40
              pays=_all_pays((1, 2, 3), fukusho=200), date='2026-10-31')
        sa = calc_scope_accuracy(conn)
        assert sa['latest_day']['races'] == 2
        assert sa['latest_day']['scope_races'] == 1, '信頼度40の平場は対象外'


class TestPageSeparatesTodayFromCumulative:
    @staticmethod
    def _html():
        with open(os.path.join(BASE, 'index.html'), encoding='utf-8') as f:
            return f.read()

    def test_today_block_is_labelled_with_the_date(self):
        html = self._html()
        assert '当日分' in html
        assert 'sa.latest_day' in html
        assert '_ymdw(ld.date)' in html, '見出しに日付を出すこと'

    def test_block_is_not_called_today_when_it_is_an_older_race_day(self):
        """🔴 `shadow_bets` は夜の結果取得でしか書かれない。開催日の朝は
        最新＝前回の開催日なので「当日分」と書くと嘘になる。

        2026-09-27 に、アプリの `RL` 列が実は市場込みだった（ラベルが中身と
        ずれていた）件と同型なので、日付と一致するときだけ「当日分」と書く。
        """
        html = self._html()
        assert '_todayJst' in html, 'JST の今日と突き合わせること'
        # ⚠ 「最新の開催日」はコメントにも出てくるので、文字列の有無では
        #    常に「当日分」と書く実装でも素通りする（実際に素通りした）。
        #    見出しを作っている三項演算子そのものに当てる。
        assert "_isToday ? '当日分' : '最新の開催日'" in html, \
            '日付が今日と一致するときだけ「当日分」と書くこと'
        # 端末のタイムゾーンに引きずられない実装であること。
        # ⚠ '9 * 3600 * 1000' だけだと無関係な既存行（最終実行時刻の表示）に
        #    当たって素通りする（実際に素通りした）。式そのものに当てる。
        assert 'new Date(Date.now() + 9 * 3600 * 1000)' in html

    def test_cumulative_block_says_it_is_cumulative(self):
        assert '📊 累計' in self._html()

    def test_unsettled_day_shows_waiting_not_a_rate(self):
        """結果待ちの日に的中率を出さないこと。"""
        html = self._html()
        assert 'ld.settled' in html
        assert '結果待ち' in html

    def test_daily_table_exists_with_dates(self):
        html = self._html()
        assert 'sa.daily' in html
        assert '開催日' in html


class TestRecommendedIsDayWide:
    """🟢 2026-11-08 ユーザー指示「その日全体からの推奨レース表示に変えてください」。

    それまで成績ページの推奨は「9〜11R 全体」の**入れ子**で、その日の推奨のうち
    9〜11R に入るものしか出ていなかった（実例 2026-11-08: 推奨5本中2本しか
    出ていない）。2026-11-04 に記事側（`scope.article_kind`）を
    「有料＝推奨・レース番号を問わない／無料＝9〜11R の推奨漏れ」に改めたのに、
    集計側が追従していなかったための食い違い。

    ここで固定するのは**どの集合を数えているか**であって数字ではない。
    """

    @staticmethod
    def _one_day(tmp_path):
        """同じ日に4パターンを置く。

            9R  信頼度70 → 推奨（9〜11R）        複勝のみ払戻
            3R  信頼度70 → 推奨（平場）          複勝＋単勝の払戻  ← 入れ子だと落ちる
            10R 信頼度50 → 9〜11R の推奨漏れ      複勝のみ払戻
            2R  信頼度40 → 記事にしない          複勝のみ払戻
        """
        conn = _db(tmp_path)
        rl = (1, 2, 3)
        d = '2026-11-08'
        _race(conn, '20261108_05_09', '東京', 9, 0.70, rl=rl,
              pays=_all_pays(rl, fukusho=130), date=d)
        _race(conn, '20261108_05_03', '東京', 3, 0.70, rl=rl,
              pays=_all_pays(rl, fukusho=140, tansho=320), date=d)
        _race(conn, '20261108_05_10', '東京', 10, 0.50, rl=rl,
              pays=_all_pays(rl, fukusho=150), date=d)
        _race(conn, '20261108_05_02', '東京', 2, 0.40, rl=rl,
              pays=_all_pays(rl, fukusho=160), date=d)
        return conn

    def test_latest_day_group_covers_the_whole_day(self, tmp_path):
        """🟢 2026-11-24 ユーザー指示「記事の対象レースに合わせて」。

        当日分の先頭は**記事に載せたレース**。平場（9〜11R以外）も落とさない。
        """
        sa = calc_scope_accuracy(self._one_day(tmp_path))
        g0 = sa['latest_day']['groups'][0]
        assert g0['label'] == '記事に載せたレース'
        # 2026-11-08 は旧規則なので 推奨2本（9R・平場3R）＋ 9〜11R の推奨漏れ1本
        assert g0['races'] == 3

        # 単勝の払戻を持つのは平場3Rだけ。ここが 1 なら平場が入っている
        tan = [b for b in g0['bets'] if b['type'] == '単勝'][0]
        assert tan['hit'] == 1 and tan['races'] == 1

    def test_latest_day_only_has_the_article_and_the_whole_day(self, tmp_path):
        sa = calc_scope_accuracy(self._one_day(tmp_path))
        labels = [g['label'] for g in sa['latest_day']['groups']]
        assert labels == ['記事に載せたレース', '全レース']
        g = {x['label']: x for x in sa['latest_day']['groups']}
        assert g['全レース']['races'] == 4

    def test_no_group_is_nested_under_the_main_races_any_more(self, tmp_path):
        """「うち推奨」という 9〜11R 入れ子のラベルが残っていないこと。"""
        sa = calc_scope_accuracy(self._one_day(tmp_path))
        for g in sa['groups'] + sa['latest_day']['groups']:
            assert 'うち推奨' not in g['label'], g['label']

    def test_cumulative_puts_the_recommended_group_first(self, tmp_path):
        sa = calc_scope_accuracy(self._one_day(tmp_path))
        labels = [g['label'] for g in sa['groups']]
        # 2026-11-24〜 先頭は「記事に載せたレース」（その日の規則で判定）、その次が推奨
        assert labels[0].startswith('記事に載せたレース')
        assert labels[1].startswith('推奨レース')
        assert labels.index('9〜11R の推奨漏れ') > 0
        g = {x['label'].strip(): x for x in sa['groups']}
        assert g[f'推奨レース（信頼度{scope.FLAT_MIN_CONF}以上）']['races'] == 2
        assert g['うち9〜11R']['races'] == 1
        assert g['うち平場（9〜11R以外）']['races'] == 1

    def test_groups_match_article_kind_race_by_race(self, tmp_path):
        """🔑 集計の分け方が `scope.article_kind` と一致すること。

        記事の振り分けと成績の集計が2箇所に分かれて静かにずれるのを防ぐ
        （2026-10-16「危険な人気馬」で同じ形の食い違いを踏んでいる）。
        """
        conn = self._one_day(tmp_path)
        confs = _axis_conf_map(conn)
        rows = conn.execute(
            'SELECT race_id, race_num FROM shadow_bets').fetchall()
        paid, free = set(), set()
        for r in rows:
            kind, _ = scope.article_kind(
                {'r': r['race_num'], 'conf': confs[r['race_id']]})
            if kind == scope.PAID:
                paid.add(r['race_num'])
            elif kind == scope.FREE:
                free.add(r['race_num'])
        assert paid == {9, 3} and free == {10}

        g = {x['label']: x for x in calc_scope_accuracy(conn)['latest_day']['groups']}
        assert g['記事に載せたレース']['races'] == len(paid) + len(free)
        # 累計側の推奨グループは従来どおり conf>=66 だけを数える
        cum = {x['label'].strip(): x for x in calc_scope_accuracy(conn)['groups']}
        assert cum[f'推奨レース（信頼度{scope.FLAT_MIN_CONF}以上）']['races'] == len(paid)

    def test_scope_races_counts_the_article_races(self, tmp_path):
        """🟢 2026-11-24: 「対象」は記事に載せたレースの本数。"""
        sa = calc_scope_accuracy(self._one_day(tmp_path))
        assert sa['latest_day']['scope_races'] == 3      # 9R・3R・10R（旧規則）
        g = {x['label']: x for x in sa['latest_day']['groups']}
        assert g['記事に載せたレース']['races'] == sa['latest_day']['scope_races']
        assert sa['daily'][0]['scope_races'] == sa['latest_day']['scope_races']

    def test_page_explains_that_recommended_is_day_wide(self):
        html = open(os.path.join(BASE, 'index.html'), encoding='utf-8').read()
        assert 'その日の全レースから拾います' in html
        assert '9〜11R の推奨漏れ' in html


def _decorate(conn, race_id, *, rl1, name=None, pop=None, place=None,
              cls=None, result=(None, None, None)):
    """表示用の列（馬名・人気・着順・クラス・1-2-3着）を本番と同じ列に入れる。

    `_race` は集計に要る最小限しか書かないので、一覧の表示に使う列だけ足す。
    """
    conn.execute(
        'UPDATE race_predictions SET horse_name=?, popularity=?, actual_place=? '
        'WHERE race_id=? AND horse_num=?', (name, pop, place, race_id, rl1))
    conn.execute(
        'UPDATE shadow_bets SET race_class=?, rl1_name=?, winner_num=?, '
        'second_num=?, third_num=? WHERE race_id=?',
        (cls, name, result[0], result[1], result[2], race_id))
    conn.commit()


class TestDayRaceList:
    """ユーザー依頼（2026-11-14）:「その日の全ての推奨レースをまとめた結果表示」。

    券種ごとの集計（groups）だけでは**どのレースが当たって、どのレースが
    外れたのか**が読めない。当日分カードにレース単位の行を出す。
    固定したいのは数字ではなく規則:

    1. その日の対象レース（推奨 ∪ 9〜11R）を**全部**出す。推奨が先。
    2. 行の払戻は集計と**同じ1つの実装**から作る（2026-11-10 に同じ量を
       2か所で数えて件数が食い違った再発防止）。
    3. ◎の馬名は `race_predictions` の軸行と `shadow_bets.rl1_num` が
       一致したときだけ出す（学習/推論パリティと同じ考え方）。
    """

    def _day(self, tmp_path):
        conn = _db(tmp_path)
        # 推奨（conf>=66）: 平場3R と 9R
        _race(conn, 'D_03', '東京', 3, 0.70, rl=(1, 2, 3),
              pays=_all_pays((1, 2, 3), tansho=270, fukusho=130),
              date='2026-11-14')
        _decorate(conn, 'D_03', rl1=1, name='アルファ', pop=1, place=1,
                  cls='新馬', result=(1, 5, 6))
        _race(conn, 'D_09', '京都', 9, 0.66, rl=(4, 5, 6),
              pays=_all_pays((4, 5, 6), fukusho=160, umaren=1180),
              date='2026-11-14')
        _decorate(conn, 'D_09', rl1=4, name='ブラボー', pop=2, place=2,
                  cls='3勝', result=(5, 4, 9))
        # 推奨漏れ（9〜11R で conf<66）
        _race(conn, 'D_10', '京都', 10, 0.50, rl=(7, 8, 9),
              pays=_all_pays((7, 8, 9)), date='2026-11-14')
        _decorate(conn, 'D_10', rl1=7, name='チャーリー', pop=3, place=9,
                  cls='OP', result=(2, 3, 11))
        # 対象外（平場で conf<66）
        _race(conn, 'D_04', '東京', 4, 0.50, rl=(1, 2, 3),
              pays=_all_pays((1, 2, 3)), date='2026-11-14')
        # 別の開催日
        _race(conn, 'P_09', '東京', 9, 0.80, rl=(1, 2, 3),
              pays=_all_pays((1, 2, 3), fukusho=120), date='2026-11-08')
        return conn

    def test_lists_every_recommended_race_of_the_day(self, tmp_path):
        races = calc_scope_accuracy(self._day(tmp_path))['latest_day']['race_list']
        assert sorted((r['venue'], r['num']) for r in races if r['rec']) \
            == [('京都', 9), ('東京', 3)]
        assert len(races) == 3          # 推奨2本 ＋ 推奨漏れ1本

    def test_rows_are_in_venue_and_race_order(self, tmp_path):
        """🟢 2026-11-24: 記事の対象だけが並ぶので、会場・レース番号の順にする。"""
        races = calc_scope_accuracy(self._day(tmp_path))['latest_day']['race_list']
        keys = [(r['venue'], r['num']) for r in races]
        assert keys == sorted(keys)

    def test_flat_race_below_the_threshold_is_not_listed(self, tmp_path):
        races = calc_scope_accuracy(self._day(tmp_path))['latest_day']['race_list']
        assert ('東京', 4) not in [(r['venue'], r['num']) for r in races]

    def test_does_not_mix_in_another_day(self, tmp_path):
        ld = calc_scope_accuracy(self._day(tmp_path))['latest_day']
        assert ld['date'] == '2026-11-14'
        assert all(r['date'] == '2026-11-14' for r in ld['race_list'])

    def test_row_carries_the_axis_and_the_finish(self, tmp_path):
        races = calc_scope_accuracy(self._day(tmp_path))['latest_day']['race_list']
        row = [r for r in races if (r['venue'], r['num']) == ('東京', 3)][0]
        assert row['axis'] == {'num': 1, 'name': 'アルファ', 'pop': 1, 'place': 1}
        assert row['result'] == [1, 5, 6]
        assert row['cls'] == '新馬'
        assert row['conf'] == 70

    def test_payouts_match_the_group_totals(self, tmp_path):
        """🔴 一覧と集計は同じ数でなければならない（別実装を作らない）。"""
        sa = calc_scope_accuracy(self._day(tmp_path))
        ld = sa['latest_day']
        g = {x['label']: x for x in ld['groups']}
        art = g['記事に載せたレース']
        rows = list(ld['race_list'])
        for b in art['bets']:
            paid = [r['pays'][b['type']] for r in rows]
            assert b['hit'] == sum(1 for p in paid if p)
            assert b['na'] == sum(1 for p in paid if p is None)
            if b['roi'] is not None:
                assert round(sum(p for p in paid if p)
                             / (b['races'] * 100) * 100, 1) == b['roi']

    def test_unevaluable_is_none_not_zero(self, tmp_path):
        """払戻表そのものが無い券種は × ではなく評価不能（—）。"""
        conn = _db(tmp_path)
        _race(conn, 'E_09', '東京', 9, 0.70, rl=(1, 2, 3),
              pays={'tansho': {'1': 200}}, date='2026-11-14')
        _decorate(conn, 'E_09', rl1=1, name='デルタ', pop=1, place=1)
        row = calc_scope_accuracy(conn)['latest_day']['race_list'][0]
        assert row['pays']['単勝'] == 200
        assert row['pays']['ワイド'] is None

    def test_axis_name_is_dropped_when_the_two_tables_disagree(self, tmp_path):
        """軸の馬番が食い違う回に、別の馬の名前を出さない。"""
        conn = _db(tmp_path)
        _race(conn, 'F_09', '東京', 9, 0.70, rl=(1, 2, 3), date='2026-11-14')
        _decorate(conn, 'F_09', rl1=1, name='エコー', pop=1, place=1)
        conn.execute("UPDATE shadow_bets SET rl1_num=9 WHERE race_id='F_09'")
        conn.commit()
        row = calc_scope_accuracy(conn)['latest_day']['race_list'][0]
        assert row['axis']['num'] == 9
        assert row['axis']['place'] is None      # 別の馬の着順を出さない
        assert row['axis']['pop'] is None

    def test_recent_list_uses_the_same_row_shape(self, tmp_path):
        sa = calc_scope_accuracy(self._day(tmp_path))
        assert set(sa['recent'][0]) == set(sa['latest_day']['race_list'][0])

    def test_source_builds_both_lists_from_one_helper(self):
        src = open(os.path.join(BASE, 'scripts', 'generate_stats.py'),
                   encoding='utf-8').read()
        assert src.count('def _race_row(') == 1
        assert src.count('_race_row(') >= 3        # 定義 ＋ 当日分 ＋ 直近

    def test_day_race_count_is_still_a_number(self, tmp_path):
        """🔴 `latest_day.races` は**その日のレース数**（カードの見出し）。
        一覧はここに入れない（2026-11-14 に一度上書きして既存テストが落ちた）。"""
        ld = calc_scope_accuracy(self._day(tmp_path))['latest_day']
        assert ld['races'] == 4                  # 対象外の平場も含めた全レース
        assert isinstance(ld['race_list'], list)

    def test_page_renders_the_per_race_table(self):
        html = open(os.path.join(BASE, 'index.html'), encoding='utf-8').read()
        assert '記事に載せたレースの結果' in html
        assert 'ld.race_list' in html
        assert 'ld.scope_races' in html


class TestArticleScopeFollowsTheRuleOfThatDay:
    """🟢 2026-11-24 ユーザー指示「記事の対象レースに合わせて」。

    当日分カード・日別・直近一覧の「対象」は**記事に載せたレース**。
    🔴 規則は開催日で切り替える（`scope.article_ids_for_day`）。
       2026-11-21 以降 = 各場11R ＋ 平場の信頼度上位2本（`day_selection`）
       それより前      = 推奨（conf>=66）∪ 9〜11R（`article_kind(race)`）
    過去の開催日を今日の規則で塗り替えると「この日はどのレースを出したか」が嘘になる。
    """

    @staticmethod
    def _day(tmp_path, date):
        """同じ構成の1開催日を、日付だけ変えて作る。

            11R 信頼度50 → 新規則では無料（11Rは必ず出す）/ 旧規則でも 9〜11R
            12R 信頼度64 → 新規則では平場1位で無料 / 旧規則では対象外
            10R 信頼度40 → 新規則では平場に入れず対象外 / 旧規則では 9〜11R
            2R  信頼度62 → 新規則では平場2位で無料 / 旧規則では対象外
        """
        conn = _db(tmp_path)
        rl = (1, 2, 3)
        for num, conf in ((11, 0.50), (12, 0.64), (10, 0.40), (2, 0.62)):
            _race(conn, f"{date.replace('-', '')}_05_{num:02d}", '東京', num,
                  conf, rl=rl, pays=_all_pays(rl, fukusho=130), date=date)
        return conn

    def test_new_rule_from_2026_11_21(self, tmp_path):
        ld = calc_scope_accuracy(self._day(tmp_path, '2026-11-21'))['latest_day']
        assert sorted(r['num'] for r in ld['race_list']) == [2, 11, 12]
        assert ld['scope_races'] == 3

    def test_old_rule_before_that(self, tmp_path):
        ld = calc_scope_accuracy(self._day(tmp_path, '2026-11-20'))['latest_day']
        assert sorted(r['num'] for r in ld['race_list']) == [10, 11]
        assert ld['scope_races'] == 2

    def test_the_cutoff_lives_in_scope_not_in_stats(self):
        """🔴 判定を2箇所に書かない（記事と成績が静かに食い違う）。"""
        src = open(os.path.join(BASE, 'scripts', 'generate_stats.py'),
                   encoding='utf-8').read()
        assert 'article_ids_for_day' in src
        assert scope.DAY_RULE_FROM not in src   # 閾値日を2箇所に書かない
        assert 'day_selection(' not in src      # 規則そのものを呼び直さない

    def test_recent_list_follows_the_same_rule(self, tmp_path):
        conn = self._day(tmp_path, '2026-11-21')
        for num, conf in ((11, 0.50), (12, 0.64), (10, 0.40), (2, 0.62)):
            _race(conn, f'20261120_05_{num:02d}', '東京', num, conf,
                  rl=(1, 2, 3), pays=_all_pays((1, 2, 3), fukusho=130),
                  date='2026-11-20')
        sa = calc_scope_accuracy(conn)
        got = {(r['date'], r['num']) for r in sa['recent']}
        assert got == {('2026-11-21', 2), ('2026-11-21', 11), ('2026-11-21', 12),
                       ('2026-11-20', 10), ('2026-11-20', 11)}


class TestShownBets:
    """実際に出した買い目（朝の版）の集計（2026-11-24）。"""

    def _db(self, tmp_path):
        import sqlite3
        c = _db(tmp_path)
        c.row_factory = None
        rows = [
            # 1レース目: 三連複13点のうち1点だけ当たり 4,470円
            *[('2026-11-23', 'R1', '東京', 11, 'morning', 'sanrenpuku', f'1-2-{n}', 100, 1 if n == 3 else 0,
               4470 if n == 3 else 0) for n in range(3, 16)],
            ('2026-11-23', 'R1', '東京', 11, 'morning', 'tansho', '1', 100, 0, 0),
            # 2レース目: 全部外れ
            ('2026-11-23', 'R2', '東京', 5, 'morning', 'tansho', '4', 100, 0, 0),
            # 未決済は数えない
            ('2026-11-23', 'R3', '東京', 6, 'morning', 'tansho', '4', 100, -1, 0),
            ('2026-11-23', 'R1', '東京', 11, 'article_aggr', 'sanrentan', '2-1-3', 100, 1, 9000),
        ]
        c.executemany('INSERT INTO displayed_bets (date, race_id, racecourse, race_num, snapshot, bet_type, combo, '
                      'amount, is_hit, payout) VALUES (?,?,?,?,?,?,?,?,?,?)', rows)
        c.commit()
        c.row_factory = sqlite3.Row
        return c

    def test_race_level_hit_and_real_money(self, tmp_path):
        from scripts.generate_stats import calc_shown_bets
        sb = calc_shown_bets(self._db(tmp_path))
        app = [s for s in sb['sources'] if s['key'] == 'morning'][0]['groups'][0]
        assert app['races'] == 2 and app['hit'] == 1          # R3 は未決済で数えない
        assert app['invest'] == 1500 and app['payout'] == 4470
        trio = [b for b in app['bets'] if b['type'] == '三連複'][0]
        assert trio['hit'] == 1 and trio['races'] == 1 and trio['points_per_race'] == 13
        aggr = [s for s in sb['sources'] if s['key'] == 'article_aggr'][0]['groups'][0]
        assert aggr['hit'] == 1 and aggr['bets'][0]['type'] == '三連単'
