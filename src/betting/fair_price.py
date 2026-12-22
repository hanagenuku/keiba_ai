"""単勝オッズだけから他券種の「公正価格」を出す（割引 Harville・Benter 1994）。

🔴 **このモジュールは予測モデルを1つも import しない。** 入力は単勝オッズ盤だけ。
   AI の確率・`rl_rank`・`conf`・rating を混ぜた瞬間に「AI vs 市場」の検証に
   戻ってしまい、それは既に終わっている（市場のみ 0.8041 → 全特徴量 0.8050・08-17）。
   ここで測りたいのは「効率的な市場 vs 効率の劣る市場」である。

何をするか
----------------------------------------------------------------
1. 単勝オッズ → 市場勝率（穴馬バイアスを β で補正）
2. 割引 Harville で着順の確率を**厳密に**出す（モンテカルロは使わない）
3. 券種ごとの公正確率と公正オッズ（控除率込み）

文献
----------------------------------------------------------------
- Hausch, Ziemba & Rubinstein (1981): 単勝市場はほぼ効率的。単勝オッズから
  複勝の公正価格を作り、割安なときだけ買うテクニカル方式で利益が出た。
- Benter (1994): 素の Harville は2着・3着で本命を過大評価する。
  指数 λ2 < 1 / λ3 < 1 で割り引くと当てはまりが良くなる。

⚠ 回収率が上がる根拠はまだ無い。これは価格を作る**物差し**であって、
  儲かる戦略ではない。較正は `xpool/CRITERIA_CALIB.md`、
  実戦の測定は `xpool/CRITERIA_XPOOL.md` で別に事前登録する。
"""

import math

# ── JRA の券種別控除率 ────────────────────────────────────────────────
# 出典: JRA「券種別の払戻率」https://www.jra.go.jp/kouza/baken/index.html
#       （2026年6月7日以降適用・2026-12-09 に確認）。
#       控除率 = 100% − 設定払戻率。
#
# 🔴 同じ値が3箇所に分かれている（`payout_estimator._TAKEOUT` /
#    `pl_exact.TAKEOUT` / ここ）。**しかも他の2つは JRA と食い違っている**:
#      ・`payout_estimator._TAKEOUT`: exacta 0.225（正 0.25）/ trio 0.225（正 0.25）
#      ・`pl_exact.TAKEOUT`:          trio 0.225（正 0.25）
#    どちらも本番の「推定配当」の表示に使われているので、ここでは直さない
#    （表示の数字が動く変更は測定と確認が要る）。報告済み・2026-12-09。
#    このモジュールだけが JRA 公式の値を持つ。
TAKEOUT = {
    'tansho':     0.200,   # 単勝     払戻率 80.00%
    'fukusho':    0.200,   # 複勝     払戻率 80.00%
    'umaren':     0.225,   # 馬連     払戻率 77.50%
    'wide':       0.225,   # ワイド   払戻率 77.50%
    'umatan':     0.250,   # 馬単     払戻率 75.00%
    'sanrenpuku': 0.250,   # 三連複   払戻率 75.00%
    'sanrentan':  0.275,   # 三連単   払戻率 72.50%
}

# 素の Harville（割引なし）。Step 2 の較正で動かす。
DEFAULT_BETA = 1.0
DEFAULT_LAMBDA2 = 1.0
DEFAULT_LAMBDA3 = 1.0

# ── 払戻の成立条件（🔴 実データで確かめた・2026-12-09） ────────────────
# `race_dividends` × `races.num_horses` を数えると:
#
#   頭数      複勝の払戻数   ワイドの払戻数
#   5・6・7      **2.00**       **3.00**
#   8 以上       3.00           3.00
#
# 🔴 **ワイドは頭数に関係なく常に3組**（5・6・7頭でも 3.00）。
#    指示書の「ワイドと複勝は8頭立て以上だけ」は**ワイドについては誤り**で、
#    `wide_book.MIN_FIELD_SIZE = 8` は**複勝の3着払いの下限**である。
#    7頭立ての実例: 20260704_02_12（複勝は 4・6 の2つ、ワイドは 3-4・3-6・4-6 の3つ）。
# ⚠ ワイドの払戻が無い4レースの頭数は 8・12・13・16 で、頭数の規則ではなく
#    取得漏れ（`xpool/INVENTORY.md` §1 の −39レース）。
MIN_FIELD_SIZE_FUKUSHO_3RD = 8   # 複勝が3着払いになる下限（未満は2着払い）
MIN_FIELD_SIZE_FUKUSHO = 5       # 複勝が発売される下限（4頭以下は発売なし）
MIN_FIELD_SIZE_WIDE = 3          # ワイドは3頭いれば3組できる

# 3着までを使う券種
_BET_TYPES = ('tansho', 'fukusho', 'umaren', 'wide', 'umatan',
              'sanrenpuku', 'sanrentan')


def market_win_probs(odds_map, beta=DEFAULT_BETA):
    """単勝オッズ → 市場勝率。β>1 で本命寄りに補正（穴馬バイアス）。

        q_i = (1/o_i) / Σ(1/o_j)        素の市場勝率（控除込みを1に正規化）
        p_i ∝ q_i ** beta               Σp = 1 に再正規化

    🔴 オッズが無い / 0以下の馬番は**取消とみなして落とす**。
       `odds_snapshots` の `is_scratched` は chokuzen では全行 0 なので
       （`xpool/INVENTORY.md` §2）、盤に無いことだけが取消の手がかりである。

    🔴 **出走しなかった馬を盤から外さないこと**（2026-12-22 に測って確定）。
       JRAのオッズページには取消馬の行が**オッズ付きで残る**（2026-12-20
       中山12R の馬番2は単勝55.0倍、12-13 中京2R の馬番13 は単勝7.2倍）。
       「分母に入って歪むから外す」は**間違い**だった。外すと盤が壊れる:

           単勝Σ（72レース）  込み 1.2687 → 外すと 1.2467（中央値）
           最悪の1レース        1.2690 → **0.9565**（Σ<1 はありえない）

       込みの 1.2687 は控除20%の正常な値そのもので、**あのオッズは「その馬を
       含むプール」が付けた値**である。外して正規化すると、存在しなかった盤の
       確率になる。非出走馬は締切の1〜2分前まで盤に載っていた（33/33頭）。

       直すべきは決済のほう: 非出走馬を含む馬券は JRA では**返還**される。
       `race_dividends` に行が無いので 0円＝全損として数えていた
       （ROI を下振れさせる。Step 4 の実測で +0.20〜+0.63pt）。
       `xpool/eval_xpool.py` の `_refunded()` を参照。

    返り値: {馬番: 勝率}。入力が空なら {}。
    """
    pairs = [(int(n), float(o)) for n, o in odds_map.items()
             if o is not None and float(o) > 0.0]
    if not pairs:
        return {}
    inv = [(n, 1.0 / o) for n, o in pairs]
    s = sum(v for _, v in inv)
    if s <= 0:
        return {}
    q = [(n, v / s) for n, v in inv]
    if beta == 1.0:
        return dict(q)
    pw = [(n, x ** float(beta)) for n, x in q]
    t = sum(v for _, v in pw)
    if t <= 0:
        return {}
    return {n: v / t for n, v in pw}


def _pow_list(p, lam):
    return [x ** lam for x in p]


def fair_probabilities(odds_map, beta=DEFAULT_BETA,
                       lam2=DEFAULT_LAMBDA2, lam3=DEFAULT_LAMBDA3,
                       bet_types=None):
    """券種ごとの公正確率を厳密に出す（MC を使わない）。

    割引 Harville:

        P(1着=i, 2着=j, 3着=k)
            = p_i · (p_j^λ2 / Σ_{m≠i} p_m^λ2) · (p_k^λ3 / Σ_{m≠i,j} p_m^λ3)

    λ2 = λ3 = 1 が素の Harville で、そのとき
    `pl_exact.weights_from_win_odds` → `_p_order` と厳密に一致する。

    🔑 入れ子の正規化が各段で1になるので、**λ2・λ3 がどんな値でも**
       3連単の全組の和は厳密に 1 になる（和が1なのは割引版でも保証される）。

    返り値の形（`pl_exact._ticket_probs` と同じ作法）:
        {'tansho': {num: p}, 'fukusho': {num: p},
         'umaren': {(a,b): p}, 'wide': {(a,b): p}, 'umatan': {(a,b): p},
         'sanrenpuku': {(a,b,c): p}, 'sanrentan': {(a,b,c): p}}
      ・`umaren` / `wide` / `sanrenpuku` のキーは**昇順のタプル**（順不同）
      ・`umatan` のキーは **(1着, 2着)** の順序つき
      ・`sanrentan` のキーは **(1着, 2着, 3着)** の順序つき

    🔴 払戻の成立条件（実データで確認・モジュール冒頭の表）:
       ・`fukusho` は 5〜7頭で **2着内**、8頭以上で **3着内**、4頭以下は空
       ・`wide` は **頭数に関係なく3着までの3組**（3頭以上なら返す）
    """
    want = tuple(bet_types) if bet_types else _BET_TYPES
    out = {bt: {} for bt in want}

    pm = market_win_probs(odds_map, beta)
    nums = sorted(pm)
    n = len(nums)
    if n == 0:
        return out
    p = [pm[x] for x in nums]

    if 'tansho' in out:
        out['tansho'] = {nums[i]: p[i] for i in range(n)}
    if n < 2:
        return out

    lam2 = float(lam2)
    lam3 = float(lam3)
    a2 = _pow_list(p, lam2)
    s2 = sum(a2)

    # 2着の条件つき確率 c2[i][j] = p_j^λ2 / Σ_{m≠i} p_m^λ2
    c2 = []
    for i in range(n):
        d = s2 - a2[i]
        c2.append([(a2[j] / d if (d > 0 and j != i) else 0.0) for j in range(n)])

    # 1-2着（馬単・馬連・7頭以下の複勝）
    fuku_2nd = ('fukusho' in out
                and MIN_FIELD_SIZE_FUKUSHO <= n < MIN_FIELD_SIZE_FUKUSHO_3RD)
    in2 = [0.0] * n
    if 'umatan' in out or 'umaren' in out or fuku_2nd:
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                pr = p[i] * c2[i][j]
                if 'umatan' in out:
                    out['umatan'][(nums[i], nums[j])] = pr
                if 'umaren' in out:
                    k = (nums[i], nums[j]) if nums[i] < nums[j] else (nums[j], nums[i])
                    out['umaren'][k] = out['umaren'].get(k, 0.0) + pr
                if fuku_2nd:
                    in2[i] += pr
                    in2[j] += pr
    if fuku_2nd:
        out['fukusho'] = {nums[i]: in2[i] for i in range(n)}

    # 3着まで要るか
    fuku_3rd = 'fukusho' in out and n >= MIN_FIELD_SIZE_FUKUSHO_3RD
    wide_ok = 'wide' in out and n >= MIN_FIELD_SIZE_WIDE
    need3 = n >= 3 and (fuku_3rd or wide_ok
                        or 'sanrenpuku' in out or 'sanrentan' in out)
    if 'fukusho' in out and n < MIN_FIELD_SIZE_FUKUSHO:
        out['fukusho'] = {}
    if 'wide' in out and not wide_ok:
        out['wide'] = {}
    if not need3:
        return out

    a3 = _pow_list(p, lam3)
    s3 = sum(a3)
    in3 = [0.0] * n                      # P(その馬が3着内)

    for i in range(n):
        for j in range(n):
            if j == i:
                continue
            pij = p[i] * c2[i][j]
            if pij <= 0.0:
                continue
            d3 = s3 - a3[i] - a3[j]
            if d3 <= 0:
                continue
            for k in range(n):
                if k == i or k == j:
                    continue
                pr = pij * (a3[k] / d3)
                if pr <= 0.0:
                    continue
                if 'sanrentan' in out:
                    out['sanrentan'][(nums[i], nums[j], nums[k])] = pr
                if 'sanrenpuku' in out:
                    key = tuple(sorted((nums[i], nums[j], nums[k])))
                    out['sanrenpuku'][key] = out['sanrenpuku'].get(key, 0.0) + pr
                if fuku_3rd:
                    # 🔴 3着内なのは i・j・k の**3頭すべて**。1着だけ足すと
                    #    和が 3 ではなく 1 になる（2026-12-09 に実際に踏んだ）。
                    in3[i] += pr
                    in3[j] += pr
                    in3[k] += pr
                if wide_ok:
                    # 順序つき3つ組ごとに、その3頭から作れる3組へ pr を足す。
                    # 🔴 ここで pr/3 にすると和が 3 ではなく 1 になる（同上）。
                    for x, y in ((i, j), (i, k), (j, k)):
                        key = (nums[x], nums[y]) if nums[x] < nums[y] else (nums[y], nums[x])
                        out['wide'][key] = out['wide'].get(key, 0.0) + pr

    if fuku_3rd:
        out['fukusho'] = {nums[i]: in3[i] for i in range(n)}
    return out


def fair_odds(odds_map, beta=DEFAULT_BETA,
              lam2=DEFAULT_LAMBDA2, lam3=DEFAULT_LAMBDA3,
              bet_types=None, min_prob=1e-9):
    """公正オッズ = (1 − 控除率) / 公正確率。

    ⚠ 丸めも床も張らない。`pl_exact.exact_payouts_from_win_odds` は
      JRA の払戻に合わせて `max(1.0, round(x, 1))` にしているが、
      ここは**比較のための価格**なので生の値を返す
      （丸めると R = 実オッズ / 公正オッズ に系統誤差が入る）。
    """
    probs = fair_probabilities(odds_map, beta, lam2, lam3, bet_types)
    out = {}
    for bt, d in probs.items():
        t = TAKEOUT[bt]
        out[bt] = {k: (1.0 - t) / v for k, v in d.items() if v > min_prob}
    return out


def finish_log_likelihood(odds_map, finish, beta=DEFAULT_BETA,
                          lam2=DEFAULT_LAMBDA2, lam3=DEFAULT_LAMBDA3):
    """実際の1〜3着の対数尤度（Step 2 の較正の目的関数）。

    `finish` = (1着の馬番, 2着の馬番, 3着の馬番)。
    盤に無い馬番が混ざっていたら None を返す（そのレースは使えない）。
    """
    pm = market_win_probs(odds_map, beta)
    if len(pm) < 3:
        return None
    try:
        f = [int(x) for x in finish[:3]]
    except (TypeError, ValueError):
        return None
    if len(set(f)) != 3 or any(x not in pm for x in f):
        return None

    nums = sorted(pm)
    idx = {x: i for i, x in enumerate(nums)}
    p = [pm[x] for x in nums]
    a2 = _pow_list(p, float(lam2))
    a3 = _pow_list(p, float(lam3))
    i, j, k = (idx[x] for x in f)

    d2 = sum(a2) - a2[i]
    d3 = sum(a3) - a3[i] - a3[j]
    if d2 <= 0 or d3 <= 0:
        return None
    pr = p[i] * (a2[j] / d2) * (a3[k] / d3)
    if pr <= 0.0:
        return None
    return math.log(pr)
