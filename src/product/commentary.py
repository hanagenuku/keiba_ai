"""事実 → 自然文。**事実が無ければ書かない。**

🔴 このモジュールが守る最重要ルール（`biz/PHASE4_DESIGN.md` §0①）:
存在しない陣営コメント・調教・パドックを作らない。書けるのは
`facts.build_facts()` が history.db と latest.json から実際に取り出した値だけ。

そのため文の組み立ては「事実があればその節を足す」方式にしてある。
事実が1つも無ければ「過去の実績から書けることが無い」旨をそのまま書く
（もっともらしい文章を作らない）。

🔴 禁止語をモジュール定数として持ち、テストで「生成文に絶対に現れない」ことを固定する。
将来テンプレートを増やしたときに、うっかり推測を混ぜたら落ちる。
"""

import re

# 生成文に現れてはいけない表現。いずれも「こちらが取得経路を持っていない情報」を
# 指すもので、出てきた時点で推測を書いたことになる。
#
# ⚠ 正規表現で持つ。素の部分一致にすると「調教師」（trainer・実データで持っている）が
#    「調教」に引っかかって誤検知する。
FORBIDDEN_PATTERNS = (
    r'陣営',
    r'厩舎コメント',
    r'関係者',
    r'談話',
    r'調教(?!師)',      # 調教タイムは持っていない。調教師名は持っている
    r'追い切り',
    r'坂路',
    r'ウッド',
    r'馬なり',
    r'パドック',
    r'気配',
    r'仕上がり',
    r'とのこと',
    r'と話して',
)

_FORBIDDEN_RE = tuple((p, re.compile(p)) for p in FORBIDDEN_PATTERNS)

_STYLE_NOTE = {
    '逃げ': 'ハナを取れれば持ち味を出せる',
    '先行': '前めの位置を取れれば力を出せる',
    '差し': '流れが速くなれば末脚を生かせる',
    '追込': '前が止まる展開になれば浮上の余地がある',
}


def _fmt_odds(v):
    try:
        return f'{float(v):.1f}倍'
    except (TypeError, ValueError):
        return None


#: 内訳のカテゴリ名のうち、そのままでは読者に通じないものだけ言い換える。
#: 🔴 中身は変えない（列の対応を変えたら記事と本番がずれる）。
_ABILITY_LABEL = {
    'web指数': 'web公開の能力指数',
}


def ability_note(horse):
    """AI単独評価（市場を見ない能力評価）の内訳を1文にする。

    読むのは `latest.json` の `ability_breakdown`（カテゴリ別の寄与）。
    すでに本番が出している値をそのまま並べるだけで、新しい計算はしない。

    🔴 寄与はモデル内部の値（対数オッズの足し引き）で、確率でも配当でもない。
       「このカテゴリがプラスだから儲かる」とは書かない。
    🔴 カテゴリ名はレース前に手に入るものだけ（騎手・厩舎・血統・枠順・
       過去走の成績）。調教・パドック・陣営の話は元データに無いので出てこない。
    """
    bd = (horse or {}).get('ability_breakdown') or []
    items = []
    for b in bd:
        if not isinstance(b, dict):
            continue
        cat, con = b.get('category'), b.get('contrib')
        if cat == '基準値' or not isinstance(con, (int, float)):
            continue
        items.append((str(cat), float(con)))
    if not items:
        return ''
    items = [(_ABILITY_LABEL.get(c, c), v) for c, v in items]
    items.sort(key=lambda x: -x[1])
    plus = [x for x in items if x[1] >= 0.01][:3]
    minus = [x for x in items if x[1] <= -0.01][-2:]
    bits = []
    if plus:
        bits.append('評価を押し上げているのは'
                    + '・'.join(f'{c}（+{v:.2f}）' for c, v in plus))
    if minus:
        bits.append('差し引かれているのは'
                    + '・'.join(f'{c}（{v:.2f}）' for c, v in sorted(minus, key=lambda x: x[1])))
    if not bits:
        return ''
    return '評価の内訳では、' + '、'.join(bits) + '。'


def horse_comment(horse, facts, race):
    """1頭ぶんの見解。事実のある節だけを連ねる。"""
    parts = []
    # 騎手名は JRA から来た固有名詞なので禁止表現の判定から外す
    _jc = facts.get('jockey_change') or {}
    _nm = (horse.get('name'), _jc.get('from'), _jc.get('to'))

    # --- 順位の関係（latest.json の実値。ここは必ず書ける） ----------------
    rl = horse.get('rl_rank')
    solo = horse.get('solo_rank')
    fit = horse.get('fit_rank')
    pop = horse.get('pop')
    rank_bits = []
    if isinstance(rl, int) and rl < 99:
        rank_bits.append(f'AI評価（市場を含む）は{rl}位')
    if isinstance(solo, int) and solo < 99:
        rank_bits.append(f'市場を見ないAI単独の評価では{solo}位')
    if isinstance(fit, int) and fit < 99:
        rank_bits.append(f'今回条件への適性は{fit}位')
    if isinstance(pop, int) and pop < 99:
        rank_bits.append(f'市場は{pop}番人気に置いている')
    if rank_bits:
        parts.append('、'.join(rank_bits) + '。')

    # 🟢 2026-11-23 ユーザー添削「全般に評価の文章が薄すぎる」。
    #    すでに本番が持っているカテゴリ別の寄与を1文足す（新しい計算はしない）。
    _ab = ability_note(horse)
    if _ab:
        parts.append(_ab)

    # 市場を見ないAIと市場のズレ。
    # 🔴 「AIが市場より高く評価している馬を狙う」方向は3回測って否定されている
    #    （EV>=1.0 は回収 57.9% / AI強気+3以上は複勝率 12.7% / corr(gap,誤差) = −0.1213）。
    #    だから「狙い目」とは書かず、情報として出したうえで注意を添える。
    if isinstance(solo, int) and isinstance(pop, int) and solo < 99 and pop < 99:
        d = pop - solo
        if d >= 3:
            parts.append('市場の評価より、市場を見ないAIの評価のほうが上。'
                         'ただし過去の検証では、AIが市場より高く評価した側に賭けても'
                         '回収率は改善しなかったため、狙い目としては扱わない。')
        elif d <= -3:
            parts.append('市場の評価のほうが、市場を見ないAIの評価より上。'
                         'AIが見ている範囲では市場ほど高くは評価できない。')

    # 能力と適性のズレ（§5 の読みどころ）
    if isinstance(solo, int) and isinstance(fit, int) and solo < 99 and fit < 99:
        gap = fit - solo
        if gap >= 3:
            parts.append('能力の評価は上位だが、今回の条件への適性はそれより下。'
                         '力を出しきれるかは条件面がどう出るか次第。')
        elif gap <= -3:
            parts.append('総合的な能力より、今回の条件への適性が上に出ている。'
                         'この条件なら能力上位馬を逆転する余地がある。')
        elif abs(gap) <= 1:
            parts.append('能力と今回条件への適性が一致しており、扱いやすい。')

    # 🔴 「履歴を読めていない」と「本当に初出走」を区別する。
    #    `build_facts()` は history.db を引けたときだけ `n_past_runs` を作る。
    #    キーが無い状態（LFS実体が無い等で conn=None だった）を 0 と同じに扱うと、
    #    キャリアのある馬にまで「初出走」と書いてしまう＝商品に嘘が載る（§20）。
    n_past = facts.get('n_past_runs')
    if n_past is None:
        return _join(parts, names=_nm)
    if n_past == 0:
        parts.append('初出走のため、過去の実績から書けることはない。')
        return _join(parts, names=_nm)

    # --- 近走の安定感 -----------------------------------------------------
    if facts.get('placed_streak'):
        parts.append(f"直近{facts['placed_streak']}戦は続けて3着以内に入っており、"
                     '近走の安定感は高い。')
    elif facts.get('last_lost_but_good_agari'):
        pass  # 下の「着外だが末脚は評価」で前走に触れるので二重に書かない
    elif facts.get('last_place'):
        p = facts['last_place']
        if p <= 3:
            parts.append(f'前走は{p}着。')
        else:
            td = facts.get('last_time_diff')
            if td is not None and td <= 0.5:
                parts.append(f'前走は{p}着だったが着差は{td:.1f}秒で、'
                             '大きく崩れたわけではない。')
            else:
                parts.append(f'前走は{p}着。')

    # --- 着外だが末脚は評価（2026-08-18 で市場残差 +0.87〜1.18pt と実測） ---
    if facts.get('last_lost_but_good_agari'):
        f = facts['last_lost_but_good_agari']
        parts.append(f"前走は{f['place']}着だが上がり3Fは{f['agari_rank']}位で、"
                     '内容そのものは悪くない。')

    # --- 末脚 -------------------------------------------------------------
    elif facts.get('agari_top3'):
        a = facts['agari_top3']
        line = f"直近{a['of']}走のうち{a['count']}走で上がり3F上位3位以内。"
        if a['count'] >= 3:
            line += '末脚は安定して使えている。'
        parts.append(line)

    # --- 距離の変化 -------------------------------------------------------
    if facts.get('dist_change'):
        d = facts['dist_change']
        if d['direction'] == '延長':
            parts.append(f"前走の{d['from']}mから{d['to']}mへの距離延長。"
                         '追走に余裕を持てるかが鍵。')
        else:
            parts.append(f"前走の{d['from']}mから{d['to']}mへの距離短縮。"
                         'より速い流れへの対応が問われる。')

    # --- 芝ダ替わり -------------------------------------------------------
    if facts.get('surface_change'):
        s = facts['surface_change']
        parts.append(f"前走の{s['from']}から{s['to']}への替わり。")

    # --- コース替わり -----------------------------------------------------
    if facts.get('venue_change'):
        vc = facts['venue_change']
        past_venues = {r.get('racecourse') for r in facts.get('past_runs', [])}
        if vc['to'] in past_venues:
            parts.append(f"{vc['to']}は経験がある。")
        else:
            parts.append(f"前走の{vc['from']}から{vc['to']}へ。当コースは初。")

    # --- 脚質 -------------------------------------------------------------
    if facts.get('style'):
        st = facts['style']
        note = _STYLE_NOTE.get(st)
        parts.append(f'脚質は{st}。' + (note + '。' if note else ''))

    # --- 道悪 -------------------------------------------------------------
    if facts.get('heavy_record'):
        h = facts['heavy_record']
        if h['placed'] >= 1:
            parts.append(f"道悪は{h['runs']}走で{h['placed']}回3着以内。")
        elif h['runs'] >= 2:
            parts.append(f"道悪は{h['runs']}走して3着以内が無い。")

    # --- 市場の見立てを超えた走り -----------------------------------------
    if facts.get('beat_market'):
        b = facts['beat_market']
        if b['count'] >= 2:
            parts.append(f"直近{b['of']}走のうち{b['count']}走で人気以上に走っている。")

    # --- 休養 -------------------------------------------------------------
    gap = facts.get('days_since_last')
    if isinstance(gap, int):
        if gap >= 180:
            parts.append(f'前走から{gap}日空いており、久々の一戦。')
        elif gap <= 14:
            parts.append(f'前走から{gap}日での連戦。')

    # --- 騎手替わり -------------------------------------------------------
    if facts.get('jockey_change'):
        j = facts['jockey_change']
        parts.append(f"騎手は{j['from']}から{j['to']}へ乗り替わり。")

    return _join(parts, names=_nm)


# ---------------------------------------------------------------------------
# 根拠（§9）。2026-10-15 にユーザーが「軸に選ぶ馬の根拠と危険な人気馬の根拠は
# 読者が一番欲しい情報」と明言したので、毎レース必ず書く固定文として持つ。
#
# 🔴 ここに書く数字は CLAUDE.md に実測として残っているものだけ。
#    盛らない。測っていない数字を足さない。
# ---------------------------------------------------------------------------

#: ◎ をその馬にした根拠。`axis_basis()` が信頼度の数字を差し込んで返す。
AXIS_BASIS_HEAD = (
    '**◎にした根拠**：このレースでAIの総合評価（過去走の実データ＋市場のオッズ）が'
    '1位だった馬です。下の比較表は「能力（市場を見ないAI単独）」「今回条件への適性」'
    '「市場人気」を分けて並べてあるので、◎の評価が何に支えられているかが読めます。'
)

#: 信頼度の読み方。
#: 🔴 2026-12-07 に文面を直した。それまで「0.65を超えた帯は予測0.758に対し実測0.566
#:    （＝過信）」と**断定**していたが、`conf/RESULTS_CONF_SCALE.md` §2 の測定で
#:    **ずれの向きは期間で逆転する**と分かった（`conf>=70` の帯は学習期 +23.3pt の
#:    過信 / 検証期 −7.6pt の過小。差 30.9pt は約4.5σ）。
#:    2026-08-20 の 0.758/0.566 は**夏の窓の数字**で、恒常的な性質ではない。
#:    → 向きを断定せず「ずれるし、向きは時期で変わる」と書く。
#: ⚠ 判別力（当てやすいレースを見分ける力）の方は別の量で、今回の測定では動いていない。
# 🔴 2026-12-19 ユーザー決定（案②）: **conf を「確率」と呼ぶのをやめる。**
#    12-07 の測定で、水準は実測とずれ**向きが時期で逆転する**（学習期 +3.0pt の
#    過信 / 検証期 −7.2pt の過小）一方、順位（AUC）は正しく、単調変換では
#    ◎・印・買い目・推奨の並びは**厳密に0件**しか変わらないと分かっている
#    （`conf/RESULTS_CONF_SCALE.md`）。つまり数字を動かす理由は無く、
#    誤解の原因は「70 = 70%」と読めてしまう**名乗り方**のほうにある。
#    → 数字はそのまま、呼び方だけ「指標」に改める。
AXIS_BASIS_CONF = (
    'レース信頼度{c}は、◎の堅さをAIが0〜99で表した**指標**です'
    '（大きいほど◎が3着以内に来やすい）。'
    '🔴 **確率ではありません。**70 でも「70%当たる」という意味ではありません。'
    '⚠ 実測とはずれることがあり、**ずれの向きは時期によって変わります**'
    '（実測がこの数字を下回った時期も、上回った時期もありました）。'
    'レース間の比較として読んでください。'
    '当てやすいレースを見分ける力は過去3,560レースの検証で市場の指標を上回りました'
    '（判別力 0.6041 対 0.5708）。'
)

#: 期待を盛らないための一文。◎の根拠の最後に必ず付ける。
AXIS_BASIS_TAIL = (
    '⚠ 一方で「どの馬が来るか」の精度は市場とほぼ同じです'
    '（複勝の判別力で市場＋0.0004）。この予想が市場より上だと確認できているのは'
    '「どのレースを見送るか」の判断で、回収率が100%を超える根拠はありません。'
)


def axis_basis(conf=None):
    """◎ を軸にした根拠。読者が最も欲しい情報なので毎レース出す。"""
    parts = [AXIS_BASIS_HEAD]
    parts.append(AXIS_BASIS_CONF.format(
        c=f'（このレースは{conf}）' if conf is not None else ''))
    parts.append(AXIS_BASIS_TAIL)
    return _join(parts)


#: この印の根拠。
#: 🔴 2026-10-16 に B期間（2025-01-05〜2026-10-12・6,077レース）で測り直した。
#:    結果は `danger/RESULTS.md`。事前登録した6条件（閾値を上げる／◎を除く／
#:    適性を足す／2番人気まで広げる）は**すべて不採用**で、
#:    「高い確率で3着内に来ない人気馬」は現在のデータでは特定できなかった。
#:    よって**断定的な名前をやめ、事実の提示に留める**（カード §7 の事前決定）。
#: 🔴 「3着内に来ない」と書かない。実測は 51.4% / 48.6% ＝ 半分近くは来る。
DANGER_BASIS = (
    '**この印の根拠**：市場が1番人気に推している馬のうち、オッズを一切見ない'
    'AI単独の評価で6位以下に沈んだ馬を挙げています。\n'
    '2つの期間で測ってあります。242頭・73開催日では3着内率が 68.5% → **51.4%**、'
    '6,077レース・849頭（別期間・予測時点より後のデータを使わない形）では'
    '63.6% → **48.6%** でした。落ち幅はどちらも15〜17ポイントで再現しています。\n'
    '🔴 **それでも半分近くは3着内に来ます。**「来ない」という意味ではなく'
    '「1番人気としては過剰に信頼できない」という意味で読んでください。'
    '条件をもっと厳しくすれば「来ない」と書ける水準になるかも検証しましたが、'
    '**なりませんでした**（厳しくすると該当が月に数頭まで減り、期間を前半・後半に'
    '割ると数字が入れ替わります）。\n'
    '🔴 **1着に来ないという意味でもありません。** 同じ6,077レースで勝率を測ると、'
    'この印が付いた849頭は **23.0%**（1番人気全体は 32.2%）＝'
    '**4頭に1頭は勝っています**。単勝回収率も 76.4% → 78.0% と'
    '1.6ポイントしか変わりません。\n'
    '⚠ 代わりにどの馬を買えばよいかは言えません。AIの推しに入れ替えても'
    '複勝回収率は 77.5% 対 75.9% で、避けた1番人気と区別がつきませんでした。'
    'この印を避けることで複勝回収率は 82.6% → 84.2% と 1.6ポイント上がりますが、'
    '**100%には届きません**。'
)

#: この印が ◎ 自身だったときに足す説明。
#: 🔴 2026-10-16 の B期間測定で**構造だと確定した**。849頭のうち
#:    **749頭（88.2%）が ◎ 自身**（`rl_rank == 1`）で、その3着内率は 53.8%。
#:    ◎ ではない 100頭（11.8%）だけが 10.0% と低い。
#:    何も書かないと「本命」と「危険」が同じ馬について並ぶだけで読者が混乱する。
DANGER_IS_AXIS = (
    '※**この馬は本記事の◎と同じ馬です。** AIの総合評価（市場込み）では1位ですが、'
    '市場を抜くと下位＝この馬の高い評価は市場の支持に大きく乗っている、という形です。'
    'そのためこのレースは勝負度を1段下げています。\n'
    '⚠ この形は例外ではありません。6,077レースで測ると、この印が付いた849頭のうち'
    '**88.2%（749頭）が◎自身**で、その3着内率は53.8%でした。'
    '◎ではない馬に付いた場合（全体の11.8%）だけ3着内率が10.0%まで落ちます。'
    'つまり**◎自身に付いたこの印は、強い警告としては読めません**。'
)


def find_forbidden(text, names=()):
    """禁止表現が含まれていれば最初に見つかったパターンを返す。無ければ None。

    `names` には馬名・騎手名のような**JRA から来た固有名詞**を渡す。
    判定の前にそれらを伏せる。

    🔴 なぜ必要か（2026-10-18 の実データで実際に当たった）:
    新潟9R の「ベル**ウッド**バイオ」が `ウッド`（調教コース）に一致し、
    ①`tests/test_product_layer.py` の2件が落ちる
    ②もしこの馬が「市場の支持ほどAIは評価していない馬」に選ばれていたら
      `race_comment` が馬名を本文に書くので `_join` が AssertionError を投げ、
      **そのレースの記事生成ごと落ちていた**（実際は3番人気で条件を満たさず助かった）
    という2つの実害がある。この guard の目的は「**こちらが**陣営・調教・パドックに
    触れる文を書かないこと」なので、こちらが書いたのではない固有名詞は対象外。

    ⚠ 弱める方向の変更なので範囲を最小にする: 伏せるのは渡された固有名詞だけで、
    パターン自体は1つも減らしていない。
    """
    if not text:
        return None
    for nm in names or ():
        if nm:
            text = text.replace(str(nm), '〇')
    for pat, rx in _FORBIDDEN_RE:
        if rx.search(text):
            return pat
    return None


def _join(parts, names=()):
    text = ''.join(parts)
    hit = find_forbidden(text, names)
    if hit:
        # 実装のミスを黙って商品に出さない。落として気づかせる
        raise AssertionError(
            f'生成文に禁止表現「{hit}」が含まれた。'
            'このシステムは陣営コメント・調教タイム・パドックを取得していないため、'
            'これらに触れる文を書いてはいけない（biz/PHASE4_DESIGN.md §0①）'
        )
    return text


# `cmt`（アプリ表示用のレースコメント）から落とす文。
# 🔴 落とす理由: ①信頼度はこちらが conf から出すので二重に言わせない
#    （実データで conf 34 のレースに「信頼度高い」と書かれている例がある）
#    ②オッズ未取得のレースで「(0.0倍)」と書かれる
#    ③「中穴(3.6倍)で期待値十分」のような EV の断定が混ざる。
#      EV = AI確率 × オッズ で買い目を選ぶ方向は 2026-07-05 / 07-30 / 08-31 の
#      3回とも否定されている（EV>=1.0 は回収 57.9% < 買わない側 75.0%）。
#      自分の記録が否定したものを商品の文章で断定しない
_CMT_DROP = ('信頼度', '0.0倍', '期待値')

#: engine の `cmt` のうち「展開」の節で扱う文（馬場・ペース想定・メンバー構成）。
#: 🔴 `race_comment()`（最終結論）と `pace_comment()`（展開）で同じ文を
#:    二度書かないための振り分け。どちらにも出さない文は作らない。
_CMT_PACE = ('馬場', '想定', 'ペース', 'メンバー')


def _split_cmt(cmt):
    """engine の `cmt` を (展開の話, それ以外) に分ける。"""
    pace, rest = [], []
    for sent in str(cmt or '').split('。'):
        sent = sent.strip()
        if not sent:
            continue
        if any(w in sent for w in _CMT_DROP):
            continue
        (pace if any(w in sent for w in _CMT_PACE) else rest).append(sent)
    fin = lambda xs: ('。'.join(xs) + '。') if xs else ''
    return fin(pace), fin(rest)


#: 展開の見立てに必ず添える注意。
#: 🔴 「前が有利／後ろが有利」と結論しない。脚質・隊列から買い目を組み替える案は
#:    測って不採用（相手の中穴を「前に行けそうな馬」から選ぶ＝3着内率 30.18→27.65%・
#:    2026-11-13 `tenkai/RESULTS_PARTNER_FRONT.md`）。
#: 🔴 「逃げ・先行が来やすい」は後知恵（実際の脚質で集計すると逃げ 22.95% だが、
#:    レース前に使える過去走の傾向では 11.79%・複勝回収 80.5%・2026-11-10）。
PACE_NOTE = (
    '⚠ 脚質は過去5走の傾向から推定したもので、当日の出方で変わります。'
    '**AIの印と買い目はこの展開の見立てから作っていません。**'
    '脚質や隊列で相手を選び直す方法は過去データで測って採用していません'
    '（前に行けそうな馬から相手を選ぶと3着内率は 30.18% → 27.65% に下がりました）。'
)

_PACE_STYLE_ORDER = ('逃げ', '先行', '差し', '追込')


def pace_comment(race, horses, facts_by_num=None):
    """展開の見立て。

    🟢 2026-11-23 ユーザー添削「展開予想の文章が薄すぎる」で新設。

    使うのは**レース前に手に入る値だけ**:
      - 各馬の `style`（engine `_estimate_style`＝直近5走の最頻値）
      - 無ければ `facts['style']`（`facts.build_facts` の同じ推定）
      - engine が既に出している `cmt` の馬場・ペース想定・メンバー構成
    🔴 `horse_history.running_style`（そのレースの実位置）は後知恵なので使わない。
    """
    horses = list(horses or [])
    facts_by_num = facts_by_num or {}
    parts = []

    pace_cmt, _ = _split_cmt(race.get('cmt') if isinstance(race, dict) else None)
    if pace_cmt:
        parts.append(pace_cmt)

    def _style(h):
        st = h.get('style')
        if not st:
            st = (facts_by_num.get(h.get('n')) or {}).get('style')
        return st if st in _PACE_STYLE_ORDER else None

    counts = {k: 0 for k in _PACE_STYLE_ORDER}
    known = 0
    for h in horses:
        st = _style(h)
        if st:
            counts[st] += 1
            known += 1
    if known >= 3:
        detail = '・'.join(f'{k}{counts[k]}頭' for k in _PACE_STYLE_ORDER if counts[k])
        head = f'出走{len(horses)}頭'
        if known < len(horses):
            head += f'のうち過去走から脚質が読める{known}頭は'
        else:
            head += 'の脚質は'
        parts.append(head + detail + '。')

        nige, senko = counts['逃げ'], counts['先行']
        if nige >= 3:
            parts.append(f'ハナを主張できる逃げ型が{nige}頭いるため、'
                         '序盤で先手争いが起きやすい形。')
        elif nige == 1:
            parts.append('逃げ型は1頭だけで、すんなり隊列が決まる形。')
        elif nige == 0:
            parts.append('明確な逃げ型が不在で、先行型の出入りで隊列が決まる形。')
        if nige + senko >= max(4, int(known * 0.5)):
            parts.append(f'前に行きたい馬（逃げ・先行）が{nige + senko}頭で、'
                         '隊列は前が厚い。')
        elif counts['差し'] + counts['追込'] >= max(4, int(known * 0.6)):
            parts.append(f'後ろから運ぶ馬（差し・追込）が'
                         f'{counts["差し"] + counts["追込"]}頭で、'
                         '直線勝負になりやすい組み合わせ。')

    # ◎ と上位の印の脚質
    marked = [(h.get('product_mark'), h) for h in horses if h.get('product_mark')]
    mark_bits = []
    for mk in ('◎', '○', '▲'):
        h = next((x for m, x in marked if m == mk), None)
        if h is None:
            continue
        st = _style(h)
        if st:
            mark_bits.append(f'{mk}{h.get("n")}{h.get("name")}＝{st}')
    if mark_bits:
        parts.append('印の馬の脚質は、' + '、'.join(mark_bits) + '。')

    axis = next((x for m, x in marked if m == '◎'), None)
    if axis is not None:
        st = _style(axis)
        if st:
            same = counts.get(st, 0) - 1
            note = _STYLE_NOTE.get(st)
            line = f'◎は{st}型で、同じ脚質の馬が{same}頭。'
            # 🔴 「前を取れれば力を出せる」と「位置取り争いで持ち味を出しにくい」を
            #    同じ文に並べない（読み手にはどちらとも取れる）。同型の数で分ける。
            if st in ('逃げ', '先行') and same >= 3:
                line += '同型が多いぶん位置取り争いになりやすく、'
                line += '前を取れるかどうかで結果が変わりやすい。'
            elif st in ('差し', '追込') and counts['逃げ'] + counts['先行'] <= 2:
                line += '前が流れないと差し届かない形。'
            elif note:
                line += note + '形。'
            parts.append(line)

    if not parts:
        return ''
    # ⚠ の注意は段落を分ける（本文と地続きだと読み飛ばされる）
    body = _join(parts, names=[h.get('name') for h in horses])
    return body + '\n\n' + PACE_NOTE


def _clean_cmt(cmt):
    """アプリ用コメントから、有料記事に載せられない文を落とす。"""
    if not cmt:
        return ''
    kept = []
    for sent in str(cmt).split('。'):
        sent = sent.strip()
        if not sent:
            continue
        if any(w in sent for w in _CMT_DROP):
            continue
        kept.append(sent)
    return ('。'.join(kept) + '。') if kept else ''


def _ensure_period(text):
    """文末に句点が無ければ足す。見解を連結したときに文が繋がって読めなくなるため。"""
    t = (text or '').strip()
    if t and t[-1] not in '。！？':
        t += '。'
    return t


def race_comment(race, horses, tickets, dangers):
    """レース全体の見解。AI が既に出している `cmt` を使い、判断だけ足す。"""
    parts = []
    # 🟢 2026-11-23: 馬場・ペース想定・メンバー構成は「展開」の節
    #    （`pace_comment`）に移したので、ここでは残りだけを使う。
    _, cmt = _split_cmt(race.get('cmt'))
    if cmt:
        parts.append(cmt)

    conf = race.get('conf')
    skip_reason = tickets.get('skip_reason') or ''
    # 🔴 2026-10-07 修正。見送り理由が既に信頼度を名指ししている場合、
    #    「レース信頼度は52。レース信頼度が低い（52）ため見送り。」と二重になっていた。
    if conf is not None and not (tickets.get('verdict') == 'skip'
                                 and 'レース信頼度' in skip_reason):
        parts.append(f'レース信頼度は{conf}。')

    if tickets.get('verdict') == 'skip':
        parts.append(_ensure_period(skip_reason or '今回は見送り。'))
    elif tickets.get('verdict') == 'light':
        parts.append('軸は取れるが相手を広げる根拠までは無い帯。'
                     '点数を絞って対応したい。')
    else:
        parts.append('軸の信頼度は比較的高い帯。◎から相手を絞って狙える。')

    if dangers:
        # 🔴 ◎ 自身が危険な人気馬だった場合、その説明は skip_reason /
        #    downgrade_reason が既にしている。同じ話を1レースで3回書かない。
        axis_num = next((h.get('n') for h in (horses or [])
                         if h.get('rl_rank') == 1), None)
        covered = bool(tickets.get('axis_is_danger_favorite')) and bool(
            skip_reason or tickets.get('downgrade_reason'))
        rest = [d for d in dangers
                if not (covered and d.get('num') == axis_num)]
        if rest:
            names = '・'.join(f"{d['num']}番{d['name']}" for d in rest)
            parts.append(f'⚠ {names} は市場が上位人気に推しているが、'
                         '市場を見ないAIの評価は下位。'
                         'ここを信頼しすぎない方がよい（詳細は上の節）。')

    # 馬名は JRA から来た固有名詞なので禁止表現の判定から外す（find_forbidden の docstring）
    return _join(parts, names=[d.get('name') for d in (dangers or [])])


def disclaimer():
    """商品に必ず添える文（§22）。"""
    return (
        '※本記事はAIによる分析をもとにした予想です。的中や利益を保証するものではありません。\n'
        '※過去の成績は将来の結果を保証しません。馬券の購入は自己責任でお願いします。\n'
        '※予想は公開時点の内容で、結果を見てからの修正は行いません。\n'
        '※資金配分で期待値は動きません（全体の期待値は各買い目の期待値の加重平均に'
        'なるため、どう振り分けても平均より上には行きません）。記事に書いている比率は'
        '当たり外れの振れ幅を抑えるための目安で、オッズと手持ち資金に応じて'
        '各自調整してください。\n'
        '※配分に1つだけ意味があるのは「当たったのに損をする形」を避けることです。'
        '複勝が1.1倍のときに単勝へ3割回すと、◎が2〜3着に来て複勝が当たっても'
        '手元は 0.71 × 1.1 = 0.78 ＝ 約2割の損になります。そのため単勝に回す比率は'
        '「1 − 1÷複勝オッズ」を超えないようにしています（複勝1.1倍なら最大9%、'
        '1.4倍なら28%）。連系のコースは組み合わせ券種の配当が推定値しか無く、'
        '券種ごとに単価を変える根拠が作れないため1点の単価をそろえています。'
    )


def sources_note(has_web_info=False):
    """出典の明示（§12）。Web情報を使っていない場合はそう書く。"""
    # 🔴 2026-11-23: 各馬の「内訳」に `web公開の能力指数` が出るので、
    #    出典にも書く（本文に出ているのに出典が JRA だけ、という状態にしない）。
    base = ('データ出典：JRA公式（出馬表・レース結果）。'
            '各馬の記述は過去走の実データ（着順・上がり3F・距離・コース・脚質・'
            '馬場状態・人気）から機械的に抽出したものです。'
            'AIの能力評価には、web上で公開されている能力指数を1項目として'
            '使っています（本文の「内訳」に出る「web公開の能力指数」）。'
            '取得できなかったレース・馬では、この項目は空のまま扱っています。')
    if has_web_info:
        return base + '\nWebから取得した情報は本文中に出典を明記しています。'
    return base + '\n本記事では陣営コメント・調教・パドックの情報は使用していません。'
