# -*- coding: utf-8 -*-
"""JRADB の R01 suffix を日付ごとに覚えておく（2026-12-19）。

■ なぜ必要か
  `find_r01_shutuba` / `find_r01_result` は suffix を 0x00〜0xFF まで
  **毎回ゼロから** 総当たりする。1回あたり最大256リクエストで、実測では
  1会場に数分〜2時間半かかる。

  2026-12-19 の実害: `collect-odds.yml` の2本目（14:51 開始）が
  **出馬表の取得だけで82分**を使い（中山 14:58 → 阪神 15:02 → 中京 16:20）、
  オッズ座標が取れたのは 23/35 レースだけだった。その結果
  中山10R は発走14.4分前、中山11R（ターコイズS）は54.4分前が最後の
  スナップショットになり、中山12R は1行も取れなかった。
  同じ時間帯の中京11R（1.2分前）・阪神11R（0.8分前）は取れている。

■ 同じ日なら suffix は変わらない（実測・2026-12-19）
  出馬表（accessD）の suffix は、その日の3回の実行で完全に一致した:

    weekend refresh 08:51   中山 48 / 阪神 26 / 中京 61
    collect-odds    09:20   中山 48 / 阪神 26 / 中京 61
    collect-odds    13:34   中山 48 / 阪神 26 / 中京 61

  結果ページ（accessS）は別系統（同日 中山 E3 / 阪神 C1 / 中京 FC）なので
  **種別を分けて**持つ。日をまたぐと変わる（12-13 は 中山 67 / 阪神 45 /
  中京 80）ので **日付もキーに入れる**。

■ 🔴 キャッシュは「当たり」を保証しない
  使う前に必ず1リクエストで検証する（呼び出し側の責任）。外れたら
  そのまま総当たりに落ちる。**取りこぼすより遅いほうがまし**という
  これまでの方針（2026-08-09 の新潟全滅）を変えない。
"""
import json
import os

#: リポジトリからの相対パス。bot がデータコミットする（North Star #2 の例外）。
REL_PATH = os.path.join('data', 'jra_suffix_cache.json')

#: 何日ぶん残すか。開催は週2日なので2週間ぶんあれば足りる。
KEEP_DAYS = 14

SCHEMA_VERSION = 1

#: 種別。出馬表と結果でページが違い suffix も違う。
KIND_SHUTUBA = 'shutuba'
KIND_RESULT = 'result'


def path_for(base_dir=None):
    return os.path.join(base_dir or '.', REL_PATH)


def empty():
    return {'version': SCHEMA_VERSION, 'entries': {}}


def _key(kind, base, date):
    return f'{kind}|{base}|{date}'


def load(base_dir=None):
    """壊れていても空を返す。キャッシュのために本番を止めない。"""
    p = path_for(base_dir)
    try:
        with open(p, encoding='utf-8') as f:
            d = json.load(f)
    except (OSError, ValueError):
        return empty()
    if not isinstance(d, dict) or d.get('version') != SCHEMA_VERSION:
        return empty()
    e = d.get('entries')
    if not isinstance(e, dict):
        return empty()
    return {'version': SCHEMA_VERSION, 'entries': e}


def get(cache, kind, base, date):
    """覚えている suffix（0〜255）。無ければ None。"""
    v = (cache or {}).get('entries', {}).get(_key(kind, base, date))
    if isinstance(v, bool) or not isinstance(v, int):
        return None
    return v if 0 <= v <= 255 else None


def put(cache, kind, base, date, suffix):
    """覚える。範囲外は覚えない（壊れた値を次回使わないため）。"""
    if isinstance(suffix, bool) or not isinstance(suffix, int):
        return cache
    if not (0 <= suffix <= 255):
        return cache
    cache.setdefault('entries', {})[_key(kind, base, date)] = suffix
    return cache


def dates(cache):
    out = set()
    for k in (cache or {}).get('entries', {}):
        parts = k.split('|')
        if len(parts) == 3:
            out.add(parts[2])
    return sorted(out)


def prune(cache, keep_days=KEEP_DAYS):
    """新しい日から keep_days 日ぶんだけ残す。ファイルを無限に太らせない。"""
    ds = dates(cache)
    if len(ds) <= keep_days:
        return cache
    keep = set(ds[-keep_days:])
    cache['entries'] = {k: v for k, v in cache['entries'].items()
                        if k.split('|')[-1] in keep}
    return cache


def save(cache, base_dir=None):
    """書けなくても例外を上げない（キャッシュのために本番を止めない）。"""
    p = path_for(base_dir)
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        prune(cache)
        tmp = p + '.tmp'
        with open(tmp, 'w', encoding='utf-8') as f:
            json.dump(cache, f, ensure_ascii=False, indent=1, sort_keys=True)
            f.write('\n')
        os.replace(tmp, p)
        return True
    except OSError:
        return False
