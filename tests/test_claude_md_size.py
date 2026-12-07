"""CLAUDE.md を再び肥大させないための検査（2026-11-09）。

旧 CLAUDE.md は 11,667行・約967KB まで育ち、セッション開始時に全文を読み込めなくなった。
「気をつける」は仕組みではない（DESIGN.md）ので、上限を CI で守る。
経緯は docs/sessions/ に書く（CLAUDE.md §7）。
"""
import hashlib
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLAUDE_MD = os.path.join(ROOT, 'CLAUDE.md')
HISTORY_DIR = os.path.join(ROOT, 'docs', 'history')

MAX_BYTES = 40 * 1024
# §4（撤回表）は 2026-12-07 に docs/RETRACTED.md へ出した。CLAUDE.md 側は
# 「どこを見るか」だけを置く節に留める（表を戻すと再び上限に当たる）。
SECTION4_MAX_BYTES = 2 * 1024
RETRACTED_MD = os.path.join(ROOT, 'docs', 'RETRACTED.md')
# 2026-11-09 に分割した旧 CLAUDE.md の sha256（docs/history/README.md に記載）
OLD_CLAUDE_MD_SHA256_PREFIX = 'c4963323b6f73ca2'


def test_claude_md_under_size_limit():
    size = os.path.getsize(CLAUDE_MD)
    assert size <= MAX_BYTES, (
        f'CLAUDE.md が {size:,} bytes で上限 {MAX_BYTES:,} を超えた。'
        '経緯・実測は docs/sessions/ に移し、CLAUDE.md にはルールと現在地だけを残す（CLAUDE.md §7）。'
    )


def test_history_archive_is_unchanged():
    """docs/history/ は旧 CLAUDE.md の無損失な分割。編集・追記されていないこと。"""
    names = sorted(n for n in os.listdir(HISTORY_DIR) if re.match(r'\d\d_.*\.md$', n))
    assert names, 'docs/history/ に分割ファイルが無い'
    blob = b''.join(open(os.path.join(HISTORY_DIR, n), 'rb').read() for n in names)
    digest = hashlib.sha256(blob).hexdigest()
    assert digest.startswith(OLD_CLAUDE_MD_SHA256_PREFIX), (
        'docs/history/ の分割ファイルが旧 CLAUDE.md と一致しない。'
        'ここは当時の記録なので書き換えない。新しい記録は docs/sessions/ に書く。'
    )


def test_claude_md_links_exist():
    """CLAUDE.md が指しているリポジトリ内のパスが実在すること。"""
    text = open(CLAUDE_MD, encoding='utf-8').read()
    missing = []
    for path in re.findall(r'`((?:docs|biz|src|tests|scripts|data)/[^`\s:]+?)`', text):
        path = path.split('::')[0].rstrip('/')
        if any(ch in path for ch in '*{}<>') or 'YYYY' in path:
            continue
        if not os.path.exists(os.path.join(ROOT, path)):
            missing.append(path)
    assert not missing, f'CLAUDE.md が存在しないパスを指している: {sorted(set(missing))}'


def test_section4_is_a_pointer_not_the_table():
    """§4 は `docs/RETRACTED.md` への案内だけに保つ。

    2026-12-07: CLAUDE.md が 40,952/40,960 バイトに達し、1行足すために
    7回圧縮する状態になった。§4 は性質上 append-only のログなので
    docs/RETRACTED.md へ出し、ここには表を戻さないことを検査で固定する。
    """
    text = open(CLAUDE_MD, encoding='utf-8').read()
    m4 = re.search(r'(?m)^## 4\. ', text)
    m5 = re.search(r'(?m)^## 5\. ', text)
    assert m4 and m5 and m4.start() < m5.start(), 'CLAUDE.md の §4 / §5 が見つからない'
    size = len(text[m4.start():m5.start()].encode('utf-8'))
    assert size <= SECTION4_MAX_BYTES, (
        f'CLAUDE.md §4 が {size:,} bytes で上限 {SECTION4_MAX_BYTES:,} を超えた。'
        '撤回表の行は docs/RETRACTED.md に足す（CLAUDE.md §4 は案内だけ）。'
    )


def test_retracted_md_exists_and_is_referenced():
    """撤回表の本体が存在し、CLAUDE.md から辿れること。"""
    assert os.path.exists(RETRACTED_MD), (
        'docs/RETRACTED.md が無い。撤回表の本体はここに置く（CLAUDE.md §4 は案内だけ）。'
    )
    body = open(RETRACTED_MD, encoding='utf-8').read()
    rows = [ln for ln in body.splitlines() if ln.startswith('- ')]
    assert len(rows) >= 50, f'docs/RETRACTED.md の行が {len(rows)} 行しかない（移す前は62行）'
    for name in ('市場・オッズ', '買い目・券種・資金', '特徴量・モデル',
                 '展開・コース・馬場', 'web・外部データ', '商品', '不人気馬'):
        assert f'**{name}**' in body, f'docs/RETRACTED.md にカテゴリ「{name}」が無い'

    text = open(CLAUDE_MD, encoding='utf-8').read()
    assert 'docs/RETRACTED.md' in text, (
        'CLAUDE.md が docs/RETRACTED.md を参照していない。'
        '提案前に grep させるための案内なので、消さない。'
    )
