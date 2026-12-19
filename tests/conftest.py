# -*- coding: utf-8 -*-
"""テスト全体の下ごしらえ。

🔴 2026-12-19: R01 suffix のキャッシュ（`src/scraper/suffix_cache.py`）を
   入れたとき、`find_r01_shutuba` を呼ぶ既存テストが**本番の
   `data/jra_suffix_cache.json` に偽の suffix を書き込んだ**。
   その結果、次に走ったテストが覚えた値を検証しにいって1リクエスト増え、
   `test_find_r01_shutuba_does_not_retry_when_page_truly_absent` が
   「256件のはずが257件」で落ちた。

   North Star #5「実験の一時ファイルを本番のパスに置いたままにしない。
   『あれば優先ロード』の設計だと本番を黙って無効化する」そのもの。

   → テストごとに一時ディレクトリへ向ける。テスト同士も隔離される。
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


@pytest.fixture(autouse=True)
def _suffix_cache_in_tmp(tmp_path_factory):
    from src.scraper import jra_scraper as J
    J.set_suffix_cache_dir(str(tmp_path_factory.mktemp('sfc')))
    J.reset_suffix_cache(None)
    yield
    J.set_suffix_cache_dir(None)
    J.reset_suffix_cache(None)
