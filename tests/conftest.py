"""pytest 全局配置：强制离线模式，保证测试不花一分钱、不依赖网络。"""

from __future__ import annotations

import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

os.environ["LLM_PROVIDER"] = "mock"
os.environ["LLM_API_KEY"] = ""
os.environ["EMBEDDING_PROVIDER"] = "hashing"

# 测试用独立的临时目录，避免污染 data/ 下的真实会话与文档
_TMP = Path(tempfile.mkdtemp(prefix="langpilot-test-"))
os.environ["CHECKPOINT_PATH"] = str(_TMP / "checkpoints.sqlite")
os.environ["APP_DB_PATH"] = str(_TMP / "app.sqlite")

# 文档目录拷一份出来：上传/删除类测试会改文件，不能动真库
_DOCS = _TMP / "docs"
shutil.copytree(ROOT / "data" / "docs", _DOCS)
os.environ["DOCS_DIR"] = str(_DOCS)
os.environ["INDEX_PATH"] = str(_TMP / "index.json")

atexit.register(shutil.rmtree, _TMP, True)
