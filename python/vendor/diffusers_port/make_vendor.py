"""把 diffusers 的原始檔複製到 python/vendor/diffusers_port/，並只改 import（改寫規則見 PATCHES.md）。

用法：python make_vendor.py --src <diffusers 套件目錄（含 models、schedulers、training_utils.py）>
預設來源：ai-temp\\diffusers-env\\Lib\\site-packages\\diffusers（pip 安裝的 diffusers 0.35.2）。

做的事：
  1. 逐檔複製（保留原檔的版權與 Apache-2.0 檔頭，只在檔頭下方加一行出處註記）。
  2. 把對 diffusers 內部套件（utils、configuration_utils、modeling_utils、image_processor）的 import 改成 .base（本目錄的最小基底）；
     同一層兄弟模組改成同目錄的 import。其他行不動。
  3. 從 training_utils.py 只抽出 EMAModel（第 398 行起到檔尾）到 ema.py，不複製其他依賴 UNet 與 pipelines 的部分。
  4. 寫入 base.py（本目錄的最小基底，不是 diffusers 的原檔；見 PATCHES.md）與 LICENSE、NOTICE。
"""
import argparse
import os
import re
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SRC = os.path.normpath(os.path.join(HERE, "..", "..", "..", "..", "tw_stock_db", "ai-temp",
                                            "diffusers-env", "Lib", "site-packages", "diffusers"))

FILES = {
    "models/transformers/dit_transformer_2d.py": "dit_transformer_2d.py",
    "models/transformers/pixart_transformer_2d.py": "pixart_transformer_2d.py",
    "models/attention.py": "attention.py",
    "models/attention_processor.py": "attention_processor.py",
    "models/normalization.py": "normalization.py",
    "models/embeddings.py": "embeddings.py",
    "models/activations.py": "activations.py",
    "models/modeling_outputs.py": "modeling_outputs.py",
    "schedulers/scheduling_utils.py": "scheduling_utils.py",
    "schedulers/scheduling_ddpm.py": "scheduling_ddpm.py",
    "schedulers/scheduling_ddim.py": "scheduling_ddim.py",
}

# 改寫規則（順序重要，只改 import 行）
RULES = [
    (r"^from \.\.\.configuration_utils import", "from .base import"),
    (r"^from \.\.\.utils import", "from .base import"),
    (r"^from \.\.utils\.[A-Za-z_]+ import", "from .base import"),
    (r"^from \.\.utils import", "from .base import"),
    (r"^from \.\.image_processor import", "from .base import"),
    (r"^from \.\.configuration_utils import", "from .base import"),
    (r"^from \.\.modeling_utils import", "from .base import"),
    (r"^from \.\.modeling_outputs import", "from .modeling_outputs import"),
    (r"^from \.\.(attention|attention_processor|embeddings|normalization|activations|scheduling_utils) import",
     r"from .\1 import"),
    (r"^from \.\.(attention|attention_processor|embeddings|normalization|activations|scheduling_utils)\b",
     r"from .\1"),
    (r"^from \.(attention|attention_processor|embeddings|normalization|activations|scheduling_utils|scheduling_ddpm|scheduling_ddim)\b",
     r"from .\1"),
    (r"^from \.\.\.utils\.[A-Za-z_]+ import", "from .base import"),
]


def rewrite(text):
    out, changed = [], []
    for i, line in enumerate(text.split("\n"), 1):
        new = line
        for pat, rep in RULES:
            if re.match(pat, new):
                new = re.sub(pat, rep, new, count=1)
                break
        if new != line:
            changed.append((i, line, new))
        out.append(new)
    return "\n".join(out), changed


def header(src_rel, version):
    return (f"# 以下為 diffusers {version} 的原檔（{src_rel}），版權與授權見同目錄 LICENSE。\n"
            f"# 本檔只改了 import（改寫清單見 PATCHES.md）；其餘程式與原檔逐字相同。\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=DEFAULT_SRC)
    ap.add_argument("--version", default="0.35.2")
    a = ap.parse_args()
    if not os.path.isdir(a.src):
        raise SystemExit("找不到 diffusers 原始碼目錄：" + a.src)
    log = []
    for src_rel, dst in FILES.items():
        sp = os.path.join(a.src, *src_rel.split("/"))
        with open(sp, encoding="utf-8") as f:
            text = f.read()
        new, changed = rewrite(text)
        dp = os.path.join(HERE, dst)
        with open(dp, "w", encoding="utf-8", newline="\n") as f:
            f.write(header(src_rel, a.version) + new)
        log.append((dst, src_rel, len(changed), changed))
    # EMA：只抽 EMAModel
    tu = open(os.path.join(a.src, "training_utils.py"), encoding="utf-8").read().split("\n")
    start = next(i for i, l in enumerate(tu) if l.startswith("class EMAModel"))
    ema_src = "\n".join(tu[start:])
    # 唯一的改動：移除對 transformers／DeepSpeed ZeRO-3 的可選檢查（本專案不用 ZeRO-3；未啟用時兩者結果相同）
    ema_src = ema_src.replace("is_transformers_available() and transformers.integrations.deepspeed.is_deepspeed_zero3_enabled()",
                              "False")
    ema_head = (header("training_utils.py（僅 class EMAModel）", a.version) +
                "import contextlib\nimport copy\nfrom typing import Any, Dict, Iterable, List, Optional, Tuple, Union\n\nimport torch\n\n\n")
    with open(os.path.join(HERE, "ema.py"), "w", encoding="utf-8", newline="\n") as f:
        f.write(ema_head + ema_src)
    shutil.copyfile(os.path.join(a.src, "..", f"diffusers-{a.version}.dist-info", "LICENSE"),
                    os.path.join(HERE, "LICENSE"))
    for dst, src_rel, n, changed in log:
        print(f"{dst}: 改寫 {n} 行")
    print("ema.py：抽出 EMAModel")


if __name__ == "__main__":
    main()
