#!/usr/bin/env python3
"""Encode test texts with HuggingFace tokenizers and write tests/tokenizer_golden.json.

build/test_tokenizer checks that src/bpe_tokenizer.h produces the same token IDs.

Usage: tools/tokenizer_golden.py TOKENIZER_JSON   (needs `pip install tokenizers`)
"""
import json
import pathlib
import random
import sys

from tokenizers import Tokenizer

TEXTS = [
    "", " ", "\n", "Hello, world!", "I'LL we'Re it's CAN'T o'clock 'tis x'dy don’t", "a   b  \n\n  c \t d\n   ",
    "int main() {\n\tprintf(\"%d\\n\", x_1);  // don't\n    \n\n    return 0;\n}", "def f(*args, **kwargs):\n    yticks = 1\n",
    "getHTTPResponseCode XMLHttpRequest iPhone eBay JSONParser goimports", "http://a.b/c//d/ e)/\n/", "1234567 3.14159 v2.0.1",
    "x <| f |> g <|b", "a<|end_message|>b <|message_user|>", "It works — really. The “quoted” text…", "10\u00a0000 €, 5\u202f% – 3×4 = 12",
    "├── src\n│   ├── main.cpp\n└── README.md", "∑ᵢ xᵢ² ≤ ∞ → α β Γ", "٣٤٥ ½ ²", "ǅ Dž ʰ ª", "end\u2028next\u0085x", "a\x00b\x1b[31mred\x1b[0m",
    "Les élèves ont été à l’école près de l’Île-de-France.", "Die Übergröße ist ÄRGERLICH für Käufer.", "Привет, МИР! ПриветМир",
    "今天天气很好，我们去公园吧。使用Python3编写 code", "これはテストです。ファイルを作成してください。カタカナも", "안녕하세요, 세계!", "مرحبا بالعالم", "नमस्ते दुनिया",
    "Done ✅ 🎉 👨‍👩‍👧 👍🏽 ok", "\u3000\u3000全角", "AB CDef ÉÀa éÀÀ", "a\u0301 \u0301b e\u0301E\u0301", "A" * 300, "ab" * 300, "字" * 300, " " * 90 + "x",
]
POOLS = ["abcxyzABCXYZ", "0123456789", "  \n\t\r", ".,;:!?'\"()[]{}<>/\\|_-+=*&^%$#@~`", "éèàçñöüßÉÈÀÇÑÖÜıİşŞğ", "абвгдАБВГД", "αβγΩΣ", "中文字日本語かなカナ",
         "，。！？「」、…—–“”‘’«»", "😀🎉✅👍🏽\u200d", "\u00a0\u202f\u2003\u3000", "٣٤٥०१२½²³", "한국어", "ابتث", "नमस्ते"]

tok = Tokenizer.from_file(sys.argv[1])
rnd = random.Random(1)
words = list(tok.get_vocab().values())
for _ in range(400):    # vocabulary entries and characters of many scripts, mixed at random
    TEXTS.append("".join(
        tok.decode([rnd.choice(words)]) if rnd.random() < 0.5 else "".join(rnd.choices(rnd.choice(POOLS), k=rnd.randint(1, 4)))
        for _ in range(rnd.randint(1, 10))))

out = pathlib.Path(__file__).resolve().parent.parent / "tests" / "tokenizer_golden.json"
rows = [json.dumps([t, tok.encode(t, add_special_tokens=False).ids], ensure_ascii=False, separators=(",", ":")) for t in TEXTS]
out.write_text("[\n" + ",\n".join(rows) + "\n]\n", encoding="utf-8", newline="\n")
print(f"{len(rows)} texts -> {out}")
