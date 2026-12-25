#!/usr/bin/env python3
"""Writes src/unicode_classes.h: the character classes the tokenizer's word splitting needs."""
import sys
import unicodedata

SPACES = {0x85, 0xA0, 0x1680, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000, *range(9, 14), 32, *range(0x2000, 0x200B)}
CLASSES = {"Lu": 3, "Lt": 3, "Ll": 4, "Lm": 5, "Lo": 5, "Mn": 6, "Mc": 6, "Me": 6, "Nd": 7, "Nl": 7, "No": 7}


def char_class(c):
    if c in (10, 13):
        return 2
    return 1 if c in SPACES else CLASSES.get(unicodedata.category(chr(c)), 0)


runs = []
for c in range(sys.maxunicode + 1):
    k = char_class(c)
    if not runs or runs[-1] & 7 != k:
        runs.append(c << 3 | k)

out = [
    "#pragma once",
    f"// Written by tools/unicode_classes.py from Unicode {unicodedata.unidata_version}. Do not edit.",
    "#include <cstdint>",
    "",
    "enum CharClass : uint8_t { CH_OTHER, CH_SPACE, CH_NEWLINE, CH_UPPER, CH_LOWER, CH_LETTER, CH_MARK, CH_DIGIT };",
    "",
    "// Runs of characters of one class, in order: first code point << 3 | class.",
    f"static const uint32_t UNICODE_RUNS[{len(runs)}] = {{",
]
line = "   "
for r in runs:
    item = f" {r:#x},"
    if len(line) + len(item) > 120:
        out.append(line)
        line = "   "
    line += item
out += [line, "};", ""]
with open(sys.argv[1] if len(sys.argv) > 1 else "src/unicode_classes.h", "w", newline="\n") as f:
    f.write("\n".join(out))
