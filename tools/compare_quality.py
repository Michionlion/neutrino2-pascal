#!/usr/bin/env python3
"""Compare two per-token Neutrino-2 quality TSVs without running the engine."""

import argparse
import math
from pathlib import Path
import re
import sys
from typing import NamedTuple


VOCAB = 200058  # Neutrino2Engine::VOCAB
HEADER = ("index", "target", "nll", "top1", "top2", "top3", "top4", "top5")
SPLIT = 1024  # Report shorter and longer prefixes separately at this length.
LARGEST = 5
INTEGER = re.compile(r"0|[1-9][0-9]{0,8}")
DECIMAL = re.compile(r"-?[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?")


class Row(NamedTuple):
    index: int
    target: int
    nll: float
    top: tuple
    fields: tuple  # Original text, for --exact.


def parse_integer(text, name, limit=None):
    if not INTEGER.fullmatch(text):
        raise ValueError(f"invalid {name} {text!r}")
    value = int(text)
    if limit is not None and value >= limit:
        raise ValueError(f"{name} {value} is outside 0..{limit - 1}")
    return value


def parse_row(line):
    fields = tuple(line.split("\t"))
    if len(fields) != len(HEADER):
        raise ValueError(f"expected {len(HEADER)} tab-separated fields, found {len(fields)}")
    index = parse_integer(fields[0], "index")
    target = parse_integer(fields[1], "target", VOCAB)
    nll = float(fields[2]) if DECIMAL.fullmatch(fields[2]) else math.nan
    if not math.isfinite(nll) or nll < 0:
        raise ValueError(f"nll must be finite and nonnegative, found {fields[2]!r}")
    top = tuple(parse_integer(text, name, VOCAB) for name, text in zip(HEADER[3:], fields[3:]))
    if len(set(top)) != len(top):
        raise ValueError("duplicate token IDs in top1..top5")
    return Row(index, target, nll, top, fields)


def read_rows(path):
    text = path.read_bytes().decode("utf-8")
    if not text.endswith("\n"):  # A cut-off final number could still look valid.
        raise ValueError(f"{path}: truncated, the last line has no newline")
    lines = [line.removesuffix("\r") for line in text[:-1].split("\n")]
    if tuple(lines[0].split("\t")) != HEADER:
        raise ValueError(f"{path}:1: expected the tab-separated header {' '.join(HEADER)}")

    rows = []
    for number, line in enumerate(lines[1:], 2):
        try:
            row = parse_row(line)
            if rows and row.index != rows[-1].index + 1:
                raise ValueError(f"expected index {rows[-1].index + 1}, found {row.index}")
        except ValueError as error:
            raise ValueError(f"{path}:{number}: {error}") from None
        rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no rows")
    return rows


def span(rows):
    return f"{rows[0].index}..{rows[-1].index}"


def read_ids(path):
    try:
        text = path.read_text(encoding="utf-8").strip(" \t\r\n")
        if text.startswith("[") and text.endswith("]"):
            text = text[1:-1]
        # Keep empty comma fields invalid while allowing space-separated fixtures.
        return [parse_integer(token, "token ID", VOCAB)
                for field in text.split(",")
                for token in re.split(r"[ \t\r\n]+", field.strip(" \t\r\n"))]
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from None


def check_ids(path, rows, ids, start):
    expected = f"{start}..{len(ids) - 1}"
    if span(rows) != expected:
        raise ValueError(f"{path}: covers indices {span(rows)}, expected {expected}")
    for row in rows:
        if row.target != ids[row.index]:
            raise ValueError(f"{path}: target {row.target} at index {row.index}, the IDs file has {ids[row.index]}")


def check_pair(reference, candidate):
    if span(reference) != span(candidate):
        raise ValueError(f"incomplete comparison: reference covers indices {span(reference)}, candidate {span(candidate)}")
    for ref, cand in zip(reference, candidate):
        if ref.target != cand.target:
            raise ValueError(f"targets differ at index {ref.index}: {ref.target}/{cand.target}")


def summarize(case, pairs):
    n = len(pairs)
    ref_nll = math.fsum(ref.nll for ref, _ in pairs) / n
    cand_nll = math.fsum(cand.nll for _, cand in pairs) / n
    delta = math.fsum(cand.nll - ref.nll for ref, cand in pairs) / n
    top1 = sum(ref.top[0] == cand.top[0] for ref, cand in pairs)
    top5 = sum(len(set(ref.top).intersection(cand.top)) for ref, cand in pairs)
    ref_hit1, cand_hit1 = (sum(pair[side].target == pair[side].top[0] for pair in pairs) for side in (0, 1))
    ref_hit5, cand_hit5 = (sum(pair[side].target in pair[side].top for pair in pairs) for side in (0, 1))
    wins = sum(cand.nll < ref.nll for ref, cand in pairs)
    losses = sum(cand.nll > ref.nll for ref, cand in pairs)
    equal = sum(ref.fields == cand.fields for ref, cand in pairs)
    return (
        f"{case} rows={n} nll={ref_nll:.9g}/{cand_nll:.9g} nll_delta={delta:+.6g} "
        f"ppl={math.exp(ref_nll):.9g}/{math.exp(cand_nll):.9g} ppl_change={100 * math.expm1(delta):+.6g}% "
        f"top1_same={top1}/{n} top5_overlap={top5}/{5 * n} "
        f"target_top1={ref_hit1}/{cand_hit1} target_top5={ref_hit5}/{cand_hit5} "
        f"wins={wins} losses={losses} ties={n - wins - losses} exact_rows={equal}/{n}"
    )


def largest_changes(pairs):
    changed = [pair for pair in pairs if pair[0].nll != pair[1].nll]
    changed.sort(key=lambda pair: (-abs(pair[1].nll - pair[0].nll), pair[0].index))
    return [
        f"change index={ref.index} target={ref.target} nll={ref.nll:.9g}/{cand.nll:.9g} "
        f"nll_delta={cand.nll - ref.nll:+.6g} top1={ref.top[0]}/{cand.top[0]}"
        for ref, cand in changed[:LARGEST]
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare per-token quality TSVs from two runs over the same public token IDs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""\
example, from the repository root:
  python3 tools/compare_quality.py --ids tests/ids_readme.txt --start 184 reference.tsv candidate.tsv

Each file is UTF-8 with LF or CRLF line endings and this tab-separated header:
  {' '.join(HEADER)}
index is the target's zero-based position in the IDs file, which equals the number of
tokens read before it. nll is the target's negative natural log probability over the
full vocabulary. test_quality --tsv writes this format.

Pairs of values are reference/candidate. Changes are candidate minus reference, so a
negative nll_delta or ppl_change favors the candidate. The report has one line for all
rows and one for each side of index {SPLIT}, then the {LARGEST} largest nll changes.
  top1_same     rows where both runs rank the same token first
  top5_overlap  shared top-five tokens, ignoring order, out of five per row
  target_top1   rows where each run ranks the target first (target_top5: in its top five)
  wins, losses  rows where the candidate's nll is lower or higher, however slightly
  exact_rows    rows whose text fields all match

Without --ids, two files cut short at the same row still compare as complete. Neighboring
targets share most of their context, so rows are not independent samples. The numbers
describe this one text, and no pass threshold is implied.

exit status: 0 compared, 1 rows differ with --exact, 2 invalid or incomplete input""",
    )
    parser.add_argument("reference", type=Path, help="TSV from the reference run")
    parser.add_argument("candidate", type=Path, help="TSV from the candidate run")
    parser.add_argument("--ids", type=Path, metavar="FILE",
                        help="token IDs separated by commas or whitespace, checked from --start to the last ID")
    parser.add_argument("--start", type=int, metavar="INDEX", help="first expected index, required with --ids")
    parser.add_argument("--limit", type=int, metavar="N",
                        help="expect only the first N IDs, for runs made with test_quality --limit N")
    parser.add_argument("--exact", action="store_true", help="exit 1 if any row differs, ignoring line endings")
    args = parser.parse_args(argv)
    if (args.ids is None) != (args.start is None):
        parser.error("use --ids and --start together")
    if args.limit is not None and args.ids is None:
        parser.error("--limit requires --ids")

    try:
        reference = read_rows(args.reference)
        candidate = read_rows(args.candidate)
        if args.ids is not None:
            ids = read_ids(args.ids)
            if args.limit is not None:
                if not 1 <= args.limit <= len(ids):
                    raise ValueError(f"--limit must be in 1..{len(ids)}")
                ids = ids[:args.limit]
            if not 0 <= args.start < len(ids):
                raise ValueError(f"--start must be in 0..{len(ids) - 1}")
            check_ids(args.reference, reference, ids, args.start)
            check_ids(args.candidate, candidate, ids, args.start)
        check_pair(reference, candidate)

        pairs = list(zip(reference, candidate))
        report = [f"indices={span(reference)} ids={'checked' if args.ids is not None else 'unchecked'}",
                  summarize("all", pairs)]
        for case, group in ((f"index<{SPLIT}", [pair for pair in pairs if pair[0].index < SPLIT]),
                            (f"index>={SPLIT}", [pair for pair in pairs if pair[0].index >= SPLIT])):
            if group:
                report.append(summarize(case, group))
        report += largest_changes(pairs)
    except (OSError, OverflowError, ValueError) as error:
        print(f"{parser.prog}: {error}", file=sys.stderr)
        return 2

    print("\n".join(report))
    return int(args.exact and any(ref.fields != cand.fields for ref, cand in pairs))


if __name__ == "__main__":
    sys.exit(main())
