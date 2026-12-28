#!/usr/bin/env python3
"""Check all 65 generated IDs and the two complete score vectors at every length."""

import argparse
from pathlib import Path

import trace_tables


def outputs(directory, *, archived_passes=None):
    """Only pre-counter archives need an explicit INT8 pass count."""
    sample = directory / "sample"
    if (sample / "state").read_text().strip() != "finished 0":
        raise ValueError(f"Incomplete run in {directory}")
    rows = {}
    traced = set()
    for line in (sample / "log").read_text().splitlines():
        if not line.startswith("ROW "):
            continue
        row = dict(field.split("=", 1) for field in line.split()[1:])
        traced.add("sample" in row)
        if archived_passes is None or "sample" not in row or "decode_us" in row:
            trace_tables.check_rates(row)
        n = int(row["n"])
        if n in rows or n <= 0:
            raise ValueError(f"Invalid or duplicate prompt length {n} in {directory}")
        prefix = f"{int(row['sample'])}-" if "sample" in row else ""
        stem = sample / f"{prefix}{n}"
        ids = [int(v) for v in stem.with_suffix(".ids").read_text().splitlines()]
        if len(ids) != 65 or any(v < 0 or v >= 200058 for v in ids):
            raise ValueError(f"Invalid IDs for {stem}")
        for suffix in (".first", ".f32"):
            if stem.with_suffix(suffix).stat().st_size != 200058 * 4:
                raise ValueError(f"Invalid score size in {stem}{suffix}")
        rows[n] = stem
    if not rows:
        raise ValueError(f"No samples in {directory}")
    if (
        len(traced) != 1
        or ("CHUNK " in (sample / "log").read_text()) != next(iter(traced))
        or (sample / "events.tsv").is_file() != next(iter(traced))
    ):
        raise ValueError(f"Inconsistent trace artifacts in {directory}")
    if True in traced:
        int8_passes = (
            archived_passes
            if archived_passes is not None
            else int(trace_tables.configuration(sample)["int8"])
        )
        for _ in trace_tables.checked_chunks(sample, trace_tables.read(sample), int8_passes):
            pass
    return rows


def compare(reference, candidate):
    if reference.keys() != candidate.keys():
        raise ValueError(f"Different prompt lengths {sorted(reference)} and {sorted(candidate)}")
    for n, a in reference.items():
        for suffix in (".ids", ".first", ".f32"):
            b = candidate[n]
            if a.with_suffix(suffix).read_bytes() != b.with_suffix(suffix).read_bytes():
                raise ValueError(f"Mismatch between {a}{suffix} and {b}{suffix}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        ref = outputs(args.reference)
        for directory in args.candidate:
            compare(ref, outputs(directory))
            print(f"PASS {directory} at {sorted(ref)}")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
