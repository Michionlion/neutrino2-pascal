#!/usr/bin/env python3
"""Compare the six Neutrino-2 public logit dumps without running the engine."""

import argparse
import heapq
import math
from pathlib import Path
import struct
import sys


MODES = ("fp16", "q8", "q4")
LENGTHS = (150, 1100)
LOGITS = struct.Struct("<200058f")  # Neutrino2Engine::VOCAB, one logit per token.


def read_logits(directory, case):
    path = directory / f"{case}.f32"
    if not path.exists():
        alternative = directory / f"{case}-256.f32"
        if not alternative.exists():
            raise ValueError(f"{directory}: missing {path.name} or {alternative.name}")
        path = alternative

    with path.open("rb") as stream:
        raw = stream.read(LOGITS.size + 1)
    if len(raw) != LOGITS.size:
        raise ValueError(f"{path}: expected exactly {LOGITS.size} bytes of float32 logits")

    logits = LOGITS.unpack(raw)
    for token, logit in enumerate(logits):
        if not math.isfinite(logit):
            raise ValueError(f"{path}: nonfinite logit at token {token}")
    return raw, logits


def top_five(logits):
    return heapq.nsmallest(5, range(len(logits)), key=lambda token: (-logits[token], token))


def log_softmax(logits):
    peak = max(logits)
    log_scale = math.log(math.fsum(math.exp(logit - peak) for logit in logits))
    return (logit - peak - log_scale for logit in logits)


def kl_term(log_p, log_q):
    # Sum p*log(p/q) + q - p to avoid canceling positive and negative terms.
    log_ratio = log_p - log_q
    if log_ratio >= -1.0:
        return math.exp(log_p) * (math.expm1(-log_ratio) + log_ratio)
    return math.exp(log_q) + math.exp(log_p) * (log_ratio - 1.0)


def summarize(case, reference, candidate, exact):
    differences = [a - b for a, b in zip(reference, candidate)]
    max_error = max(map(abs, differences))
    rms = math.sqrt(math.fsum(diff * diff for diff in differences) / len(differences))
    ref_top = top_five(reference)
    candidate_top = top_five(candidate)
    top_five_overlap = len(set(ref_top).intersection(candidate_top))
    kl = math.fsum(kl_term(p, q) for p, q in zip(log_softmax(reference), log_softmax(candidate)))
    return (
        f"{case} bytes={'equal' if exact else 'differ'} max_abs={max_error:.9g} rms={rms:.9g} "
        f"top1={ref_top[0]}/{candidate_top[0]} top5_overlap={top_five_overlap}/5 kl={kl:.9g}"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare fp16, q8, and q4 logits at 150 and 1100 prompt tokens.",
        epilog=(
            "Each directory must contain six raw little-endian float32 dumps named MODE-LENGTH.f32 "
            "or MODE-LENGTH-256.f32. Top-1 lists reference/candidate token IDs. "
            "Top-5 measures set overlap. Ties favor the smaller token ID. "
            "KL(reference || candidate) uses temperature 1 and is reported in nats."
        ),
    )
    parser.add_argument("reference", type=Path, help="directory containing the reference dumps")
    parser.add_argument("candidate", type=Path, help="directory containing the candidate dumps")
    parser.add_argument("--exact", action="store_true", help="exit 1 if any file differs byte for byte")
    args = parser.parse_args(argv)

    rows = []
    all_equal = True
    try:
        for mode in MODES:
            for length in LENGTHS:
                case = f"{mode}-{length}"
                ref_raw, ref_logits = read_logits(args.reference, case)
                candidate_raw, candidate_logits = read_logits(args.candidate, case)
                equal = ref_raw == candidate_raw
                rows.append(summarize(case, ref_logits, candidate_logits, equal))
                all_equal = all_equal and equal
    except (OSError, ValueError) as error:
        print(f"{parser.prog}: {error}", file=sys.stderr)
        return 2

    print("\n".join(rows))
    return int(args.exact and not all_equal)


if __name__ == "__main__":
    sys.exit(main())
