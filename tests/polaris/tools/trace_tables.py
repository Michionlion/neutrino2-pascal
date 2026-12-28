import csv
import itertools
import math
import re
import statistics as st
from collections import Counter, defaultdict
from contextlib import ExitStack

from dispatch import check_dispatch


def cat(k):
    if k.startswith(("n2_attn_", "n2_oproj_", "n2_i8_attn_", "n2_i8_oproj_")):
        return "dense"
    if k.startswith("n2_gqa_"):
        return "attention"
    if k.startswith(("n2_moe_gu_", "n2_moe_dn_")):
        return "experts"
    if k.startswith("n2_kv_qkv_"):
        return "kv_prep"
    if k.startswith("n2_msg_gate_"):
        return "msg_gate"
    if k.startswith(("n2_lmhead_", "n2_argmax_")):
        return "vocab"
    if k.startswith(("n2_router_", "n2_norm_router_", "n2_moe_", "n2_swiglu_")):
        return "routing"
    return "other"


def read(d):
    rows = {}
    for line in (d / "log").read_text().splitlines():
        if line.startswith("ROW "):
            row = dict(a.split("=", 1) for a in line.split()[1:])
            if int(row["sample"]) != len(rows):
                raise ValueError(f"Out of order sample in {d}")
            rows[len(rows)] = row
    return rows


def check_rates(row):
    n = int(row["n"])
    if n <= 0:
        raise ValueError("Invalid prompt length")
    known = {128: "ae3419dc1fb5359b", 2049: "5faf5719f5af1297"}
    if n in known and row.get("hash") != known[n]:
        raise ValueError("Unexpected public prompt hash")

    def rate(field, count, us):
        if us <= 0 or not math.isclose(float(row[field]), 1e6 * count / us, rel_tol=0, abs_tol=0.000050001):
            raise ValueError(f"Inconsistent {field} rate after {n} prompt tokens")

    if "sample" in row:
        if (row["eager"], row["graphs"]) != ("6", "58"):
            raise ValueError("Incomplete eager and graph steps")
        rate("pp", n, float(row["wall"]) * 1000)
        rate("tg", 64, int(row["decode_us"]))
    else:
        if (row["reuse"], row["generated"], row["post"], row["graphs"]) != ("0", "65", "64", "64"):
            raise ValueError("Unexpected reuse or continuation counters")
        if int(row["first"]) > int(row["decode"]):
            raise ValueError("Decode began before the first prediction")
        for field, count, begin, end, duration in [
            ("pp", n, "start", "first", "ttft_ms"),
            ("tg", 64, "decode", "stop", "tg_ms"),
        ]:
            us = int(row[end]) - int(row[begin])
            if float(row[duration]) != us / 1000:
                raise ValueError(f"Inconsistent {duration}")
            rate(field, count, us)


def events(d, rows):
    expected = [
        "sample",
        "phase",
        "pos",
        "t",
        "seq",
        "pass",
        "layer",
        "sliding",
        "stage",
        "kernel",
        "gx",
        "gy",
        "gz",
        "bx",
        "by",
        "bz",
        "us",
    ]
    with open(d / "events.tsv", "rb") as raw:
        raw.seek(-1, 2)
        if raw.read(1) != b"\n":
            raise ValueError(f"Incomplete final launch in {d}")
    with open(d / "events.tsv") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if reader.fieldnames != expected:
            raise ValueError(f"Invalid launch header in {d}")
        for x in reader:
            if None in x or not re.fullmatch(r"\d+\.\d{5}", x["us"] or ""):
                raise ValueError(f"Malformed launch duration in {d} at line {reader.line_num}")
            if int(x["sample"]) not in rows:
                raise ValueError(f"Event has no result row in {d}")
            yield x


def configuration(d):
    settings = [
        dict(word.split("=", 1) for word in line.split()[1:])
        for line in (d / "log").read_text().splitlines()
        if line.startswith("MEM ")
    ]
    if len(settings) != 1 or not 0 <= int(settings[0]["int8"]) <= 48:
        raise ValueError(f"Missing or invalid run header in {d}")
    return settings[0]


def checked_chunks(d, rows, passes):
    """Match every launch to the logged chunk, including the six eager steps."""
    logs = (d / "log").read_text().splitlines()
    if not rows or not 0 <= passes <= 48:
        raise ValueError(f"Invalid run header in {d}")
    if any(line.startswith("MEM ") for line in logs):
        mem = configuration(d)
        kv = mem["kv"]
        if kv not in {"q8", "fp16", "q4", "q8q4"} or int(mem["int8"]) != passes:
            raise ValueError(f"Invalid cache or INT8 mode in {d}")
        if any(r["chunk"] != mem["chunk"] for r in rows.values()):
            raise ValueError(f"Unexpected chunk limit in {d}")
    elif not passes and any("KV[Q8_0@" in line for line in logs):
        # The original Q8 recordings predate the configurable precision driver.
        kv = "q8"
    else:
        raise ValueError(f"Unknown trace configuration in {d}")
    overlay = d.parent / "include/n2_engine.h"
    layout = [line for line in logs if line.startswith("LAYOUT ")]
    cpp = overlay.read_text() if overlay.is_file() else ""
    split, tile, wide_tile, boundary = 16, 0, 0, 256
    if layout or "trace_wide_rows" in cpp:
        pattern = (
            r"LAYOUT wide_rows=([234])(?: split=(8|9|1[0-6]) tile=(0|32|64)"
            r"(?: wide_tile=(0|32|64)(?: boundary=(128|256))?)?)?"
        )
        match = re.fullmatch(pattern, layout[0]) if len(layout) == 1 else None
        if (not match or ("// trace tile layout" in cpp and not match[2])
                or ("// trace tile layout v2" in cpp and not match[4])
                or ("// trace tile layout v3" in cpp and not match[5])):
            raise ValueError(f"Missing or invalid projection layout in {d}")
        wide_rows = int(match[1])
        if match[2]:
            split, tile = int(match[2]), int(match[3])
            wide_tile = int(match[4]) if match[4] else tile
            boundary = int(match[5]) if match[5] else 256
            if boundary == 128 and (tile, wide_tile) != (32, 64):
                raise ValueError(f"Inconsistent projection boundary in {d}")
            allowed = {(16, 0, 0), (16, 64, 64) if passes else (10, 32, 64 if match[4] else 32)}
            if (split, tile, wide_tile) not in allowed:
                raise ValueError(f"Unexpected prefill rules for {passes} INT8 passes in {d}")
    else:
        # Historical runs predate the layout record.
        wide_rows = 2 if cpp and "n2_launch::WideRows" not in cpp else 3
    chunks = (dict(x.split("=", 1) for x in s.split()[1:]) for s in logs if s.startswith("CHUNK "))

    def key(e):
        return int(e["sample"]), e["phase"], int(e["pos"]), int(e["t"])

    launch_groups = itertools.groupby(events(d, rows), key)
    i = pos = eager_us = 0
    active_ms = wall_ms = 0.0
    for log, (group, launches) in zip(chunks, launch_groups, strict=True):
        sample, phase, start, t = group
        if sample != i or start != pos or i not in rows:
            raise ValueError(f"Noncontiguous trace at {group}")
        n = int(rows[i]["n"])
        if group != (int(log["sample"]), log["kind"], int(log["pos"]), int(log["t"])):
            raise ValueError(f"Chunk log disagrees at {group}")
        left, cap = n - pos, int(rows[i]["chunk"])
        align = wide_tile if left > boundary else tile
        expected = 1
        if left > cap:
            expected = cap - (pos + cap) % 16 if cap > 16 else cap
        elif align and left > align and left % align == 1:
            expected = left - 1
        elif left > 0:
            expected = 8 if 9 <= left <= split else left
        if phase != ("pp" if left > 0 else "tg") or t != expected or t < 1:
            raise ValueError(f"Invalid phase or length at {group}")
        batch = list(launches)
        if int(log["calls"]) != len(batch) or int(log["zeros"]) != 0:
            raise ValueError(f"Launch count mismatch at {group}")
        us = peak = 0
        for j, e in enumerate(batch):
            if (
                j != int(e["seq"])
                or e["by"] != "1"
                or e["bz"] != "1"
                or any(int(e[x]) <= 0 for x in ("gx", "gy", "gz", "bx"))
            ):
                raise ValueError(f"Invalid launch sequence or dimensions at {group}, event {j}")
            dt = float(e["us"])
            if not 0 < dt < 5e6:
                raise ValueError(f"Invalid launch duration at {group}, event {j}")
            us += dt
            peak = max(peak, dt)
        if not math.isclose(us / 1000, float(log["active_ms"]), abs_tol=0.00055) or not math.isclose(
            peak / 1000, float(log["max_ms"]), abs_tol=0.000501
        ):
            raise ValueError(f"Launch times disagree at {group}")
        elapsed = float(log["wall_ms"])
        if not math.isfinite(elapsed) or not 0 < us / 1000 <= elapsed * 1.01 + 0.01:
            raise ValueError(f"Implausible wall time at {group}")
        if phase == "pp":
            active_ms += us / 1000
            wall_ms += elapsed
        else:
            eager_us += round(elapsed * 1000)
        pos += t
        check_dispatch(batch, pos >= n, t, passes, start, kv, wide_rows)
        if pos == n:
            if not math.isclose(float(rows[i]["active"]), active_ms, abs_tol=0.01) or not math.isclose(
                float(rows[i]["wall"]), wall_ms, abs_tol=0.0001
            ):
                raise ValueError(f"Chunk totals disagree for sample {i} in {d}")
            active_ms = wall_ms = 0.0
        yield log, batch
        if pos == n + 6:
            # Old traces have none of these fields. A partial record is invalid.
            row = rows[i]
            if {"eager", "graphs", "decode_us"} & row.keys():
                check_rates(row)
                total_us = int(row["decode_us"])
            else:
                # Archived runs timed all 64 steps including event export.
                # Their rate was rounded to four decimal places.
                lower_rate = float(row["tg"]) - 0.00005
                if not math.isfinite(lower_rate) or lower_rate <= 0:
                    raise ValueError(f"Invalid archived decode rate in {d}")
                total_us = 64e6 / lower_rate
            if eager_us >= total_us:
                raise ValueError(f"Decode duration too short for six eager steps in {d}")
            eager_us = 0
            i += 1
            pos = 0
    if i != len(rows) or pos:
        raise ValueError(f"Incomplete trace in {d}")


def summary(xs, tot):
    v = sorted(xs)
    return [
        len(v),
        f"{sum(v) / 1000:.5f}",
        f"{100 * sum(v) / tot:.4f}",
        f"{st.mean(v):.4f}",
        f"{st.median(v):.4f}",
        f"{v[math.ceil(len(v) * 0.9) - 1]:.4f}",
        f"{max(v):.4f}",
    ]


def tables(out, base, tags, passes):
    with ExitStack() as files:

        def report(path, fields):
            f = files.enter_context(path.open("x", newline=""))
            w = csv.writer(f, delimiter="\t", lineterminator="\n")
            w.writerow(fields.split())
            return w

        out.mkdir()
        write(out, base, tags, report, passes)


def write(out, base, tags, report, passes):
    cols = "run n cap phase"
    suffix = "calls ms percent mean_us p50_us p90_us max_us"
    a = report(out / "kernels.tsv", cols + " category name " + suffix + " vgpr lds scratch")
    b = report(out / "groups.tsv", cols + " category " + suffix)
    c = report(out / "passes.tsv", cols + " pass layer sliding category " + suffix)
    p = report(out / "chunks.tsv", cols + " pos size category " + suffix)
    q = report(out / "grid.tsv", cols + " name grid block " + suffix)
    x = report(out / "runs.tsv", "run n cap prompt_active_ms prompt_wall_ms pp_ts tg_ts ids logits")
    with (base / "regs.csv").open() as fd:
        regs = {r["name"]: r for r in csv.DictReader(fd)}
    for tag in tags:
        d = base / tag
        if (d / "state").exists() and not (d / "state").read_text().strip().endswith(" 0"):
            raise ValueError(f"Incomplete run {tag}")
        rows = read(d)
        k = defaultdict(lambda: defaultdict(list))
        groups = defaultdict(lambda: defaultdict(list))
        chunks = defaultdict(lambda: defaultdict(list))
        layer = defaultdict(lambda: defaultdict(list))
        grids = defaultdict(lambda: defaultdict(list))
        tot = Counter()
        ct = Counter()
        for s in itertools.chain.from_iterable(batch for _, batch in checked_chunks(d, rows, passes)):
            rn = int(s["sample"])
            row = rows[rn]
            key = tag, int(row["n"]), int(row["chunk"]), s["phase"]
            name = s["kernel"]
            us = float(s["us"])
            g = cat(name)
            if not (0 < us < 5e6 and name in regs):
                raise ValueError(f"Invalid duration or missing metadata for {name} in {d}")
            k[key][(name,)].append(us)
            groups[key][(g,)].append(us)
            tot[key] += us
            layer[key][(s["pass"], s["layer"], s["sliding"], g)].append(us)
            grids[key][
                (
                    name,
                    "x".join(s[z] for z in ["gx", "gy", "gz"]),
                    "x".join(s[z] for z in ["bx", "by", "bz"]),
                )
            ].append(us)
            part = s["pos"], s["t"]
            chunks[key][(*part, g)].append(us)
            ct[(key, *part)] += us
        for row in rows.values():
            x.writerow(
                [
                    tag,
                    row["n"],
                    row["chunk"],
                    row["active"],
                    row["wall"],
                    row["pp"],
                    row["tg"],
                    row["ids"],
                    row["logits"],
                ]
            )
            if not tot:
                raise ValueError(f"No events for {tag}")
            actual = tot[tag, int(row["n"]), int(row["chunk"]), "pp"] / 1e3
            if abs(actual - float(row["active"])) >= 0.01:
                raise ValueError(f"Event times do not add up in {tag} for {row['n']}")
        for key in sorted(k):
            for g, w in [(k, a), (groups, b), (layer, c), (chunks, p), (grids, q)]:
                for fields, vals in sorted(g[key].items(), key=lambda y: -sum(y[1])):
                    extra = []
                    denom = tot[key]
                    if g is k:
                        m = regs[fields[0]]
                        extra = [m[n] for n in ["vgpr", "lds", "private"]]
                        fields = (cat(fields[0]), fields[0])
                    if g is chunks:
                        denom = ct[(key, *fields[:2])]
                    w.writerow([*key, *fields, *summary(vals, denom), *extra])
        print(tag, len(rows), "runs", sum(len(v) for g in k.values() for v in g.values()), "launches")
