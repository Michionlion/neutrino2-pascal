"""Validate Neutrino 2 launches for the measured Polaris builds."""

import itertools
from math import ceil

PREDICTION = [
    ("n2_res_rmsnorm_r51_s5", 2, 1, 1, 3, 256),
    ("n2_lmhead_t1_nf4_t1", 12, 1024, 1, 1, 192),
    ("n2_lmhead_t0_ctrl_t1", 12, 58, 1, 1, 128),
    ("n2_lmhead_t2_nf3_t1", 12, 2048, 1, 1, 192),
    ("n2_lmhead_t3_trellis_t1", 12, 795, 1, 1, 128),
    ("n2_argmax_stage1", 12, 256, 1, 1, 256),
    ("n2_argmax_stage2", 12, 1, 1, 1, 256),
]
LAYERS = (*range(6), *(tuple(range(6, 18)) * 3), *range(18, 24))


def signature(e):
    return (e["kernel"], *(int(e[k]) for k in ("stage", "gx", "gy", "gz", "bx")))


def wide(t):
    return t >= 97 and (t > 256 or (t - 1) % 64 >= 32)


def projections(t, nq, p, sliding, i8, wide_rows):
    prefix = "n2_i8_" if i8 else "n2_"
    nf = "nf5" if 6 <= LAYERS[p] < 18 else "nf4"

    def grid(op, n, rows, stage):
        big = not i8 and wide(n)
        tiles = ceil(n / (64 if i8 or big else 32))
        paired = big and wide_rows > 2 and tiles % 2 == 0
        width = 3 if i8 else wide_rows if big else 2
        return (
            prefix + op + ("_batch_wide" if big else "_batch"),
            stage,
            2 if paired else tiles,
            rows // width,
            tiles // 2 if paired else 1,
            256,
        )

    if i8:
        streams = 3 if not sliding or 18 <= p < 42 else 1
        yield ("n2_dense_quant", 4, ceil(streams * 18 * t / 4), 1, 1, 128)
    if t <= 8:
        yield (prefix + f"attn_qkv_{nf}_t{t}", 4, 272 if t <= 4 else 136, 1, 1, 192)
    else:
        yield grid("attn_q", nq, 204, 4)
        big = not i8 and wide(t)
        yield (
            prefix + "attn_kv_batch_" + nf + ("_wide" if big else ""),
            4,
            ceil(t / (64 if i8 or big else 32)),
            32,
            1,
            256,
        )
    if i8:
        yield ("n2_dense_quant", 7, 6 * nq, 1, 1, 128)
    if t == 1:
        yield (prefix + "oproj_sconv_resid_1tok", 7, 72, 1, 1, 256)
    elif nq <= 8:
        lengths = [nq] if nq <= (4 if i8 else 7) else [(nq + 1) // 2, nq // 2]
        for count in lengths:
            yield (prefix + f"oproj_t{count}", 7, 72, 1, 1, 256)
    else:
        yield grid("oproj", nq, 72, 7)


def attention(pos, t, nq, sliding, kv):
    if t == 1:
        yield ("n2_kv_qkv_prep_1tok", 5, 40, 1, 1, 128)
        if pos < 256 and (kv == "q8" or (kv == "q8q4" and sliding)):
            yield ("n2_gqa_q8_direct", 6, 24, 1, 1, 512)
        else:
            yield ("n2_gqa_splitk_stage1", 6, 8, 16, 1, 128)
            yield ("n2_gqa_reduce_h8q3", 6, 24, 1, 1, 128)
        return
    # Prepare every row, including any K/V-only part of the last pass.
    # Half precision writes back after a tile reads the old ring. Packed
    # caches wait until the entire chunk has consumed its previous rows.
    start = max(0, ((pos + t - nq) // 16) * 16 - pos)
    packed = kv != "fp16" and t > 8
    offset = 0
    while offset < t:
        n = t - offset
        if n > 128:
            n = 128 - (pos + offset) % 16
        if offset < start:
            n = min(n, start - offset)
        if packed:
            yield ("n2_kv_qkv_prep_prompt", 5, 19, n, 1, 128)
        else:
            yield ("n2_kv_qkv_prep_chunk", 5, 40, n, 1, 128)
        for _ in range(2):
            yield ("n2_sconv_state_commit", 5, 4, 1, 1, 256)
        if offset < start:
            if kv == "fp16":
                yield ("n2_kv_commit_chunk", 0, 8, n, 1, 128)
            offset += n
            continue
        if kv == "fp16":
            yield ("n2_gqa_chunk_stage1", 6, 8, 16, n, 128)
            yield ("n2_kv_commit_chunk", 0, 8, n, 1, 128)
        elif t <= 8:
            width = 2 if t == 2 else 4 if t <= 4 else 8
            yield (f"n2_gqa_batch_stage1_g{width}", 6, 8, 16, 1, 96)
        else:
            suffix = "_window" if sliding else "_q4" if kv in ("q4", "q8q4") else ""
            yield ("n2_gqa_batch_stage1" + suffix, 6, 8, 16, ceil(((pos + offset) % 16 + n) / 16), 256)
        yield ("n2_gqa_reduce_h8q3", 6, 24, n, 1, 128)
        offset += n
    if kv != "fp16":
        yield ("n2_kv_commit_chunk", 0, 8, t, 1, 128)


def expert_ops(t, tokens):
    """Polaris group and projection launches, in engine order."""
    if t == 1:
        yield ("n2_moe_gu_swiglu_1tok", 9, 4, 8, 9, 256)
        yield ("n2_moe_dn_reduce_1tok", 11, 36, 8, 1, 128)
        return
    yield ("n2_moe_group", 8, 1, 1, 1, 256)
    slots = 8 * tokens
    for op, stage, x in (("gu", 9, 36), ("dn", 11, 18)):
        yield (f"n2_moe_{op}_small", stage, x, min(128, slots), 1, 256)
        if tokens > 8:
            # The engine launches a pack before each 8- or 16-token projection.
            mid = min(128, slots // 3)
            large = min(slots // 9, (slots + 128 * 7) // 16)
            for label, y, block in (("grouped", mid, 128), ("large", large, 256)):
                yield ("n2_moe_pack", stage, x, y, 1, block)
                yield (f"n2_moe_{op}_{label}", stage, x, y, 1, 256)
        if op == "gu":
            yield ("n2_swiglu_r51_dn", 10, 8, tokens, 1, 128)
    yield ("n2_moe_wsum_chunk", 11, 9, tokens, 1, 256)


def fused_norms(t, p, layer, sliding):
    if t != 1:
        return
    # The recurrent message gates already mixed their inputs on passes 18–41.
    mixed = 18 <= p < 42
    if 6 <= layer < 18:
        states = 1 if mixed else 1 + ceil(layer / 6)
        streams = 3 if mixed or not sliding else 1
        yield (f"n2_norm_eora_s{states}", 2, 16 + 3 * streams, 1, 1, 256)
    states = 1 if mixed else 2 + layer // 6
    yield (f"n2_norm_router_s{states}", 8, 20, 1, 1, 256)


def pipeline(pos, t, nq, te, p, layer, sliding, kv, i8, wide_rows):
    dense = list(projections(t, nq, p, sliding, i8, wide_rows))
    norms = list(fused_norms(t, p, layer, sliding))
    yield from (op for op in norms if op[1] == 2)
    yield from (op for op in dense if op[1] == 4)
    yield from attention(pos, t, nq, sliding, kv)
    yield from (op for op in dense if op[1] == 7)
    if t == 1:
        yield from (op for op in norms if op[1] == 8)
    else:
        if te <= 8:
            yield ("n2_router_logits_t4", 8, 32, ceil(te / 4), 1, 128)
        else:
            yield ("n2_router_logits_batch", 8, 2, ceil(te / 4), 1, 256)
        yield ("n2_router_select_top8", 8, 1, te, 1, 32)
    yield from expert_ops(t, te)


def check_dispatch(batch, head, t, passes, pos, kv, wide_rows):
    if head:
        if [signature(e) for e in batch[-7:]] != PREDICTION:
            raise ValueError("Invalid final predictions")
        if any((e["pass"], e["layer"], e["sliding"]) != ("-1", "-1", "-1") for e in batch[-7:]):
            raise ValueError("Invalid prediction labels")
        batch = batch[:-7]
    groups = itertools.groupby(batch, lambda e: e["pass"])
    for p, (tag, group) in zip(range(48), groups, strict=True):
        layer = LAYERS[p]
        sliding = layer % 6 != 5
        events = list(group)
        if int(tag) != p or any(int(e["layer"]) != layer or int(e["sliding"]) != sliding for e in events):
            raise ValueError(f"Invalid pass, layer or attention mode at pass {p}")
        # Only the last pass can drop rows that the two short convolutions no longer need.
        nq = 6 + int(head) if p == 47 and t > 8 else t
        te = 3 + int(head) if p == 47 and t > 8 else t
        expected = list(pipeline(pos, t, nq, te, p, layer, sliding, kv, p >= 48 - passes, wide_rows))
        families = ("n2_attn_", "n2_i8_", "n2_oproj_", "n2_dense_quant", "n2_norm_eora_", "n2_norm_router_",
                    "n2_kv_", "n2_gqa_", "n2_router_", "n2_moe_", "n2_swiglu_")
        actual = []
        for e in events:
            k = e["kernel"]
            if k.startswith(families) or e["stage"] in ("5", "6", "9", "10"):
                actual.append(signature(e))
            if k.startswith(("n2_argmax_", "n2_lmhead_")):
                raise ValueError("Misplaced final predictions")
        if actual != expected:
            a, b = next((a, b) for a, b in itertools.zip_longest(actual, expected) if a != b)
            raise ValueError(f"Invalid {kv} launch at pass {p}, T={t}, position {pos}. Expected {b}, got {a}")
