import sys
from pathlib import Path

base = Path(sys.argv[1])
dest = Path(sys.argv[2])
dest.mkdir(exist_ok=True, parents=True)
s = (base / "src/n2_engine.h").read_text()


def inject(match, extra, times=1):
    global s
    if s.count(match) != times:
        raise ValueError(f"Profiling hook changed at {match!r}")
    s = s.replace(match, match + "\n" + extra)


inject(
    "            auto& kv = passes[p];",
    "            trace::pass=p; trace::layer=l; trace::sliding=L.is_sliding;",
    2,
)
inject("uint32_t bz, void** args) {", "        trace::bucket=bucket;")
# The norm and vocabulary head belong to the chunk, outside the final recurrent pass.
reset = "        trace::pass=trace::layer=trace::sliding=-1;"
inject(
    "        // The argmax is always included, so that one graph serves both greedy & sampled decoding.",
    reset,
)
inject("        // The final norm: the drafter's fourth tap, and what the head reads.", reset)
# The baseline used two row tiles and had no WideRows constant.
wide = "n2_launch::WideRows" if "n2_launch::WideRows" in s else "2"
(dest / "n2_engine.h").write_text(s + f"\n// trace tile layout v3\nconstexpr int trace_wide_rows = {wide};\n")
