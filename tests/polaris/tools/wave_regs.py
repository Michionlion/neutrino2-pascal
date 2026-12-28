import os
import subprocess
import sys


def parse(f):
    txt = subprocess.check_output([os.environ.get("LLVM_READOBJ", "llvm-readobj"), "--notes", f], text=True)
    for part in txt.split("  - .args:")[1:]:
        props = dict(
            tuple(x.strip().split(":", 1)) for x in part.splitlines() if x.startswith("    .") and ":" in x
        )
        yield (
            props[".name"].strip(),
            *[
                int(props[key])
                for key in (
                    ".group_segment_fixed_size",
                    ".private_segment_fixed_size",
                    ".vgpr_count",
                    ".vgpr_spill_count",
                    ".sgpr_count",
                    ".sgpr_spill_count",
                )
            ],
        )


if __name__ == "__main__":
    rows = list(parse(sys.argv[1]))
    print("name,lds,private,vgpr,vgpr-spill,sgpr,sgpr-spill")
    for row in sorted(rows, key=lambda x: (x[2], x[3]), reverse=True):
        print(",".join(map(str, row)))
