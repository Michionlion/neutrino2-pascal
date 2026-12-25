#!/usr/bin/env python3
"""Download the picture encoder of Inkling-2-Mini (607 MiB, Apache-2.0) for neutrino2 --vision.

Inkling-2-Mini is one 3.9 GB file. This reads its index and then only the byte range that holds the encoder's tensors (model.visual.*).

Usage: tools/fetch_vision.py [OUT]   (default: models/inkling-2-mini-vision.safetensors)
"""
import hashlib, json, pathlib, struct, sys, urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
URL = "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c/model-00001-of-00001.safetensors"
SHA256 = "2d43e37dcc86ed0a3bcde1ec79d6d8bfd54ca3aab54defb50aafc1b80eee41c7"     # of the file this writes


def read(start, end):       # end is exclusive
    r = urllib.request.urlopen(urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end - 1}"}), timeout=60)
    if r.status != 206:
        sys.exit("the server ignored the byte range")
    return r


def main():
    out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "models" / "inkling-2-mini-vision.safetensors"
    size = struct.unpack("<Q", read(0, 8).read())[0]
    index = json.loads(read(8, 8 + size).read())
    tensors = sorted((t["data_offsets"], name, t) for name, t in index.items() if name.startswith("model.visual."))
    first, last = tensors[0][0][0], tensors[-1][0][1]
    if sum(b - a for (a, b), _, _ in tensors) != last - first:
        sys.exit("the encoder's tensors are not in one piece")
    head = json.dumps({name: {"dtype": t["dtype"], "shape": t["shape"], "data_offsets": [a - first, b - first]} for (a, b), name, t in tensors},
                      separators=(",", ":")).encode()
    head += b" " * (-len(head) % 8)

    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    digest, done, total = hashlib.sha256(), 0, last - first
    with open(part, "wb") as f, read(8 + size + first, 8 + size + last) as r:
        piece = struct.pack("<Q", len(head)) + head
        while piece:
            f.write(piece)
            digest.update(piece)
            piece = r.read(1 << 20)
            done += len(piece)
            print(f"\r{done >> 20} of {total >> 20} MiB", end="", flush=True)
    print()
    if digest.hexdigest() != SHA256:
        sys.exit(f"wrong SHA-256 {digest.hexdigest()}: {part} is damaged or incomplete, try again")
    part.replace(out)
    print(f"wrote {out}: start the server with --vision {out}")


if __name__ == "__main__":
    main()
