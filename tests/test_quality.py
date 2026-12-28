"""Run src/test_quality.cpp on the CPU against a scripted engine and check every row independently."""

from array import array
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, localcontext
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

ROOT = Path(__file__).resolve().parent.parent
CXX = os.environ.get("CXX", "g++")
VOCAB = 200058
HEADER = "index\ttarget\tnll\ttop1\ttop2\ttop3\ttop4\ttop5"
# The "weights" are text: the common logit, then lines of prefix length, token and its logit. Lines that start with a word
# instead limit the chunk size (room) or break the engine (the others).
ENGINE = r"""
#pragma once
#include "state_store.h"
#include <fstream>
#include <functional>
#include <map>
constexpr bool POLARIS = false, BLACKWELL = false;
enum KvMode { KV_FP16, KV_Q8, KV_Q4, KV_Q8Q4 };
inline const char* kv_mode_name(KvMode m) { const char* names[] = {"fp16", "q8", "q4", "q8q4"}; return names[m]; }
inline bool parse_kv_mode(const std::string& s, KvMode& out) {
    for (KvMode m : { KV_FP16, KV_Q8, KV_Q4, KV_Q8Q4 }) if (s == kv_mode_name(m)) { out = m; return true; }
    return false;
}
struct PromptSnapshot { int rows = 0; };
struct ChunkRows { size_t at = 0; int n = 0; };
struct ReadHooks { std::function<void(size_t, double)> progress; };
struct Neutrino2Engine {
    static constexpr int VOCAB = 200058, MAX_CHUNK = 1024;
    struct { uint64_t identity = 0xabc; } W;
    bool use_cuda_graphs = true;
    int max_chunk = 1024, prefill_chunk = 512, max_seq = 0, int8_passes = 0, chunk_cap = 0, limit = MAX_CHUNK;
    static int parse_int8_passes(const std::string& s) {
        if (s == "49") throw std::runtime_error("--int8-passes must be 0-48");
        return std::stoi(s);
    }
    std::vector<uint32_t> read;
    std::map<size_t, std::vector<std::pair<size_t, float>>> script;
    float common = 0;
    std::string log, fault;                 // log: r reset, p poisoned K/V, then the chunks, * with rows
    size_t fault_at = 0;
    bool poisoned = false;
    void init(const std::string& path, int ctx, KvMode kv, uint64_t, int, bool) {
        max_seq = ctx;
        std::ifstream in(path);
        std::string first;
        in >> first;
        common = strtof(first.c_str(), nullptr);
        for (std::array<std::string, 3> line; in >> line[0] >> line[1] >> line[2];) {
            if (isdigit((unsigned char)line[0][0])) script[std::stoul(line[0])].push_back({ std::stoul(line[1]), strtof(line[2].c_str(), nullptr) });
            else if (line[0] == "room") limit = std::stoi(line[1]);
            else fault = line[0], fault_at = std::stoul(line[1]);
        }
        prefill_chunk = std::min(prefill_chunk, limit);
        chunk_cap = prefill_chunk > 1 ? prefill_chunk : 0;
        printf("[fake] %s ctx %d graphs %d chunk %d int8 %d\n", kv_mode_name(kv), ctx, use_cuda_graphs, prefill_chunk, int8_passes);
    }
    void after(size_t n, float* out) {      // logits after n tokens
        std::fill(out, out + VOCAB, common);
        for (auto [token, logit] : script[n]) out[token] = logit;
    }
    uint32_t forward_1tok(uint32_t id, bool head, float* out = nullptr) {
        if ((int)read.size() >= max_seq) throw std::runtime_error("Context length exceeded max_seq.");
        read.push_back(id);
        if (chunk_cap) log += " 1";
        if (head) after(read.size(), out);
        return 0;
    }
    void reset_cache() { read.clear(); poisoned = false; log += " r"; }
    void fill_kv(unsigned char value) { poisoned = value == 0xff && read.empty(); log += "p"; }
    uint32_t forward_chunk(const uint32_t* ids, int n, bool head, float* out, int until, PromptSnapshot snapshot = {}, ChunkRows* rows = nullptr) {
        if (n < 2 || n > chunk_cap || (int)read.size() + n > max_seq) throw std::runtime_error("bad chunk");
        if (snapshot.rows || !head || !poisoned || until < (int)read.size() + n) throw std::logic_error("bad call");
        if (rows) *rows = { read.size(), n };
        read.insert(read.end(), ids, ids + n);
        log += " " + std::to_string(n) + (rows ? "*" : "");
        after(read.size(), out);
        // drift: only this pass rounds differently. split: both passes differ from prefill().
        if ((fault == "drift" && rows && read.size() >= fault_at) || (fault == "split" && read.size() == fault_at)) out[77] += 0.25f;
        return 0;
    }
    void read_row(const ChunkRows& rows, int t, float* out) {
        if (t < 0 || t >= rows.n || rows.at + rows.n != read.size()) throw std::logic_error("bad row");
        after(rows.at + t + (fault == "shift" ? 0 : 1), out);
        if (fault == "drift" && rows.at + t + 1 >= fault_at) out[77] += 0.25f;
    }
    // Use a distinct INT8 boundary to check that the planner knows the selected precision.
    static size_t next_chunk(size_t at, size_t left, size_t step, bool int8 = false) {
        if (int8 && left <= step && left > 64 && left % 64 == 1) return left - 1;
        return left > step ? (step > 16 ? step - (at + step) % 16 : step) : left > 8 && left <= 16 ? std::min<size_t>(step, 8) : left;
    }
    uint32_t prefill(const std::vector<uint32_t>& ids, float* out, bool reuse, size_t*, const ReadHooks& hooks) {
        if (reuse) throw std::logic_error("bad call");
        reset_cache();
        while (read.size() < ids.size()) {
            const size_t at = read.size(), width = fault == "narrow" ? fault_at : prefill_chunk;
            const size_t n = next_chunk(at, ids.size() - at, width, int8_passes != 0);
            read.insert(read.end(), ids.begin() + at, ids.begin() + at + n);
            log += " " + std::to_string(n);
            if (fault == "short" && read.size() >= fault_at) return 0;
            hooks.progress(read.size(), 0);
        }
        after(read.size(), out);
        return 0;
    }
    ~Neutrino2Engine() {
        printf("[fake] read");
        for (uint32_t id : read) printf(" %u", id);
        printf("\n[fake] chunks%s\n", log.c_str());
    }
};
"""


def f32(value):
    return array("f", [value])[0]


@unittest.skipUnless(shutil.which(CXX), "needs a C++20 compiler")
class QualityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build = tempfile.TemporaryDirectory()
        cls.addClassCleanup(build.cleanup)
        build = Path(build.name)
        # A quoted include looks next to the source first, so the copy finds this engine.
        shutil.copy(ROOT / "src/test_quality.cpp", build)
        (build / "n2_engine.h").write_text(ENGINE)
        cls.exe = build / "test_quality"
        subprocess.run([CXX, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{ROOT / 'src'}",
                        str(build / "test_quality.cpp"), "-o", str(cls.exe)], check=True)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = Path(directory.name)
        self.tsv, self.dump = self.dir / "out.tsv", self.dir / "out.f32"

    def run_driver(self, ids, start, *options, common=0.0, script=None, engine=(), **kwargs):
        """script: {prefix length: {token: logit}}. ids: a list, or a path to a fixture. engine: its limits or faults."""
        weights = self.dir / f"weights{threading.get_ident()}"
        lines = [f"{n} {token} {logit!r}" for n, row in (script or {}).items() for token, logit in row.items()]
        weights.write_text("\n".join([repr(common), *lines, *engine]))
        if not isinstance(ids, Path):
            path = self.dir / "ids.txt"
            path.write_text(",".join(map(str, ids)))
            ids = path
        return subprocess.run([self.exe, "--weights", weights, "--ids-file", ids, "--start", str(start),
                               "--tsv", self.tsv, *map(str, options)], capture_output=True, text=True, **kwargs)

    def expected(self, target, common, row):
        """NLL and top five straight from the definition, with 60 digits."""
        with localcontext(prec=60):
            of = {token: Decimal(f32(logit)) for token, logit in row.items()}
            base = Decimal(f32(common))
            own = of.get(target, base)
            peak = max([base, *of.values()])
            total = sum(((logit - peak).exp() for logit in of.values()), (VOCAB - len(of)) * (base - peak).exp())
            nll = float(peak - own + total.ln())
        plain = [token for token in range(len(of) + 5) if token not in of][:5]
        ranked = sorted([*of, *plain], key=lambda token: (-of.get(token, base), token))
        return nll, ranked[:5]

    def check(self, result, ids, start, common, script):
        self.assertEqual(result.returncode, 0, result.stderr)
        raw = self.tsv.read_bytes()
        self.assertNotIn(b"\r", raw)
        self.assertTrue(raw.endswith(b"\n"))
        lines = raw.decode("ascii")[:-1].split("\n")
        self.assertEqual(lines[0], HEADER)
        self.assertEqual(len(lines) - 1, len(ids) - start)
        losses, correct = [], 0
        for index, line in enumerate(lines[1:], start):
            fields = line.split("\t")
            nll, top = self.expected(ids[index], common, script.get(index, {}))
            self.assertEqual([int(v) for v in fields[:2] + fields[3:]], [index, ids[index], *top])
            self.assertRegex(fields[2], r"^\d\.\d{16}e[+-]\d+$")
            self.assertTrue(math.isclose(float(fields[2]), nll, rel_tol=1e-14), (index, fields[2], nll))
            losses.append(float(fields[2]))
            correct += top[0] == ids[index]
        # Each token was read once and in order, and the last target not at all.
        self.assertIn("[fake] read " + " ".join(map(str, ids[:-1])) + "\n", result.stdout)
        mean, perplexity = map(float, re.search(r"Mean NLL (\S+) nats, perplexity (\S+),", result.stdout).groups())
        self.assertTrue(math.isclose(mean, math.fsum(losses) / len(losses), rel_tol=1e-10))
        self.assertTrue(math.isclose(perplexity, math.exp(mean) if mean < 700 else math.inf, rel_tol=1e-9))
        self.assertIn(f"({correct}/{len(losses)})", result.stdout)
        return losses, correct

    def readme(self):
        path = ROOT / "tests/ids_readme.txt"
        ids = [int(v) for v in path.read_text().split(",")]
        self.assertEqual(len(ids), 1184)
        # Each position gets its own logits, and one of its choices is the right answer
        # for the row before, this row or the row after. A shifted row cannot pass.
        rng = random.Random(1)
        script = {}
        for n in range(1, len(ids)):
            row = {rng.randrange(VOCAB): rng.choice((5.5, 6.25, rng.uniform(0, 12))) for _ in range(6)}
            row[ids[min(n + rng.choice((-1, 0, 0, 0, 1)), len(ids) - 1)]] = rng.uniform(4, 14)
            script[n] = {token: f32(logit) for token, logit in row.items()}
        return path, ids, script

    def logits(self, common, row):
        logits = array("f", [common]) * VOCAB
        for token, logit in row.items():
            logits[token] = logit
        return logits.tobytes()

    def test_readme_fixture(self):
        path, ids, script = self.readme()
        # The last target is never read, so a context of 1183 is enough.
        result = self.run_driver(path, 184, "--kv", "q4", "--ctx", 1183, "--dump-logits", self.dump,
                                 "--dump-index", 1100, common=-6.5, script=script)
        _, correct = self.check(result, ids, 184, -6.5, script)
        self.assertTrue(100 < correct < 900, correct)
        self.assertIn("[fake] q4 ctx 1183 graphs 1 chunk 1 int8 0\n", result.stdout)
        self.assertNotIn("INT8", result.stdout)
        self.assertIn("[quality] q4 K/V, ctx 1183, start 184, 1000 positions (184..1183)", result.stdout)
        self.assertIn("(184..1183), token by token\n", result.stdout)
        self.assertIn("[fake] chunks\n", result.stdout)     # no reset, prefill or chunk of any kind
        self.assertEqual(self.dump.read_bytes(), self.logits(-6.5, script[1100]))

    def test_chunks_give_the_same_file(self):
        path, ids, script = self.readme()
        run = lambda *options: self.run_driver(path, 184, "--ctx", 1183, *options, common=-6.5, script=script)
        reference = run()
        self.check(reference, ids, 184, -6.5, script)
        expected = self.tsv.read_bytes()
        summary = reference.stdout[reference.stdout.index("[quality] Mean NLL"):reference.stdout.index("[fake] chunks")]
        self.assertIn("[fake] read 200002 ", summary)
        self.tsv.unlink()
        # Rows at the ends of chunks, inside them, in the tail and on both sides of the 1,024-token window.
        # With a width of 100 the first chunk ends on a multiple of 16, and so do the others.
        cases = ((64, "18x64 1x31", 1100), (256, "4x256 1x159", 1024), (1024, "1x1024 1x159", 1025),
                 (100, "12x96 1x31", 1183), (2, "591x2 1x1", 1183), (9, "131x9 1x4", 184))

        def chunked(case):
            width, _, index = case
            tsv, dump = self.dir / f"{width}.tsv", self.dir / f"{width}.f32"
            return run("--chunk", width, "--tsv", tsv, "--dump-logits", dump, "--dump-index", index), tsv, dump

        with ThreadPoolExecutor(4) as pool:
            for (width, sizes, index), (result, tsv, dump) in zip(cases, pool.map(chunked, cases)):
                with self.subTest(width=width):
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(tsv.read_bytes(), expected)
                    self.assertIn(summary, result.stdout)       # mean, hashes and every token read once and in order
                    self.assertEqual(dump.read_bytes(), self.logits(-6.5, script[index]))
                    self.assertIn(f"(184..1183), chunks {sizes}\n", result.stdout)
                    self.assertIn("Every chunk ends with the logits of a regular prefill\n", result.stdout)

    def test_chunk_boundaries(self):
        rng = random.Random(2)
        for count, start, width in ((2, 1, 2), (3, 1, 2), (4, 3, 2), (17, 1, 16), (18, 17, 16), (18, 1, 17), (34, 16, 17), (34, 17, 33),
                                    (35, 34, 33), (33, 1, 1024), (10, 9, 8), (10, 8, 8), (11, 1, 10), (50, 32, 31)):
            with self.subTest(count=count, start=start, width=width):
                ids = [rng.randrange(VOCAB) for _ in range(count)]
                script = {n: {ids[n]: float(n % 7), ids[n - 1]: float(n % 5)} for n in range(1, count)}
                result = self.run_driver(ids, start, "--chunk", width, "--ctx", count - 1, common=-3.0, script=script)
                self.check(result, ids, start, -3.0, script)
                passes = re.search(r"\[fake\] chunks r (.*) rp (.*) rp (.*)\n", result.stdout).groups()
                sizes = [int(n) for n in passes[0].split()]
                self.assertEqual(sum(sizes), count - 1)
                self.assertLessEqual(max(sizes), width)
                self.assertEqual(passes[1], passes[0])
                self.assertEqual(passes[2], " ".join(f"{n}*" if n > 1 else "1" for n in sizes))
                self.tsv.unlink()

    def test_chunk_limit(self):
        ids = list(range(1, 41))
        script = {n: {ids[n]: float(n)} for n in range(1, 40)}
        result = self.run_driver(ids, 5, "--chunk", 16, "--limit", 30, "--dump-logits", self.dump, "--dump-index", 17, script=script)
        self.check(result, ids[:30], 5, 0.0, script)
        self.assertIn("chunks 1x16 1x8 1x5\n", result.stdout)
        self.assertEqual(self.dump.read_bytes(), self.logits(0.0, script[17]))

    def fails(self, result, message):
        self.assertEqual(result.returncode, 1)
        self.assertIn(message, result.stderr)
        self.assertNotIn("Mean NLL", result.stdout)
        self.assertFalse(self.tsv.exists() or self.dump.exists())

    def test_chunk_needs_its_whole_width(self):
        for room in (1, 37, 63):
            with self.subTest(room=room):
                result = self.run_driver([1, 2, 3], 1, "--chunk", 64, engine=[f"room {room} 0"])
                self.fails(result, f"--chunk 64 does not fit, there is room for {room} ")
                self.assertIn("[fake] chunks\n", result.stdout)
        self.check(self.run_driver([1, 2, 3], 1, "--chunk", 63, engine=["room 63 0"]), [1, 2, 3], 1, 0.0, {})

    def test_chunk_memory_is_checked_before_anything_starts(self):
        dump = ("--dump-logits", self.dump, "--dump-index", 2)
        def refused(result, message):
            self.fails(result, message)
            self.assertEqual(result.stdout, "")     # no engine, so no weights either
        # One row takes 800,232 bytes. Two chunks need more than 1 MiB, and the limit does not depend on the scored part.
        ids = [5, 6, 7, 8]
        for start in (1, 3):
            refused(self.run_driver(ids, start, "--chunk", 2, "--chunk-ram", 1, *(dump if start == 1 else ())),
                    "--chunk 2 needs 2 MiB of RAM for the last logits of 2 chunks, the limit is 1 MiB. "
                    "Use wider chunks or fewer tokens, or allow it with --chunk-ram 2\n")
        for options in (("--chunk-ram", 2), ("--chunk-ram", 2**44 - 1), ("--limit", 3, "--chunk-ram", 1), ()):
            with self.subTest(options=options):
                used = ids[:3] if "--limit" in options else ids
                self.check(self.run_driver(ids, 1, "--chunk", 2, *options, *dump), used, 1, 0.0, {})
                self.tsv.unlink()
                self.dump.unlink()
        # The default of 512 MiB holds 670 rows. The runs that pass this check end at the next one, for the width.
        path = self.dir / "long.txt"
        path.write_text("1," * 131072 + "1")
        room = {"engine": ["room 1 0"]}
        for options, message in (
            (("--limit", 1342, "--chunk", 2), "needs 513 MiB of RAM for the last logits of 671 chunks, the limit is 512 MiB"),
            (("--chunk", 256), "there is room for 1 "),
            (("--chunk", 2), "needs 50015 MiB of RAM for the last logits of 65536 chunks, the limit is 512 MiB"),
            (("--chunk", 2, "--chunk-ram", 50014), "the limit is 50014 MiB"),
        ):
            with self.subTest(options=options):
                result = self.run_driver(path, 1, "--ctx", 131072, *options, **room)
                (refused if "needs" in message or "limit is" in message else self.fails)(result, message)

    @unittest.skipUnless(sys.platform == "linux", "needs an address space limit")
    def test_failed_chunk_allocation_leaves_no_output(self):
        import resource
        limit = lambda: resource.setrlimit(resource.RLIMIT_AS, (256 << 20, 256 << 20))
        ids = list(range(1, 802))
        result = self.run_driver(ids, 1, "--chunk", 2, "--dump-logits", self.dump, "--dump-index", 5, preexec_fn=limit)
        self.fails(result, "cannot allocate 306 MiB of RAM for the last logits of 400 chunks")
        self.assertEqual(result.stdout, "")

    def test_chunk_faults_leave_no_output(self):
        ids = list(range(100, 151))     # chunks of 16, 16, 16 and 2
        script = {n: {ids[n]: float(n % 9)} for n in range(1, 51)}
        dump = ("--dump-logits", self.dump, "--dump-index", 20)
        for start, fault, message in (
            (1, "shift 0 0", "do not end with the chunk's own logits"),
            (50, "shift 0 0", "do not end with the chunk's own logits"),
            (1, "split 50 0", "do not reproduce the prefill"),
            (1, "short 50 0", "did not read the planned chunks"),
            (1, "narrow 8 0", "did not read the planned chunks"),
            (1, "drift 0 0", "4 chunks end with other logits than a regular prefill, first after 16 tokens, max |diff| 0.25. Use"),
            (40, "drift 32 0", "3 chunks end with other logits than a regular prefill, first after 32 tokens"),
        ):
            with self.subTest(start=start, fault=fault):
                options = dump if start == 1 else ()
                self.fails(self.run_driver(ids, start, "--chunk", 16, *options, script=script, engine=[fault]), message)
        # Only the difference between the captured and the regular pass can be accepted.
        for fault, message in (("shift 0 0", "chunk's own logits"), ("split 50 0", "reproduce the prefill")):
            with self.subTest(allowed=fault):
                self.fails(self.run_driver(ids, 1, "--chunk", 16, "--allow-width-drift", script=script, engine=[fault]), message)

    def test_accepted_drift_scores_the_captured_rows(self):
        ids = list(range(100, 151))
        script = {n: {77: 1.0, ids[n]: float(n % 9)} for n in range(1, 51)}
        result = self.run_driver(ids, 1, "--chunk", 16, "--allow-width-drift", script=script, engine=["drift 20 0"])
        for n in range(20, 51):
            script[n][77] += 0.25
        self.check(result, ids, 1, 0.0, script)
        self.assertIn("[quality] 3 chunks end with other logits than a regular prefill, first after 32 tokens, max |diff| 0.25\n", result.stdout)
        self.assertNotIn("Every chunk ends", result.stdout)

    def test_chunk_nonfinite_logits_leave_no_output(self):
        ids = list(range(100, 150))
        for bad in (math.nan, math.inf, -math.inf):
            # A scored row inside a chunk, and the end of a chunk before the first scored row.
            for n, message in ((37, "index 37: nonfinite logit at token 9"), (16, "nonfinite logit at token 9 after 16 tokens")):
                with self.subTest(logit=bad, prefix=n):
                    for options in ((), ("--allow-width-drift",)):
                        result = self.run_driver(ids, 20, "--chunk", 16, *options, "--dump-logits", self.dump, "--dump-index", 30,
                                                 script={n: {9: bad}})
                        self.fails(result, message)

    def test_limit_and_smallest_run(self):
        ids = [7, 3, 7, 200057, 0]
        for start, limit in ((1, 2), (1, 5), (3, 4), (4, 5)):
            with self.subTest(start=start, limit=limit):
                script = {n: {ids[n]: float(n)} for n in range(1, 5)}
                result = self.run_driver(ids, start, "--limit", limit, "--no-graph", common=-9.0, script=script)
                self.check(result, ids[:limit], start, -9.0, script)
                self.assertIn("graphs 0", result.stdout)
                self.tsv.unlink()

    def test_int8_passes_reach_the_engine(self):
        result = self.run_driver([1, 2, 3], 1, "--int8-passes", 24)
        self.check(result, [1, 2, 3], 1, 0.0, {})
        self.assertIn("chunk 1 int8 24\n", result.stdout)
        self.assertIn("[quality] INT8 attention projections in the last 24 passes\n", result.stdout)

    def test_precision_reaches_chunk_planner(self):
        ids = list(range(66))
        for passes, layout in ((0, "1x65"), (24, "1x64 1x1")):
            result = self.run_driver(ids, 1, "--int8-passes", passes, "--chunk", 65)
            self.check(result, ids, 1, 0.0, {})
            self.assertIn(f"chunks {layout}\n", result.stdout)
            self.tsv.unlink()

    def test_int8_passes_with_chunks(self):
        ids = list(range(100, 151))
        script = {n: {77: 1.0, ids[n]: float(n % 9)} for n in range(1, 51)}
        for passes in (0, 1, 48):
            with self.subTest(passes=passes):
                result = self.run_driver(ids, 5, "--int8-passes", passes, "--chunk", 16, "--chunk-ram", 4, "--dump-logits", self.dump,
                                         "--dump-index", 20, script=script)
                self.check(result, ids, 5, 0.0, script)
                self.assertIn(f"chunk 16 int8 {passes}\n", result.stdout)
                self.assertIn("chunks 3x16 1x2\n", result.stdout)
                self.assertIn("Every chunk ends with the logits of a regular prefill\n", result.stdout)
                self.assertEqual("INT8 attention" in result.stdout, passes > 0)
                self.assertEqual(self.dump.read_bytes(), self.logits(0.0, script[20]))
                self.tsv.unlink()
                self.dump.unlink()
        # INT8 is no excuse for any of the other checks.
        dump = ("--dump-logits", self.dump, "--dump-index", 20)
        for options, engine, message in (
            (("--chunk", 16, "--chunk-ram", 3), (), "needs 4 MiB of RAM"),
            (("--chunk", 16), ("room 9 0",), "there is room for 9 "),
            (("--chunk", 16), ("drift 0 0",), "4 chunks end with other logits than a regular prefill"),
            (("--chunk", 16, "--allow-width-drift"), ("split 50 0",), "do not reproduce the prefill"),
            (("--chunk", 16), ("shift 0 0",), "do not end with the chunk's own logits"),
        ):
            with self.subTest(options=options, engine=engine):
                self.fails(self.run_driver(ids, 5, "--int8-passes", 24, *options, *dump, script=script, engine=engine), message)

    def test_numerical_extremes(self):
        largest = f32(3.4028234e38)
        script = {
            1: {},                                          # uniform: ln(vocabulary), ties go to the lowest IDs
            2: {9: 60.0},                                   # almost certain: far below the float64 epsilon
            3: {9: largest, 8: -largest},                   # the difference does not fit into float32
            4: {5: 1000.0, 9: 1000.0, 4: 1000.0},           # exp(logit) overflows, and the target is tied
            5: {9: largest},                                # certain: zero is allowed
        }
        ids = [1, 2, 9, 8, 9, 9]
        losses, correct = self.check(self.run_driver(ids, 1, script=script), ids, 1, 0.0, script)
        self.assertEqual(correct, 2)
        self.assertAlmostEqual(losses[0], math.log(VOCAB), places=11)
        self.assertTrue(0 < losses[1] < 1e-20)
        self.assertEqual(losses[2], 2 * largest)
        self.assertAlmostEqual(losses[3], math.log(3), places=14)
        self.assertEqual(losses[4], 0)

    def test_separators_do_not_change_the_input(self):
        path = self.dir / "spaced.txt"
        hashes = set()
        for text in ("1,2,3", "[1, 2, 3]\n", "1\r\n2\r\n3\r\n", "1\t2 3"):
            path.write_bytes(text.encode())
            result = self.run_driver(path, 1)
            self.check(result, [1, 2, 3], 1, 0.0, {})
            hashes.add(re.search(r"3 token IDs, ID hash (\w{16}), model identity 0{13}abc\n", result.stdout)[1])
            self.tsv.unlink()
        self.assertEqual(len(hashes), 1)

    def test_nonfinite_logits_leave_no_output(self):
        for bad in (math.nan, math.inf, -math.inf):
            with self.subTest(logit=bad):
                result = self.run_driver([1, 2, 3, 4], 1, "--dump-logits", self.dump, "--dump-index", 2,
                                         script={3: {VOCAB - 1: bad}})
                self.assertEqual(result.returncode, 1)
                self.assertIn("index 3: nonfinite logit at token 200057", result.stderr)
                self.assertFalse(self.tsv.exists() or self.dump.exists())

    @unittest.skipUnless(os.name == "posix", "needs a file size limit")
    def test_failed_write_leaves_no_output(self):
        import resource
        result = self.run_driver([1, 2, 3], 1, "--dump-logits", self.dump, "--dump-index", 1, restore_signals=False,
                                 preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_FSIZE, (99999, 99999)))
        self.assertEqual(result.returncode, 1)
        self.assertIn("failed writing", result.stderr)
        self.assertFalse(self.tsv.exists() or self.dump.exists())

    def test_rejects_invalid_requests(self):
        dump = ("--dump-logits", self.dump)
        for start, options, message in (
            (0, (), "invalid --start"),
            (-1, (), "invalid --start"),
            ("1x", (), "invalid --start"),
            (4, (), "at least one token"),
            (2, ("--limit", 2), "at least one token"),
            (1, ("--limit", 0), "invalid --limit"),
            (1, ("--limit", 5), "--limit exceeds"),
            (1, ("--ctx", 2), "--ctx is too small"),
            (1, ("--kv", "q5"), "unknown --kv"),
            (1, ("--chunk", 0), "invalid --chunk"),
            (1, ("--chunk", -64), "invalid --chunk"),
            (1, ("--chunk", "64,32"), "invalid --chunk"),
            (1, ("--chunk", "4294967360"), "invalid --chunk"),
            (1, ("--chunk",), "missing value"),
            (1, ("--chunk", 1), "--chunk must be 2 to 1024"),
            (1, ("--chunk", 1025), "--chunk must be 2 to 1024"),
            (1, ("--chunk", 64, "--ctx", 2), "--ctx is too small"),
            (1, ("--allow-width-drift",), "needs --chunk"),
            (1, ("--chunk-ram", 64), "needs --chunk"),
            (1, ("--chunk", 2, "--chunk-ram", 0), "invalid --chunk-ram"),
            (1, ("--chunk", 2, "--chunk-ram", -1), "invalid --chunk-ram"),
            (1, ("--chunk", 2, "--chunk-ram", 2**44), "invalid --chunk-ram"),       # does not fit in bytes
            (1, ("--chunk", 2, "--chunk-ram", 2**64 + 1), "invalid --chunk-ram"),
            (1, ("--chunk", 2, "--chunk-ram"), "missing value"),
            (1, ("--chunks", 64), "unrecognized option"),
            (1, ("--int8-passes", 49), "must be 0-48"),
            (1, ("--int8-passes",), "missing value"),
            (1, ("--chunk", 2, "--int8-passes", 49), "must be 0-48"),
            (1, ("--chunk", 2, "--int8-passes"), "missing value"),
            (1, ("--int8-passes", 24, "--chunk", 1), "--chunk must be 2 to 1024"),
            (1, ("--int8-passes", 24, "--chunk", 1025), "--chunk must be 2 to 1024"),
            (1, ("--int8-passes", 24, "--chunk-ram", 64), "needs --chunk"),
            (1, ("--int8-passes", 24, "--allow-width-drift"), "needs --chunk"),
            (1, ("--limit",), "missing value"),
            (1, ("--ids-file", self.dir / "absent"), "cannot read"),
            (1, dump, "together"),
            (1, ("--dump-index", 1), "together"),
            (2, (*dump, "--dump-index", 1), "scored position"),
            (1, (*dump, "--dump-index", 4), "scored position"),
            (1, ("--dump-logits", self.tsv, "--dump-index", 1), "cannot create"),
        ):
            with self.subTest(start=start, options=options):
                result = self.run_driver([1, 2, 3, 4], start, *options)
                self.assertEqual(result.returncode, 1)
                self.assertIn(message, result.stderr)
                self.assertFalse(self.tsv.exists() or self.dump.exists())
        result = subprocess.run([self.exe], capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("are required", result.stderr)

    def test_rejects_invalid_ids(self):
        path = self.dir / "bad.txt"
        for data in (b"", b"1,2x,3", b"1,-2,3", b"1,2.5", b"1,200058", b"1,4294967297", b"1,2\0,3", b"\xef\xbb\xbf1,2"):
            with self.subTest(data=data):
                path.write_bytes(data)
                result = self.run_driver(path, 1)
                self.assertEqual(result.returncode, 1)
                self.assertIn("FATAL", result.stderr)
                self.assertFalse(self.tsv.exists())

    def test_keeps_existing_files(self):
        for existing, options in ((self.tsv, ()), (self.dump, ("--dump-logits", self.dump, "--dump-index", 1))):
            with self.subTest(path=existing.name):
                existing.write_bytes(b"keep")
                self.assertEqual(self.run_driver([1, 2], 1, *options).returncode, 1)
                self.assertEqual([p.name for p in self.dir.glob("out.*")], [existing.name])
                self.assertEqual(existing.read_bytes(), b"keep")
                existing.unlink()


if __name__ == "__main__":
    unittest.main()
