#pragma once
#include "n2_engine.h"
#include <array>
#include <bit>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#ifndef N2_USE_PASCAL_REDUCER256
#error "Use the Pascal build for these checks"
#endif
namespace pp {
using Engine = Neutrino2Engine;
using F = CUfunction;
using P = CUdeviceptr;
using S = CUstream;
using std::string;
using std::vector;
static void require(bool ok, const string& message) {
    if (!ok) throw std::runtime_error(message);
}

// Accept the same token ID syntax as test_quality.
static std::vector<uint32_t> read_ids(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::string s;
    std::getline(in, s, '\0');
    if (!in.eof() || in.bad()) throw std::runtime_error("cannot read text from --ids-file " + path);
    std::vector<uint32_t> out;
    for (size_t i = 0; (i = s.find_first_not_of("[], \n\r\t", i)) != std::string::npos;) {
        uint32_t id = 0;
        const auto result = std::from_chars(s.data() + i, s.data() + s.size(), id);
        if (result.ec != std::errc{} || id >= (uint32_t)Neutrino2Engine::VOCAB)
            throw std::runtime_error("invalid token ID at byte " + std::to_string(i) + " of " + path);
        i = result.ptr - s.data();
        out.push_back(id);
    }
    return out;
}

} // namespace pp
