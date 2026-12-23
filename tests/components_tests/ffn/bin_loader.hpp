#pragma once
#include <fstream>
#include <ios>
#include <string>
#include <vector>
#include <cstddef>
#include <cassert>

inline auto load_bin_f32(
    const std::string& path,
    std::size_t expected_elems) -> std::vector<float>
{
    std::ifstream f(path, std::ios::binary);
    assert(f && "Failed to open .bin file");

    std::vector<float> buf(expected_elems);
    f.read(reinterpret_cast<char*>(buf.data()),
           expected_elems * sizeof(float));

    assert(f.gcount() == static_cast<std::streamsize>(
        expected_elems * sizeof(float)));

    return buf;
}