#pragma once

// Debug helper: write tensors as float32 .npy files, so the C++ forward pass can be
// compared against the HF reference dump (gemma4_reference_dump.py).
//
// Output directory: $KAI_DUMP_DIR if set, otherwise nothing is written.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace debug_dump {

    inline auto dir() -> std::string
    {
        const char* d = std::getenv("KAI_DUMP_DIR");
        return d ? std::string(d) : std::string{};
    }

    inline auto enabled() -> bool { return !dir().empty(); }

    // Writes a float32 .npy (format v1.0) with the given shape.
    inline auto write_npy(const std::string& path, const std::vector<float>& data,
                          const std::vector<std::size_t>& shape) -> bool
    {
        std::string shape_str = "(";
        for (std::size_t i = 0; i < shape.size(); ++i)
        {
            shape_str += std::to_string(shape[i]);
            shape_str += (shape.size() == 1 || i + 1 < shape.size()) ? ", " : "";
        }
        shape_str += ")";

        std::string header =
            "{'descr': '<f4', 'fortran_order': False, 'shape': " + shape_str + ", }";
        // magic(6) + version(2) + header_len(2) + header + '\n' must be a multiple of 64
        const std::size_t total = 10 + header.size() + 1;
        header.append((64 - total % 64) % 64, ' ');
        header += '\n';

        std::ofstream f(path, std::ios::binary);
        if (!f) { return false; }
        const char magic[] = { '\x93', 'N', 'U', 'M', 'P', 'Y', 1, 0 };
        f.write(magic, 8);
        const auto len = static_cast<std::uint16_t>(header.size());
        const char len_le[] = { static_cast<char>(len & 0xFF), static_cast<char>(len >> 8) };
        f.write(len_le, 2);
        f.write(header.data(), static_cast<std::streamsize>(header.size()));
        f.write(reinterpret_cast<const char*>(data.data()),
                static_cast<std::streamsize>(data.size() * sizeof(float)));
        return static_cast<bool>(f);
    }

    // Flat bf16/float vector -> .npy in $KAI_DUMP_DIR/<name>.npy
    template <class T>
    auto dump(const std::string& name, const std::vector<T>& v,
              const std::vector<std::size_t>& shape) -> bool
    {
        if (!enabled()) { return false; }
        std::vector<float> f(v.size());
        for (std::size_t i = 0; i < v.size(); ++i) { f[i] = static_cast<float>(v[i]); }
        return write_npy(dir() + "/" + name + ".npy", f, shape);
    }

    // Any matrix with rows(), cols() and m[i, j] (basic or tiled) -> .npy.
    // Pass rows to dump only the first rows (buffers are often larger than the prompt).
    template <class M>
    auto dump_matrix(const std::string& name, const M& m, std::size_t rows) -> bool
    {
        if (!enabled()) { return false; }
        const std::size_t cols = m.cols();
        std::vector<float> f(rows * cols);
        for (std::size_t i = 0; i < rows; ++i)
        {
            for (std::size_t j = 0; j < cols; ++j)
            {
                f[i * cols + j] = static_cast<float>(m[i, j]);
            }
        }
        return write_npy(dir() + "/" + name + ".npy", f, { rows, cols });
    }

} // namespace debug_dump