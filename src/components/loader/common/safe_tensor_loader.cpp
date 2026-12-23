#include "safe_tensor_loader.hpp"

#include "core/error/error.hpp"
#include "json.hpp"
#include "safetensor.hpp"

#include <cstdint>
#include <expected>
#include <filesystem>
#include <fstream>
#include <ios>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

auto safe_tensor_loader::load(const std::filesystem::path& path)
    -> std::expected<safe_tensor_loader, status::error>
{
    namespace fs = std::filesystem;

    if (fs::is_regular_file(path))
    {
        if (path.extension() != ".safetensors")
        {
            return status::error::construct(
                status::error_code::unexpected_type,
                "expected .safetensors file: " + path.string());
        }

        auto raw = load_raw_tensors(path);
        if (!raw) { return raw.error().propagate(); }

        return safe_tensor_loader{ std::move(*raw) };
    }

    if (fs::is_directory(path))
    {
        std::unordered_map<std::string, safe_tensor::tensor> merged;

        for (const auto& entry : fs::directory_iterator(path))
        {
            if (!entry.is_regular_file()) { continue; }

            const auto& file = entry.path();
            if (file.extension() != ".safetensors") { continue; }

            auto raw = load_raw_tensors(file);
            if (!raw) { return raw.error().propagate(); }

            merged.merge(*raw);

            if (!raw->empty())
            {
                return status::error::construct(
                    status::error_code::invalid_operation,
                    "duplicate tensor key: ");
            }
        }

        return safe_tensor_loader{ std::move(merged) };
    }

    return status::error::construct(
        status::error_code::invalid_input,
        "path is neither a file nor a directory: " + path.string());
}

auto safe_tensor_loader::read_u64_le(std::ifstream& file)
    -> std::expected<std::uint64_t, status::error>
{
    std::uint64_t value = 0;
    file.read(reinterpret_cast<char*>(&value), sizeof(value));

    if (!file.good())
    {
        return status::error::construct(status::error_code::IO_error, "failed to read u64");
    }

    return value;
}

auto safe_tensor_loader::load_raw_tensors(const std::filesystem::path& path)
    -> std::expected<std::unordered_map<std::string, safe_tensor::tensor>, status::error>
{
    std::ifstream file(path, std::ios::binary);
    if (!file.good())
    {
        return status::error::construct(
            status::error_code::file_not_found,
            "failed to open safetensor file");
    }

    auto header_size = read_u64_le(file);
    if (!header_size) { return header_size.error().propagate(); }

    std::string header_str(*header_size, '\0');
    file.read(header_str.data(), static_cast<std::streamsize>(*header_size));

    if (!file.good())
    {
        return status::error::construct(
            status::error_code::IO_error,
            "failed to read safetensor header");
    }

    nlohmann::json header;
    try
    {
        header = nlohmann::json::parse(header_str);
    }
    catch (...)
    {
        return status::error::construct(
            status::error_code::parse_error,
            "invalid safetensor JSON header");
    }

    const auto data_start = static_cast<std::streamoff>(sizeof(std::uint64_t) + *header_size);

    std::unordered_map<std::string, safe_tensor::tensor> result;

    for (auto it = header.begin(); it != header.end(); ++it)
    {
        if (it.key() == "__metadata__") { continue; }

        safe_tensor::tensor tensor;
        tensor.dtype = it.value().at("dtype").get<std::string>();
        tensor.shape = it.value().at("shape").get<std::vector<std::int64_t>>();

        const auto offsets =
            it.value().contains("data_offsets")
                ? it.value().at("data_offsets").get<std::vector<std::uint64_t>>()
                : it.value().at("offsets").get<std::vector<std::uint64_t>>();

        const auto size = static_cast<std::size_t>(offsets[1] - offsets[0]);

        std::ifstream tensor_file(path, std::ios::binary);
        tensor_file.seekg(data_start + static_cast<std::streamoff>(offsets[0]));

        if (!tensor_file.good())
        {
            return status::error::construct(
                status::error_code::IO_error,
                "failed to seek tensor data");
        }

        tensor.data.resize(size);
        tensor_file.read(
            reinterpret_cast<char*>(tensor.data.data()),
            static_cast<std::streamsize>(size));

        if (!tensor_file.good())
        {
            return status::error::construct(
                status::error_code::IO_error,
                "failed to read tensor data");
        }

        result.emplace(it.key(), std::move(tensor));
    }

    return result;
}
