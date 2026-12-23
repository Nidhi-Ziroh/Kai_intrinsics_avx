#include "utils.hpp"

#include "core/error/error.hpp"
#include "model_set.hpp"
#include <charconv>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <expected>
#include <string>
#include <system_error>

auto get_env_size(const char* var_name, std::size_t default_value)
    -> std::expected<std::size_t, status::error>
{
    if (var_name == nullptr)
    {
        return (status::error::construct(
            status::error_code::invalid_arguments,
            std::string(var_name) + " environment variable is not set."));
    }

    const char* val = std::getenv(var_name);
    if (val == nullptr || val[0] == '\0')
    {
        return (status::error::construct(
            status::error_code::invalid_arguments,
            std::string(var_name) + " environment variable is not set."));
    }

    size_t parsed  = 0;
    auto [ptr, ec] = std::from_chars(val, val + std::strlen(val), parsed);

    // check for values like "abc" ,"#32" and "-5"
    if (ec == std::errc::invalid_argument)
    {
        return status::error::construct(
            status::error_code::invalid_arguments,
            "Only positive numeric values are allowed");
    }

    // check for values "5abc" ,"657xyz"
    if (ptr != val + std::strlen(val))
    {
        return status::error::construct(
            status::error_code::invalid_arguments,
            "Enter a valid number,only numeric values are allowed");
    }

    return parsed;
}

auto get_env_size_float(const char* var_name, float default_value)
    -> std::expected<float, status::error>
{
    if (var_name == nullptr)
    {
        return (status::error::construct(
            status::error_code::invalid_arguments,
            std::string(var_name) + " environment variable is not set."));
    }

    const char* val = std::getenv(var_name);
    if (val == nullptr || val[0] == '\0')
    {
        return (status::error::construct(
            status::error_code::invalid_arguments,
            std::string(var_name) + " environment variable is not set."));
    }

    float parsed   = 0;
    auto [ptr, ec] = std::from_chars(val, val + std::strlen(val), parsed);

    // check for values like "abc" ,"#32" and "-5"
    if (ec == std::errc::invalid_argument)
    {
        return status::error::construct(
            status::error_code::invalid_arguments,
            "Only positive numeric values are allowed");
    }

    // check for values "5abc" ,"657xyz"
    if (ptr != val + std::strlen(val))
    {
        return status::error::construct(
            status::error_code::invalid_arguments,
            "Enter a valid number,only numeric values are allowed");
    }

    // Parsed value must be greater than 0
    if (parsed == 0)
    {
        return status::error::construct(
            status::error_code::invalid_arguments,
            "Value must be greater than 0");
    }
    return parsed;
}

auto model_type_from_env(const char* var_name)
    -> std::expected<optimizer::model_type, status::error>
{
    if (var_name == nullptr)
    {
        return status::error::construct(
            status::error_code::invalid_arguments,
            "No model name provided. Please set the environment variable to a valid model name.");
    }
    const char* val = std::getenv(var_name);
    if (val == nullptr || val[0] == '\0')
    {
        return (status::error::construct(
            status::error_code::invalid_arguments,
            "KAI_MODEL environment variable is not set."));
    }

    auto model = model_map.find(val);
    if (model == model_map.end())
    {
        return (status::error::construct(
            status::error_code::invalid_arguments,
            "Unknown model name. Please specify a supported model"));
    }
    return model->second;
}
