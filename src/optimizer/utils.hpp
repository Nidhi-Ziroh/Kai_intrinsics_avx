#pragma once

#include "core/error/error.hpp"
#include "model_set.hpp"
#include "optimizer/model_size/model_size.hpp"
#include <charconv>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <cwchar>
#include <expected>
#include <string>
#include <system_error>

/*
 * Reads an environment variable and return it's value
 *
 * Behavior:
 * - If variable is not set → returns default_value
 * - If set but invalid (non-numeric / <= 0) → returns error
 * - Otherwise → returns parsed value
 */

auto get_env_size(const char* var_name, std::size_t default_value)
    -> std::expected<std::size_t, status::error>;
auto get_env_size_float(const char* var_name, float default_value)
    -> std::expected<float, status::error>;

/**
 * Reads an environment variable and maps its value to a known model_type.
 *
 * @param var_name  Name of the environment variable to read.
 * @param default_value  Returned when the variable is unset or empty.
 * @return  The resolved model_type on success, or a status::error on failure.

 */
auto model_type_from_env(const char* var_name)
    -> std::expected<optimizer::model_type, status::error>;
