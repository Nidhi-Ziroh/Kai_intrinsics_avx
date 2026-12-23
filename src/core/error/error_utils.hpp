#pragma once

#include "core/utils/logger.hpp"
#include <expected>
#include <optional>
#include <utility>

namespace status {

    template <typename T, typename E>
    inline auto ok(std::expected<T, E> result) noexcept -> std::optional<T>
    {
        if (!result) { return {}; }
        return std::move(*result);
    }

    template <typename T, typename E>
    inline auto err(std::expected<T, E> result) noexcept -> std::optional<E>
    {
        if (result) { return {}; }
        return std::move(result.error());
    }

    template <typename... Ts, typename E>
    inline auto has_error(const std::expected<Ts, E>&... results) noexcept -> bool
    {
        return ((!results) || ...);
    }

    template <typename... Ts, typename E>
    inline void parse_error(const std::expected<Ts, E>&... results) noexcept
    {
        auto check = [&](const auto& res) noexcept -> void
        {
            if (res) { return; }
            LOG_ERROR("{}", res.error().message());
            LOG_ERROR("Stack trace: {}\n", res.error().stack_trace());
        };
        (check(results), ...);
    }

    template <typename... Ts, typename E>
    inline auto check_and_parse_error(const std::expected<Ts, E>&... results) noexcept -> bool
    {
        bool found_error{};
        auto check = [&](const auto& res) noexcept -> void
        {
            if (res) { return; }
            LOG_ERROR("{}", res.error().message());
            LOG_ERROR("Stack trace: {}\n", res.error().stack_trace());
            found_error = true;
        };
        (check(results), ...);
        return found_error;
    }

    template <typename... Ts, typename E>
    [[nodiscard("return value might contain error")]]
    inline auto check_error(const std::expected<Ts, E>&... results) noexcept -> std::optional<E>
    {
        const auto check = [](const auto& res) noexcept -> std::optional<E>
        {
            if (res) { return {}; }
            return res.error();
        };
        std::optional<E> maybe_err{};
        ((maybe_err = check(results)) || ...);
        return maybe_err;
    }

} // namespace status