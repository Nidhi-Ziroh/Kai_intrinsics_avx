#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <expected>
#include <numeric>
#include <optional>
#include <print>
#include <string>
#include <vector>

namespace {
    [[nodiscard]]
    inline auto to_char(int x) -> std::optional<char>
    {
        if (x < 0 || x > 9) { return {}; }
        return static_cast<char>(x + '0');
    }

    [[nodiscard]]
    inline auto to_string(int x) -> std::string
    {
        std::string result;
        const bool is_negative = x < 0;
        if (is_negative) { x = -x; }

        if (x == 0)
        {
            auto c = to_char(0).value();
            result.push_back(c);
            return result;
        }

        while (x > 0)
        {
            const int digit = x % 10;
            x /= 10;
            auto c = to_char(digit).value();
            result.push_back(c);
        }

        if (is_negative) { result.push_back('-'); }
        std::ranges::reverse(result);
        return result;
    }

    inline auto func3(std::size_t a, std::size_t b) -> std::expected<std::size_t, status::error>
    {
        if (b == 0) [[unlikely]]
        {
            return status::error::construct(
                status::error_code::division_by_zero,
                "division by zero");
        }
        return (a + b - 1) / b;
    }

    inline auto func2(std::size_t& a, std::size_t& b)
        -> std::expected<std::vector<int>, status::error>
    {
        if (a < 5 || b < 5)
        {
            return status::error::construct(
                status::error_code::invalid_arguments,
                "invalid arguments");
        }
        a -= 5;
        b -= 5;
        auto res_len = func3(a, b);
        if (status::has_error(res_len))
        {
            return res_len.error().transform_and_propagate("vec len is not defined");
        }
        std::vector<int> v(*res_len);
        std::ranges::iota(v, 1);
        return v;
    }

    inline auto func1(std::size_t& a, std::size_t& b) -> std::expected<std::string, status::error>
    {
        auto res = func2(a, b);
        if (!res) { return res.error().propagate(); }
        auto& vec = *res;
        std::string str;
        for (auto& x : vec) { str += to_string(x); }
        return str;
    }

    [[maybe_unused]]
    inline void test_error_propagation()
    {
        std::size_t a = 98;
        std::size_t b = 5;
        if (auto res = func1(a, b); //
            !status::check_and_parse_error(res))
        {
            std::println("{}", *res);
        }
    }
} // namespace

int main() { return EXIT_SUCCESS; }