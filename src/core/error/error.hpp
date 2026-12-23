#pragma once

#include <cstdint>
#include <expected>
#include <ranges>
#include <source_location>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace status {

    enum class error_code : std::uint8_t
    {
        overflow,
        division_by_zero,
        empty_resourse,
        file_not_found,
        invalid_arguments,
        invalid_dimensions,
        invalid_input,
        invalid_operation,
        index_out_of_bound,
        IO_error,
        mismatched_length,
        parse_error,
        unsupported_arguments,
        unsupported_operation,
        exception_thrown,
        unexpected_type,
        unexpected_zero
    };

    class error
    {
    public:
        [[nodiscard]]
        static auto construct(
            error_code ec,
            std::string message          = "",
            std::source_location src_loc = std::source_location::current()) noexcept
            -> std::unexpected<error>
        {
            return std::unexpected<error>({ ec, std::move(message), src_loc.function_name() });
        }

        [[nodiscard]]
        auto propagate(std::source_location loc = std::source_location::current()) noexcept
            -> std::unexpected<error>
        {
            m_trace.emplace_back(loc.function_name());
            return std::unexpected<error>(std::move(*this));
        }

        [[nodiscard]]
        auto transform_message(const std::string_view message) -> error&
        {
            if (!m_message.empty()) { m_message += " -> "; }
            m_message += message;
            return *this;
        }

        [[nodiscard]]
        auto transform_and_propagate(
            const std::string_view message,
            std::source_location loc = std::source_location::current()) -> std::unexpected<error>
        {
            m_trace.emplace_back(loc.function_name());
            return std::unexpected<error>(std::move(transform_message(message)));
        }

        [[nodiscard]] auto code() const noexcept -> error_code { return m_ec; }

        [[nodiscard]] auto message() const noexcept -> const std::string& { return m_message; }

        [[nodiscard]]
        auto stack_trace() const noexcept -> std::string
        {
            std::string trace;
            for (const auto& str : m_trace | std::ranges::views::reverse)
            {
                trace += " \n- ";
                trace += str;
            }
            return trace;
        }

    private:
        error(error_code ec, std::string message, std::string_view loc) noexcept
            : m_ec(ec), m_message(std::move(message))
        {
            m_trace.emplace_back(loc);
        }

        error_code m_ec;
        std::string m_message;
        std::vector<std::string> m_trace;
    };

} // namespace status