#include "components/config/batch.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace {

    auto test_construct_empty() -> bool
    {
        auto batch = configs::batch_config::construct();
        if (batch.total_requests() != 0) { return false; }
        if (!batch.prompts().empty()) { return false; }
        return true;
    }

    auto test_add_session() -> bool
    {
        auto batch = configs::batch_config::construct();
        batch.add(configs::prompt_metadata::construct(1, 10, 1, 0, 10, 0, 128));

        if (batch.total_requests() != 1) { return false; }
        if (batch.prompts().size() != 1) { return false; }
        return true;
    }

    auto test_add_multiple_prompts() -> bool
    {
        auto batch = configs::batch_config::construct();
        batch.add(configs::prompt_metadata::construct(1, 10, 1, 0, 10, 0, 128));
        batch.add(configs::prompt_metadata::construct(2, 20, 2, 10, 30, 1, 256));
        batch.add(configs::prompt_metadata::construct(3, 30, 3, 30, 60, 2, 512));

        if (batch.total_requests() != 3) { return false; }
        if (batch.prompts().size() != 3) { return false; }
        return true;
    }

    auto test_add_duplicate_session() -> bool
    {
        auto batch = configs::batch_config::construct();
        batch.add(configs::prompt_metadata::construct(1, 10, 1, 0, 10, 0, 128));
        batch.add(configs::prompt_metadata::construct(1, 10, 1, 0, 10, 0, 128));

        if (batch.total_requests() != 2) { return false; }
        if (batch.prompts().size() != 2) { return false; }
        return true;
    }

    auto test_session_accessors() -> bool
    {
        auto s = configs::prompt_metadata::construct(99, 42, 7, 3, 45, 5, 1024);
        if (s.prompt_id() != 99) { return false; }
        if (s.input_size() != 42) { return false; }
        if (s.sequence_number() != 7) { return false; }
        if (s.start_index() != 3) { return false; }
        if (s.end_index() != 45) { return false; }
        if (s.partition_id() != 5) { return false; }
        if (s.max_length() != 1024) { return false; }
        s.increment_sequence_number();
        if (s.sequence_number() != 8) { return false; }
        return true;
    }

    auto test_session_clone() -> bool
    {
        auto s = configs::prompt_metadata::construct(99, 42, 7, 3, 45, 5, 1024);
        auto c = s.clone();
        if (!(s == c)) { return false; }
        return true;
    }

    auto test_session_at() -> bool
    {
        auto batch = configs::batch_config::construct();
        batch.add(configs::prompt_metadata::construct(1, 10, 1, 0, 10, 0, 128));
        batch.add(configs::prompt_metadata::construct(2, 20, 2, 10, 30, 1, 256));

        // valid index should not throw
        const auto& s = batch.prompt_at(0);
        (void)s.prompt_id();

        const auto& s2 = batch.prompt_at(1);
        (void)s2.prompt_id();

        // out-of-range index should throw
        try
        {
            batch.prompt_at(2);
            return false; // should not reach here
        }
        catch (const std::out_of_range&)
        {
            // expected
        }

        return true;
    }

    auto test_session_equality() -> bool
    {
        auto a = configs::prompt_metadata::construct(1, 1, 2, 3, 4, 5, 6);
        auto b = configs::prompt_metadata::construct(1, 1, 2, 3, 4, 5, 6);
        auto c = configs::prompt_metadata::construct(1, 1, 2, 3, 4, 5, 7);
        if (!(a == b)) { return false; }
        if (a == c) { return false; }
        return true;
    }

    auto test_remove() -> bool
    {
        auto batch = configs::batch_config::construct();
        batch.add(configs::prompt_metadata::construct(1, 10, 1, 0, 10, 0, 128));
        batch.add(configs::prompt_metadata::construct(2, 20, 2, 10, 30, 1, 256));

        // removing an existing prompt succeeds and updates the count
        if (!batch.remove(1)) { return false; }
        if (batch.total_requests() != 1) { return false; }
        if (batch.prompts().size() != 1) { return false; }

        // removing a missing prompt is a no-op
        if (batch.remove(99)) { return false; }
        if (batch.total_requests() != 1) { return false; }

        // remaining prompt is the one we did not remove
        if (batch.prompt_at(0).prompt_id() != 2) { return false; }
        return true;
    }

    auto test_reset() -> bool
    {
        auto batch = configs::batch_config::construct();
        batch.add(configs::prompt_metadata::construct(1, 10, 1, 0, 10, 0, 128));
        batch.add(configs::prompt_metadata::construct(2, 20, 2, 10, 30, 1, 256));

        batch.reset();
        if (batch.total_requests() != 0) { return false; }
        if (!batch.prompts().empty()) { return false; }
        return true;
    }

    auto test_batch_clone() -> bool
    {
        auto batch = configs::batch_config::construct();
        batch.add(configs::prompt_metadata::construct(1, 10, 1, 0, 10, 0, 128));
        batch.add(configs::prompt_metadata::construct(2, 20, 2, 10, 30, 1, 256));

        auto copy = batch.clone();
        if (copy.total_requests() != batch.total_requests()) { return false; }
        if (copy.prompts().size() != batch.prompts().size()) { return false; }
        if (!(copy.prompt_at(0) == batch.prompt_at(0))) { return false; }
        if (!(copy.prompt_at(1) == batch.prompt_at(1))) { return false; }
        return true;
    }

    struct test_case
    {
        const char* name;
        auto (*fn)() -> bool;
    };

    constexpr test_case tests[] = {
        {       .name = "construct_empty",       .fn = test_construct_empty },
        {           .name = "add_session",           .fn = test_add_session },
        {  .name = "add_multiple_prompts",  .fn = test_add_multiple_prompts },
        { .name = "add_duplicate_session", .fn = test_add_duplicate_session },
        {     .name = "session_accessors",     .fn = test_session_accessors },
        {         .name = "session_clone",         .fn = test_session_clone },
        {            .name = "session_at",            .fn = test_session_at },
        {      .name = "session_equality",      .fn = test_session_equality },
        {                .name = "remove",                .fn = test_remove },
        {                 .name = "reset",                 .fn = test_reset },
        {           .name = "batch_clone",           .fn = test_batch_clone },
    };

} // namespace

auto main() -> int
{
    int failed = 0;
    for (const auto& t : tests)
    {
        if (t.fn()) { std::cout << "[PASS] " << t.name << '\n'; }
        else
        {
            std::cout << "[FAIL] " << t.name << '\n';
            ++failed;
        }
    }
    return failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
