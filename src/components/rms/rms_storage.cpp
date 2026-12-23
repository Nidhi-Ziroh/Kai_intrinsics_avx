#include "rms_storage.hpp"

#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/matrices/basic/matrix.hpp"

#include <cstddef>
#include <expected>
#include <utility>
#include <vector>

namespace support {

    auto rms_storage::construct(const std::size_t vector_dim, const std::size_t batch_size) noexcept
        -> std::expected<rms_storage, status::error>
    {

        std::vector<float> inter_buff(vector_dim);

        auto rms_res = matrix_type::construct(batch_size, vector_dim);
        if (auto err = status::check_error(rms_res)) { return err->propagate(); }
        return rms_storage{ std::move(inter_buff), std::move(*rms_res) };
    }

} // namespace support
