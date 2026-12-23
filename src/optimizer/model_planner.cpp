#include "model_planner.hpp"
#include "core/error/error.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix_view.hpp"
#include "optimizer/hardware_config.hpp"
#include <algorithm>
#include <cstddef>
#include <expected>
#include <utility>
#include <vector>

auto model_planner::get_rms_row_indices(
    std::size_t rows,
    std::size_t core_id,
    std::size_t total_cores) -> std::expected<std::vector<size_t>, status::error>
{
    /**
     * @brief Compute rows assigned to a given core.
     *
     * Distributes rows contiguously across all detected CPU cores.
     * Extra rows are assigned to lower-indexed cores.
     *
     * @param rows   Total number of rows.
     * @param core_id Zero-based core index.
     *
     * @return Vector of row indices on success, or error on invalid input.
     */

    // auto n_cores = omp_get_max_threads();
    auto n_cores = total_cores; // cores_per_socket
    if (core_id >= n_cores)
    {
        return status::error::construct(
            status::error_code::invalid_arguments,
            "invalid core_id, must be < n_cores");
    };
    std::vector<size_t> assigned_rows;
    size_t const rows_per_core = rows / n_cores;
    size_t const extra_rows    = rows % n_cores;
    size_t const size          = rows_per_core + (core_id < extra_rows ? 1 : 0);
    size_t const start         = (core_id * rows_per_core) + std::min(core_id, extra_rows);
    assigned_rows.reserve(size);
    for (size_t i = 0; i < size; ++i) { assigned_rows.push_back(start + i); }
    return assigned_rows;
}

auto model_planner::get_gemm_block_indices(
    const std::size_t total_cores,
    const std::size_t core_index,
    const std::size_t rows,
    const std::size_t cols)
    -> std::expected<std::vector<std::pair<std::size_t, std::size_t>>, status::error>
{
#if NDEBUG
    if (total_cores == 0 || cols == 0 || rows == 0)
    {
        return status::error::construct(
            status::error_code::invalid_input,
            "total cores or rows/cols cannot be zero!");
    }
    if (core_index >= total_cores)
    {
        return status::error::construct(
            status::error_code::invalid_input,
            "core index cannot excceed total cores!");
    }
#endif
    const std::size_t total                = rows * cols;
    const std::size_t completely_divisible = total / total_cores;
    const std::size_t start                = core_index * completely_divisible;
    const std::size_t end                  = start + completely_divisible;
    const std::size_t remaining            = total % total_cores;

    std::vector<std::pair<std::size_t, std::size_t>> result;
    result.reserve((end - start) + 1);

    for (std::size_t linear = start; linear < end; ++linear)
    {
        const std::size_t i = linear / cols;
        const std::size_t j = linear % cols;

        result.emplace_back(i, j);
    }
    if (core_index < remaining)
    {
        const std::size_t index = (total_cores * completely_divisible) + core_index;
        const std::size_t i     = index / cols;
        const std::size_t j     = index % cols;
        result.emplace_back(i, j);
    }
    return result;
}

template <typename dtype>
auto model_planner::calculate_gemm_block_size(std::size_t m, std::size_t n, std::size_t k)
    -> std::expected<std::size_t, status::error>
{
    if (m == 0 || n == 0 || k == 0)
    {
        return status::error::construct(
            status::error_code::invalid_dimensions,
            "dimensions cannot be zero!");
    }

    return ((m * k) * sizeof(dtype)) + ((k * n) * sizeof(dtype)) + ((m * n) * sizeof(dtype));
}

template <typename dtype>
auto model_planner::recalculate_size_k(
    std::size_t m,
    std::size_t n,
    std::size_t k,
    std::size_t cache_size) -> std::size_t
{
    const auto memory_left  = cache_size - ((m * n) * sizeof(dtype));
    const auto elements_fit = memory_left / sizeof(dtype);

    const auto k_part = elements_fit / (m + n);
    return std::min<std::size_t>(k_part, k);
}

auto model_planner::get_gemm_block_idx_for_K_cache(
    const std::size_t kv_head_index,
    const tiled::matrix_view<__bf16, row_major, row_major> m)
    -> std::expected<std::vector<std::pair<std::size_t, std::size_t>>, status::error>
{
    std::vector<std::pair<std::size_t, std::size_t>> indices;
    indices.reserve(m.vertical_tiles());
    for (std::size_t i = 0; i < m.vertical_tiles(); ++i) { indices.emplace_back(kv_head_index, i); }
    return indices;
}

auto model_planner::get_gemm_block_idx_for_V_cache(
    const std::size_t kv_head_index,
    const tiled::matrix_view<__bf16, row_major, row_major> m)
    -> std::expected<std::vector<std::pair<std::size_t, std::size_t>>, status::error>
{
    std::vector<std::pair<std::size_t, std::size_t>> indices;
    indices.reserve(m.horizontal_tiles());
    for (std::size_t i = 0; i < m.horizontal_tiles(); ++i)
    {
        indices.emplace_back(i, kv_head_index);
    }
    return indices;
}

auto model_planner::get_input_x_idx(configs::hardware_config& hw_config, size_t core_id) -> size_t
{
    return partition::input_x_idx[hw_config.get_node_id(core_id)];
}
auto model_planner::get_input_rms_out_idx(configs::hardware_config& hw_config, size_t core_id)
    -> size_t
{
    return partition::input_rms_out_idx[hw_config.get_node_id(core_id)];
}
namespace {
    // input_rms_out_idx is indexed by NUMA node; a socket's entry is the one for
    // its first node.
    auto rms_part_of_socket(configs::hardware_config& hw_config, std::size_t socket) -> std::size_t
    {
        const auto nodes_per_socket = std::max<std::size_t>(
            hw_config.numa_nodes() / std::max<std::size_t>(hw_config.sockets(), 1),
            1);
        return model_planner::partition::input_rms_out_idx[socket * nodes_per_socket];
    }
} // namespace

auto model_planner::get_rms_part_cores(configs::hardware_config& hw_config, size_t core_id)
    -> size_t
{
    const auto cores_per_socket = hw_config.cores_per_socket();
    const auto part             = rms_part_of_socket(hw_config, core_id / cores_per_socket);
    std::size_t sockets_on_part = 0;
    for (std::size_t s = 0; s < hw_config.sockets(); ++s)
    {
        if (rms_part_of_socket(hw_config, s) == part) { ++sockets_on_part; }
    }
    return sockets_on_part * cores_per_socket;
}

auto model_planner::get_rms_part_local_tid(configs::hardware_config& hw_config, size_t core_id)
    -> size_t
{
    const auto cores_per_socket = hw_config.cores_per_socket();
    const auto socket           = core_id / cores_per_socket;
    const auto part             = rms_part_of_socket(hw_config, socket);
    std::size_t rank            = 0;
    for (std::size_t s = 0; s < socket; ++s)
    {
        if (rms_part_of_socket(hw_config, s) == part) { ++rank; }
    }
    return (rank * cores_per_socket) + (core_id % cores_per_socket);
}

auto model_planner::get_lm_input_idx(configs::hardware_config& hw_config, size_t core_id) -> size_t
{
    return partition::lm_input_idx[hw_config.get_node_id(core_id)];
}
auto model_planner::get_ffn_w1_idx(configs::hardware_config& hw_config, size_t core_id) -> size_t
{
    return partition::ffn_weights_w1_idx[hw_config.get_node_id(core_id)];
}
auto model_planner::get_ffn_w2_idx(configs::hardware_config& hw_config, size_t core_id) -> size_t
{
    return partition::ffn_weights_w2_idx[hw_config.get_node_id(core_id)];
}
auto model_planner::get_ffn_w3_idx(configs::hardware_config& hw_config, size_t core_id) -> size_t
{
    return partition::ffn_weights_w3_idx[hw_config.get_node_id(core_id)];
}
auto model_planner::get_ffn_out_xw1_idx(configs::hardware_config& hw_config, size_t core_id)
    -> size_t
{
    return partition::ffn_out_xw1_idx[hw_config.get_node_id(core_id)];
}
auto model_planner::get_ffn_out_xw2_idx(configs::hardware_config& hw_config, size_t core_id)
    -> size_t
{
    return partition::ffn_out_xw2_idx[hw_config.get_node_id(core_id)];
}
auto model_planner::get_ffn_out_w3_idx(configs::hardware_config& hw_config, size_t core_id)
    -> size_t
{
    return partition::ffn_out_w3_idx[hw_config.get_node_id(core_id)];
}
auto model_planner::get_ffn_out_o1_idx(configs::hardware_config& hw_config, size_t core_id)
    -> size_t
{
    return partition::ffn_out_o1_idx[hw_config.get_node_id(core_id)];
}

auto model_planner::get_input_x_node_ids() -> std::vector<size_t>
{
    auto ids = partition::input_x_node_id;
    return { ids.begin(), ids.end() };
}

auto model_planner::get_lm_input_node_ids() -> std::vector<size_t>
{
    auto ids = partition::lm_input_node_id;
    return { ids.begin(), ids.end() };
}
auto model_planner::get_ffn_w1_node_ids() -> std::vector<size_t>
{
    auto ids = partition::ffn_weights_w1_node_id;
    return { ids.begin(), ids.end() };
}
auto model_planner::get_ffn_w2_node_ids() -> std::vector<size_t>
{
    auto ids = partition::ffn_weights_w2_node_id;
    return { ids.begin(), ids.end() };
}
auto model_planner::get_ffn_w3_node_ids() -> std::vector<size_t>
{
    auto ids = partition::ffn_weights_w3_node_id;
    return { ids.begin(), ids.end() };
}
auto model_planner::get_ffn_xw1_node_ids() -> std::vector<size_t>
{
    auto ids = partition::ffn_out_xw1_node_id;
    return { ids.begin(), ids.end() };
}
auto model_planner::get_ffn_xw2_node_ids() -> std::vector<size_t>
{
    auto ids = partition::ffn_out_xw2_node_id;
    return { ids.begin(), ids.end() };
}
auto model_planner::get_ffn_o1_node_ids() -> std::vector<size_t>
{
    auto ids = partition::ffn_out_o1_node_id;
    return { ids.begin(), ids.end() };
}

auto model_planner::get_ffn_w3_out_node_ids() -> std::vector<size_t>
{
    auto ids = partition::ffn_out_w3_out_node_id;
    return { ids.begin(), ids.end() };
}

// GQA
auto model_planner::get_attn_wkv_node_ids() -> std::vector<size_t>
{
    auto ids = partition::attn_weights_wkv_node_id;
    return { ids.begin(), ids.end() };
}
auto model_planner::get_attn_wq_node_ids() -> std::vector<size_t>
{
    auto ids = partition::attn_weights_wq_node_id;
    return { ids.begin(), ids.end() };
}
auto model_planner::get_attn_wo_node_ids() -> std::vector<size_t>
{
    auto ids = partition::attn_weights_wo_node_id;
    return { ids.begin(), ids.end() };
}

auto model_planner::get_attn_qkv_per_node_node_ids() -> std::vector<size_t>
{
    auto ids = partition::attn_weights_qkv_per_node_node_id;
    return { ids.begin(), ids.end() };
}
auto model_planner::get_attn_qkv_per_node_idx(configs::hardware_config& hw_config, size_t core_id)
    -> size_t
{
    return partition::attn_weights_qkv_per_node_idx[hw_config.get_node_id(core_id)];
}

auto model_planner::get_attn_wkv_idx(configs::hardware_config& hw_config, size_t core_id) -> size_t
{
    return partition::attn_weights_wkv_idx[hw_config.get_node_id(core_id)];
}
auto model_planner::get_attn_wq_idx(configs::hardware_config& hw_config, size_t core_id) -> size_t
{
    return partition::attn_weights_wq_idx[hw_config.get_node_id(core_id)];
}
auto model_planner::get_attn_wo_idx(configs::hardware_config& hw_config, size_t core_id) -> size_t
{
    return partition::attn_weights_wo_idx[hw_config.get_node_id(core_id)];
}

auto model_planner::get_attn_out_KV_idx(configs::hardware_config& hw_config, size_t core_id)
    -> size_t
{
    return partition::attn_out_KV_idx[hw_config.get_node_id(core_id)];
}
auto model_planner::get_attn_out_Q_idx(configs::hardware_config& hw_config, size_t core_id)
    -> size_t
{
    return partition::attn_out_Q_idx[hw_config.get_node_id(core_id)];
}

auto model_planner::get_attn_out_Q_node_ids() -> std::vector<size_t>
{
    auto ids = partition::attn_out_Q_node_id;
    return { ids.begin(), ids.end() };
}
auto model_planner::get_attn_out_KV_node_ids() -> std::vector<size_t>
{
    auto ids = partition::attn_out_KV_node_id;
    return { ids.begin(), ids.end() };
}
auto model_planner::get_attn_cache_KV_node_ids() -> std::vector<size_t>
{
    auto ids = partition::attn_cache_KV_node_id;
    return { ids.begin(), ids.end() };
}

auto model_planner::get_attn_out_QKT_node_ids() -> std::vector<size_t>
{
    auto ids = partition::attn_out_QKT_node_id;
    return { ids.begin(), ids.end() };
}

auto model_planner::get_attn_out_QKTV_node_ids() -> std::vector<size_t>
{
    auto ids = partition::attn_out_QKTV_node_id;
    return { ids.begin(), ids.end() };
}

auto model_planner::get_attn_cache_KV_idx(configs::hardware_config& hw_config, size_t core_id)
    -> size_t
{
    return partition::attn_cache_KV_idx[hw_config.get_node_id(core_id)];
}

auto model_planner::get_attn_out_QKTV_idx(configs::hardware_config& hw_config, size_t core_id)
    -> size_t
{
    return partition::attn_out_QKTV_idx[hw_config.get_node_id(core_id)];
}

auto model_planner::get_attn_out_QKT_idx(
    configs::hardware_config& hw_config,
    size_t core_id,
    size_t head_id) -> size_t
{
    auto node_id       = partition::attn_out_QKT_idx[hw_config.get_node_id(core_id)];
    auto first_offset  = (partition::input_x_parts * partition::heads_per_node * (node_id / 2));
    auto second_offset = partition::heads_per_node * (node_id % 2);
    auto third_offset  = (head_id % partition::heads_per_node);
    return first_offset + second_offset + third_offset;
}

auto model_planner::get_attn_out_wo_idx(configs::hardware_config& hw_config, size_t core_id)
    -> size_t
{
    return partition::attn_out_wo_idx[hw_config.get_node_id(core_id)];
}

auto model_planner::get_attn_out_wo_node_ids() -> std::vector<size_t>
{
    auto ids = partition::attn_out_wo_node_id;
    return { ids.begin(), ids.end() };
}
auto model_planner::get_lm_w1_idx(configs::hardware_config& hw_config, size_t core_id)
    -> std::size_t
{
    return partition::lm_w1_idx[hw_config.get_node_id(core_id)];
}

auto model_planner::get_logit_idx(configs::hardware_config& hw_config, size_t core_id)
    -> std::size_t
{
    return partition::logit_idx[hw_config.get_node_id(core_id)];
}

auto model_planner::get_logit_ids() -> std::vector<std::size_t>
{
    auto ids = partition::logit_node_id;
    return { ids.begin(), ids.end() };
}

auto model_planner::get_lm_w1_ids() -> std::vector<std::size_t>
{
    auto ids = partition::lm_w1_node_id;
    return { ids.begin(), ids.end() };
}
