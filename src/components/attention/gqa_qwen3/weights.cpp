#include "weights.hpp"

#include "components/config/model_config.hpp"
#include "core/error/error.hpp"
#include "core/kernel/elementwise.hpp"
#include "core/kernel/pack_b.hpp"
#include "core/matrices/amx/rhs/matrix_view.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "core/simd/dispatcher.hpp"
#include "core/utils/logger.hpp"
#include "optimizer/model_planner.hpp"
#include "optimizer/utils.hpp"

#include <cstddef>
#include <expected>
#include <optional>
#include <ranges>
#include <utility>
#include <vector>

namespace qk_norm {
    namespace weights {

        gqa_weights::gqa_weights(
            std::vector<matrix_type> query_weight,
            std::vector<matrix_type> key_weight,
            std::vector<matrix_type> value_weight,
            std::vector<matrix_type> q_bias,
            std::vector<matrix_type> k_bias,
            std::vector<matrix_type> v_bias,
            std::vector<matrix_type> output_weight,
            std::optional<std::vector<matrix_type>> output_bias)
            : weight_q(std::move(query_weight)),
              weight_k(std::move(key_weight)),
              weight_v(std::move(value_weight)),
              bias_q(std::move(q_bias)),
              bias_k(std::move(k_bias)),
              bias_v(std::move(v_bias)),
              weight_o(std::move(output_weight)),
              bias_o(std::move(output_bias))
        {
            namespace stdrv = std::ranges::views;

            if (!bias_q.value().empty())
            {
                std::vector<matrix_type_fp32> q_bias_vec;
                q_bias_vec.reserve(bias_q.value().size());
                std::vector<matrix_type_fp32> k_bias_vec;
                k_bias_vec.reserve(bias_k.value().size());
                std::vector<matrix_type_fp32> v_bias_vec;
                v_bias_vec.reserve(bias_v.value().size());
                for (auto i : stdrv::iota(std::size_t{}, bias_q.value().size()))
                {
                    auto q_fp32 = matrix_type_fp32::construct(
                        bias_q.value()[i].rows(),
                        bias_q.value()[i].cols(),
                        bias_q.value()[i].tile_rows(),
                        bias_q.value()[i].tile_cols());
                    q_bias_vec.emplace_back(std::move(*q_fp32));
                    auto k_fp32 = matrix_type_fp32::construct(
                        bias_k.value()[i].rows(),
                        bias_k.value()[i].cols(),
                        bias_k.value()[i].tile_rows(),
                        bias_k.value()[i].tile_cols());
                    k_bias_vec.emplace_back(std::move(*k_fp32));
                    auto v_fp32 = matrix_type_fp32::construct(
                        bias_v.value()[i].rows(),
                        bias_v.value()[i].cols(),
                        bias_v.value()[i].tile_rows(),
                        bias_v.value()[i].tile_cols());
                    v_bias_vec.emplace_back(std::move(*v_fp32));
                    kernel::bf16_to_fp32(bias_q.value()[i].data(), q_bias_vec[i].data());
                    kernel::bf16_to_fp32(bias_k.value()[i].data(), k_bias_vec[i].data());
                    kernel::bf16_to_fp32(bias_v.value()[i].data(), v_bias_vec[i].data());
                }
                bias_q_fp32 = std::move(q_bias_vec);
                bias_k_fp32 = std::move(k_bias_vec);
                bias_v_fp32 = std::move(v_bias_vec);
            }
            else
            {
#pragma warning("quick fix for non bias weights, to be removed")
                std::vector<matrix_type_fp32> q_bias_vec;
                q_bias_vec.reserve(bias_q.value().size());
                std::vector<matrix_type_fp32> k_bias_vec;
                k_bias_vec.reserve(bias_k.value().size());
                std::vector<matrix_type_fp32> v_bias_vec;
                v_bias_vec.reserve(bias_v.value().size());
                for (auto i : stdrv::iota(std::size_t{}, bias_q.value().size()))
                {
                    auto q_fp32 = matrix_type_fp32::construct(
                        bias_q.value()[i].rows(),
                        bias_q.value()[i].cols(),
                        bias_q.value()[i].tile_rows(),
                        bias_q.value()[i].tile_cols());
                    q_bias_vec.emplace_back(std::move(*q_fp32));
                    auto k_fp32 = matrix_type_fp32::construct(
                        bias_k.value()[i].rows(),
                        bias_k.value()[i].cols(),
                        bias_k.value()[i].tile_rows(),
                        bias_k.value()[i].tile_cols());
                    k_bias_vec.emplace_back(std::move(*k_fp32));
                    auto v_fp32 = matrix_type_fp32::construct(
                        bias_v.value()[i].rows(),
                        bias_v.value()[i].cols(),
                        bias_v.value()[i].tile_rows(),
                        bias_v.value()[i].tile_cols());
                    v_bias_vec.emplace_back(std::move(*v_fp32));
                }
                bias_q_fp32 = std::move(q_bias_vec);
                bias_k_fp32 = std::move(k_bias_vec);
                bias_v_fp32 = std::move(v_bias_vec);
            }

            if (bias_o.has_value())
            {
                std::vector<matrix_type_fp32> o_bias_vec;
                o_bias_vec.reserve(bias_o.value().size());
                for (auto i : stdrv::iota(std::size_t{}, bias_o.value().size()))
                {
                    auto o_fp32 = matrix_type_fp32::construct(
                        bias_o.value()[i].rows(),
                        bias_o.value()[i].cols(),
                        bias_o.value()[i].tile_rows(),
                        bias_o.value()[i].tile_cols());
                    o_bias_vec.emplace_back(std::move(*o_fp32));

                    kernel::bf16_to_fp32(bias_o.value()[i].data(), o_bias_vec[i].data());
                }
                bias_o_fp32 = std::move(o_bias_vec);
            }
        }

        auto gqa_weights::build_qkv_per_node_split(
            const configs::model_config& config,
            const basic_matrix_type& query_weight,
            const basic_matrix_type& key_weight,
            const basic_matrix_type& value_weight,
            const basic_matrix_type& q_bias,
            const basic_matrix_type& k_bias,
            const basic_matrix_type& v_bias) -> std::expected<void, status::error>
        {
            namespace stdrv = std::ranges::views;

            auto enabled = get_env_size("KAI_QKV_PER_NODE", 0);
            if (!enabled || *enabled == 0) { return {}; }

            // The per-node rebuild repacks weights through the merge pack_b
            // variants, which are only validated for the AMX tile layout;
            // refuse it on machines without AMX-BF16.
            if (!simd::dispatch::kHasAmxBf16)
            {
                LOG_WARN(
                    "[WARN] KAI_QKV_PER_NODE ignored for {}: the per-node Q/K/V "
                    "split requires the AMX-BF16 weight layout.",
                    config.model_name());
                return {};
            }

            const auto node_ids = model_planner::get_attn_qkv_per_node_node_ids();
            const auto nodes    = node_ids.size();

            const auto cache_parts = model_planner::partition::attn_cache_KV_parts;
            // The per-node split gives every NUMA node one Q/K/V weight part
            // covering an equal, whole block of KV heads (num_kv_heads / nodes,
            // which may exceed one, e.g. Phi-4 with 8 KV heads over 4 nodes) plus
            // the Q heads grouped onto them. It is a multi-NUMA optimization, so
            // it needs at least two nodes; the KV heads to divide evenly across
            // nodes and cache parts; the Q heads to divide evenly across nodes;
            // and the GQA groups to be uniform.
            if (nodes < 2 || cache_parts == 0 || (config.num_kv_heads() % nodes) != 0 ||
                (config.num_heads() % nodes) != 0 ||
                (config.num_heads() % config.num_kv_heads()) != 0 ||
                (config.num_kv_heads() % cache_parts) != 0 || (nodes % cache_parts) != 0)
            {

                LOG_WARN(
                    "[WARN] KAI_QKV_PER_NODE ignored for {}: the per-node Q/K/V split "
                    "needs num_kv_heads and num_heads divisible by nodes, uniform GQA "
                    "groups, and num_kv_heads divisible by the cache parts "
                    "(num_heads={}, num_kv_heads={}, nodes={}, cache_parts={}). "
                    "Falling back to the socket-wide split.",
                    config.model_name(),
                    config.num_heads(),
                    config.num_kv_heads(),
                    nodes,
                    cache_parts);

                return {};
            }

            auto tile_split = [](auto& split,
                                 std::size_t tile_cols,
                                 bool pack) -> std::expected<matrix_type, status::error>
            {
                auto tiled_ =
                    matrix_type::construct_from(split, split.rows(), tile_cols, split.node_id());
                if (!tiled_) { return tiled_.error().propagate(); }
                auto tiled = std::move(*tiled_);
                if (pack) { kernel::pack_b(tiled); }
                return tiled;
            };

            auto to_fp32 = [](matrix_type& src) -> std::expected<matrix_type_fp32, status::error>
            {
                auto dst_ = matrix_type_fp32::construct(
                    src.rows(),
                    src.cols(),
                    src.tile_rows(),
                    src.tile_cols(),
                    src.node_id());
                if (!dst_) { return dst_.error().propagate(); }
                auto dst = std::move(*dst_);
                kernel::bf16_to_fp32(src.data(), dst.data());
                return dst;
            };

            auto wq_splits     = split_matrix_vertically(query_weight, node_ids);
            auto wk_splits     = split_matrix_vertically(key_weight, node_ids);
            auto wv_splits     = split_matrix_vertically(value_weight, node_ids);
            auto q_bias_splits = split_matrix_vertically(q_bias, node_ids);
            auto k_bias_splits = split_matrix_vertically(k_bias, node_ids);
            auto v_bias_splits = split_matrix_vertically(v_bias, node_ids);
            if (!wq_splits) { return wq_splits.error().propagate(); }
            if (!wk_splits) { return wk_splits.error().propagate(); }
            if (!wv_splits) { return wv_splits.error().propagate(); }
            if (!q_bias_splits) { return q_bias_splits.error().propagate(); }
            if (!k_bias_splits) { return k_bias_splits.error().propagate(); }
            if (!v_bias_splits) { return v_bias_splits.error().propagate(); }

            const auto wq_tile  = model_planner::partition::core_tiling::sz_wq_col_tile;
            const auto wkv_tile = model_planner::partition::core_tiling::sz_wkv_col_tile;

            weight_q_per_node.reserve(node_ids.size());
            weight_k_per_node.reserve(node_ids.size());
            weight_v_per_node.reserve(node_ids.size());
            bias_q_per_node_fp32.reserve(node_ids.size());
            bias_k_per_node_fp32.reserve(node_ids.size());
            bias_v_per_node_fp32.reserve(node_ids.size());

            LOG_INFO(
                "[INFO] KAI_QKV_PER_NODE active: Q/K/V split into {} per-node parts, "
                "{} KV head(s) per part (num_heads={}, num_kv_heads={})",
                node_ids.size(),
                config.num_kv_heads() / nodes,
                config.num_heads(),
                config.num_kv_heads());

            for (auto i : stdrv::iota(std::size_t{}, node_ids.size()))
            {
                auto wq = tile_split((*wq_splits)[i], wq_tile, true);
                auto wk = tile_split((*wk_splits)[i], wkv_tile, true);
                auto wv = tile_split((*wv_splits)[i], wkv_tile, true);
                if (!wq) { return wq.error().propagate(); }
                if (!wk) { return wk.error().propagate(); }
                if (!wv) { return wv.error().propagate(); }

                auto q_b = tile_split((*q_bias_splits)[i], wq_tile, false);
                auto k_b = tile_split((*k_bias_splits)[i], wkv_tile, false);
                auto v_b = tile_split((*v_bias_splits)[i], wkv_tile, false);
                if (!q_b) { return q_b.error().propagate(); }
                if (!k_b) { return k_b.error().propagate(); }
                if (!v_b) { return v_b.error().propagate(); }

                auto q_b_fp32 = to_fp32(*q_b);
                auto k_b_fp32 = to_fp32(*k_b);
                auto v_b_fp32 = to_fp32(*v_b);
                if (!q_b_fp32) { return q_b_fp32.error().propagate(); }
                if (!k_b_fp32) { return k_b_fp32.error().propagate(); }
                if (!v_b_fp32) { return v_b_fp32.error().propagate(); }

                weight_q_per_node.emplace_back(std::move(*wq));
                weight_k_per_node.emplace_back(std::move(*wk));
                weight_v_per_node.emplace_back(std::move(*wv));
                bias_q_per_node_fp32.emplace_back(std::move(*q_b_fp32));
                bias_k_per_node_fp32.emplace_back(std::move(*k_b_fp32));
                bias_v_per_node_fp32.emplace_back(std::move(*v_b_fp32));
            }

            return {};
        }

        auto gqa_weights::construct_deprecated(
            const configs::model_config& model_config,
            const basic_matrix_type& query_weight,
            const basic_matrix_type& key_weight,
            const basic_matrix_type& value_weight,
            const basic_matrix_type& q_bias,
            const basic_matrix_type& k_bias,
            const basic_matrix_type& v_bias,
            const basic_matrix_type& output_weight,
            std::optional<basic_matrix_type> output_bias) noexcept
            -> std::expected<gqa_weights, status::error>
        {
            auto wq_tiled_ = tiled::row_row_major_numa_bf16::construct_from(
                query_weight,
                query_weight.rows(),
                model_config.dk());
            auto& wq_tiled = *wq_tiled_;

            auto wk_tiled_ = tiled::row_row_major_numa_bf16::construct_from(
                key_weight,
                key_weight.rows(),
                model_config.dk());
            auto& wk_tiled = *wk_tiled_;

            auto wv_tiled_ = tiled::row_row_major_numa_bf16::construct_from(
                value_weight,
                value_weight.rows(),
                model_config.dk());
            auto& wv_tiled = *wv_tiled_;

            auto wo_tiled_ = tiled::row_row_major_numa_bf16::construct_from(
                output_weight,
                model_config.dk(),
                output_weight.cols());

            auto& wo_tiled = *wo_tiled_;

            std::optional<matrix_type> wo_bias_tiled = std::nullopt;
            if (output_bias.has_value())
            {
                auto wo_tiled_bias_ = tiled::row_row_major_numa_bf16::construct_from(
                    *output_bias,
                    output_bias->rows(),
                    output_bias->cols());

                wo_bias_tiled = std::move(*wo_tiled_bias_);
            }

            auto bias_q_tiled_ = tiled::row_row_major_numa_bf16::construct_from(
                q_bias,
                q_bias.rows(),
                model_config.dk());
            auto& bias_q_tiled = *bias_q_tiled_;

            auto bias_k_tiled_ = tiled::row_row_major_numa_bf16::construct_from(
                k_bias,
                k_bias.rows(),
                model_config.dk());
            auto& bias_k_tiled = *bias_k_tiled_;

            auto bias_v_tiled_ = tiled::row_row_major_numa_bf16::construct_from(
                v_bias,
                v_bias.rows(),
                model_config.dk());
            auto& bias_v_tiled = *bias_v_tiled_;

            // return gqa_weights(
            //     std::move(wq_tiled),
            //     std::move(wk_tiled),
            //     std::move(wv_tiled),
            //     std::move(bias_q_tiled),
            //     std::move(bias_k_tiled),
            //     std::move(bias_v_tiled),
            //     std::move(wo_tiled),
            //     std::move(wo_bias_tiled));
        }

        auto gqa_weights::construct(
            const configs::model_config& config,
            const basic_matrix_type& query_weight,
            const basic_matrix_type& key_weight,
            const basic_matrix_type& value_weight,
            const basic_matrix_type& output_weight) noexcept
            -> std::expected<gqa_weights, status::error>
        {
            auto tiled_query = *tiled::row_row_major_numa_bf16::construct_from(
                query_weight,
                query_weight.rows(),
                config.dk());
            auto tiled_key = *tiled::row_row_major_numa_bf16::construct_from(
                key_weight,
                key_weight.rows(),
                config.dk());
            auto tiled_value = *tiled::row_row_major_numa_bf16::construct_from(
                value_weight,
                value_weight.rows(),
                config.dk());
            auto tiled_output = *tiled::row_row_major_numa_bf16::construct_from(
                output_weight,
                config.dk(),
                config.vector_dim());
            // return gqa_weights(
            //     std::move(tiled_query),
            //     std::move(tiled_key),
            //     std::move(tiled_value),
            //     std::move(tiled_output));
        }

        auto gqa_weights::construct(
            const configs::model_config& config,
            basic_matrix_type& query_weight,
            basic_matrix_type& key_weight,
            basic_matrix_type& value_weight,
            basic_matrix_type& q_bias,
            basic_matrix_type& k_bias,
            basic_matrix_type& v_bias,
            basic_matrix_type& output_weight,
            std::optional<std::vector<matrix_type>> relative_bias_encoding)
            -> std::expected<gqa_weights, status::error>
        {
            namespace stdrv = std::ranges::views;

            auto wk_splits =
                *split_matrix_vertically(key_weight, model_planner::get_attn_wkv_node_ids());
            auto wv_splits =
                *split_matrix_vertically(value_weight, model_planner::get_attn_wkv_node_ids());
            auto wq_splits =
                *split_matrix_vertically(query_weight, model_planner::get_attn_wq_node_ids());
            auto wo_splits =
                *split_matrix_vertically(output_weight, model_planner::get_attn_wo_node_ids());

            std::vector<matrix_type> wk_vec;
            std::vector<matrix_type> wv_vec;
            std::vector<matrix_type> wq_vec;
            std::vector<matrix_type> wo_vec;
            wk_vec.reserve(wk_splits.size());
            wv_vec.reserve(wv_splits.size());
            wq_vec.reserve(wq_splits.size());
            wo_vec.reserve(wo_splits.size());

            auto k_bias_splits =
                *split_matrix_vertically(k_bias, model_planner::get_attn_wkv_node_ids());
            auto v_bias_splits =
                *split_matrix_vertically(v_bias, model_planner::get_attn_wkv_node_ids());
            auto q_bias_splits =
                *split_matrix_vertically(q_bias, model_planner::get_attn_wq_node_ids());

            std::vector<matrix_type> k_bias_vec;
            std::vector<matrix_type> v_bias_vec;
            std::vector<matrix_type> q_bias_vec;
            k_bias_vec.reserve(k_bias_splits.size());
            v_bias_vec.reserve(v_bias_splits.size());
            q_bias_vec.reserve(q_bias_splits.size());

            for (auto i : stdrv::iota(std::size_t{}, wk_splits.size()))
            {
                auto wk_tiled_ = matrix_type::construct_from(
                    wk_splits[i],
                    wk_splits[i].rows(),
                    model_planner::partition::core_tiling::sz_wkv_col_tile,
                    wk_splits[i].node_id());
                auto& wk_tiled = *wk_tiled_;
                kernel::pack_b(wk_tiled);
                wk_vec.emplace_back(std::move(wk_tiled));

                auto wv_tiled_ = matrix_type::construct_from(
                    wv_splits[i],
                    wv_splits[i].rows(),
                    model_planner::partition::core_tiling::sz_wkv_col_tile,
                    wv_splits[i].node_id());
                auto& wv_tiled = *wv_tiled_;
                kernel::pack_b(wv_tiled);
                wv_vec.emplace_back(std::move(wv_tiled));

                auto k_bias_tiled_ = matrix_type::construct_from(
                    k_bias_splits[i],
                    k_bias_splits[i].rows(),
                    model_planner::partition::core_tiling::sz_wkv_col_tile,
                    k_bias_splits[i].node_id());
                auto& k_bias_tiled = *k_bias_tiled_;
                k_bias_vec.emplace_back(std::move(k_bias_tiled));

                auto v_bias_tiled_ = matrix_type::construct_from(
                    v_bias_splits[i],
                    v_bias_splits[i].rows(),
                    model_planner::partition::core_tiling::sz_wkv_col_tile,
                    v_bias_splits[i].node_id());
                auto& v_bias_tiled = *v_bias_tiled_;
                v_bias_vec.emplace_back(std::move(v_bias_tiled));
            }
            for (auto i : stdrv::iota(std::size_t{}, wq_splits.size()))
            {
                auto wq_tiled_ = matrix_type::construct_from(
                    wq_splits[i],
                    wq_splits[i].rows(),
                    model_planner::partition::core_tiling::sz_wq_col_tile,
                    wq_splits[i].node_id());
                auto& wq_tiled = *wq_tiled_;
                kernel::pack_b(wq_tiled);
                wq_vec.emplace_back(std::move(wq_tiled));

                auto q_bias_tiled_ = matrix_type::construct_from(
                    q_bias_splits[i],
                    q_bias_splits[i].rows(),
                    model_planner::partition::core_tiling::sz_wq_col_tile,
                    q_bias_splits[i].node_id());
                auto& q_bias_tiled = *q_bias_tiled_;
                q_bias_vec.emplace_back(std::move(q_bias_tiled));
            }
            for (auto i : stdrv::iota(std::size_t{}, wo_splits.size()))
            {
                auto wo_tiled_ = matrix_type::construct_from(
                    wo_splits[i],
                    model_planner::partition::core_tiling::sz_wo_row_tile,
                    model_planner::partition::core_tiling::sz_wo_col_tile,
                    wo_splits[i].node_id());
                auto& wo_tiled = *wo_tiled_;
                kernel::pack_b(wo_tiled);
                wo_vec.emplace_back(std::move(wo_tiled));
            }
            auto weights = gqa_weights(
                std::move(wq_vec),
                std::move(wk_vec),
                std::move(wv_vec),
                std::move(q_bias_vec),
                std::move(k_bias_vec),
                std::move(v_bias_vec),
                std::move(wo_vec),
                std::move(relative_bias_encoding));

            auto per_node = weights.build_qkv_per_node_split(
                config,
                query_weight,
                key_weight,
                value_weight,
                q_bias,
                k_bias,
                v_bias);
            if (!per_node) { return per_node.error().propagate(); }

            return std::move(weights);
        }

        auto gqa_weights::construct(
            const configs::model_config& config,
            basic_matrix_type& query_weight,
            basic_matrix_type& key_weight,
            basic_matrix_type& value_weight,
            std::vector<value_type> query_norm,
            std::vector<value_type> key_norm,
            basic_matrix_type& output_weight) -> std::expected<gqa_weights, status::error>
        {
            // Qwen3 has no QKV bias; zero-filled bias matrices keep the split /
            // pack / per-node build identical to the bias path, and the gammas
            // attached below are what the qwen3 kernels apply before RoPE.
            auto q_bias = *basic_matrix_type::construct(query_weight.rows(), query_weight.cols());
            auto k_bias = *basic_matrix_type::construct(key_weight.rows(), key_weight.cols());
            auto v_bias = *basic_matrix_type::construct(value_weight.rows(), value_weight.cols());

            auto weights = construct(
                config,
                query_weight,
                key_weight,
                value_weight,
                q_bias,
                k_bias,
                v_bias,
                output_weight);
            if (!weights) { return weights.error().propagate(); }

            weights->q_norm = std::move(query_norm);
            weights->k_norm = std::move(key_norm);
            return weights;
        }

        auto gqa_weights::construct_with_o_bias(
            const configs::model_config& config,
            basic_matrix_type& query_weight,
            basic_matrix_type& key_weight,
            basic_matrix_type& value_weight,
            basic_matrix_type& q_bias,
            basic_matrix_type& k_bias,
            basic_matrix_type& v_bias,
            basic_matrix_type& output_weight,
            basic_matrix_type& o_bias) -> std::expected<gqa_weights, status::error>
        {
            namespace stdrv = std::ranges::views;

            auto wk_splits =
                *split_matrix_vertically(key_weight, model_planner::get_attn_wkv_node_ids());
            auto wv_splits =
                *split_matrix_vertically(value_weight, model_planner::get_attn_wkv_node_ids());
            auto wq_splits =
                *split_matrix_vertically(query_weight, model_planner::get_attn_wq_node_ids());
            auto wo_splits =
                *split_matrix_vertically(output_weight, model_planner::get_attn_wo_node_ids());

            auto k_bias_splits =
                *split_matrix_vertically(k_bias, model_planner::get_attn_wkv_node_ids());
            auto v_bias_splits =
                *split_matrix_vertically(v_bias, model_planner::get_attn_wkv_node_ids());
            auto q_bias_splits =
                *split_matrix_vertically(q_bias, model_planner::get_attn_wq_node_ids());
            auto o_bias_splits =
                *split_matrix_vertically(o_bias, model_planner::get_attn_wo_node_ids());

            std::vector<matrix_type> wk_vec;
            std::vector<matrix_type> wv_vec;
            std::vector<matrix_type> wq_vec;
            std::vector<matrix_type> wo_vec;
            std::vector<matrix_type> k_bias_vec;
            std::vector<matrix_type> v_bias_vec;
            std::vector<matrix_type> q_bias_vec;
            std::vector<matrix_type> o_bias_vec;
            wk_vec.reserve(wk_splits.size());
            wv_vec.reserve(wv_splits.size());
            wq_vec.reserve(wq_splits.size());
            wo_vec.reserve(wo_splits.size());
            k_bias_vec.reserve(k_bias_splits.size());
            v_bias_vec.reserve(v_bias_splits.size());
            q_bias_vec.reserve(q_bias_splits.size());
            o_bias_vec.reserve(o_bias_splits.size());

            for (auto i : stdrv::iota(std::size_t{}, wk_splits.size()))
            {
                auto wk_tiled_ = matrix_type::construct_from(
                    wk_splits[i],
                    wk_splits[i].rows(),
                    model_planner::partition::core_tiling::sz_wkv_col_tile,
                    wk_splits[i].node_id());
                auto& wk_tiled = *wk_tiled_;
                auto amx_rhs   = amx::rhs::matrix_view{ wk_tiled.view() };
                amx_rhs.align();
                wk_vec.emplace_back(std::move(wk_tiled));

                auto wv_tiled_ = matrix_type::construct_from(
                    wv_splits[i],
                    wv_splits[i].rows(),
                    model_planner::partition::core_tiling::sz_wkv_col_tile,
                    wv_splits[i].node_id());
                auto& wv_tiled = *wv_tiled_;
                amx_rhs        = amx::rhs::matrix_view{ wv_tiled.view() };
                amx_rhs.align();
                wv_vec.emplace_back(std::move(wv_tiled));

                auto k_bias_tiled_ = matrix_type::construct_from(
                    k_bias_splits[i],
                    k_bias_splits[i].rows(),
                    model_planner::partition::core_tiling::sz_wkv_col_tile,
                    k_bias_splits[i].node_id());
                auto& k_bias_tiled = *k_bias_tiled_;
                k_bias_vec.emplace_back(std::move(k_bias_tiled));

                auto v_bias_tiled_ = matrix_type::construct_from(
                    v_bias_splits[i],
                    v_bias_splits[i].rows(),
                    model_planner::partition::core_tiling::sz_wkv_col_tile,
                    v_bias_splits[i].node_id());
                auto& v_bias_tiled = *v_bias_tiled_;
                v_bias_vec.emplace_back(std::move(v_bias_tiled));
            }

            for (auto i : stdrv::iota(std::size_t{}, wq_splits.size()))
            {
                auto wq_tiled_ = matrix_type::construct_from(
                    wq_splits[i],
                    wq_splits[i].rows(),
                    model_planner::partition::core_tiling::sz_wq_col_tile,
                    wq_splits[i].node_id());
                auto& wq_tiled = *wq_tiled_;
                auto amx_rhs   = amx::rhs::matrix_view{ wq_tiled.view() };
                amx_rhs.align();
                wq_vec.emplace_back(std::move(wq_tiled));

                auto q_bias_tiled_ = matrix_type::construct_from(
                    q_bias_splits[i],
                    q_bias_splits[i].rows(),
                    model_planner::partition::core_tiling::sz_wq_col_tile,
                    q_bias_splits[i].node_id());
                auto& q_bias_tiled = *q_bias_tiled_;
                q_bias_vec.emplace_back(std::move(q_bias_tiled));
            }

            for (auto i : stdrv::iota(std::size_t{}, wo_splits.size()))
            {
                auto wo_tiled_ = matrix_type::construct_from(
                    wo_splits[i],
                    model_planner::partition::core_tiling::sz_wo_row_tile,
                    model_planner::partition::core_tiling::sz_wo_col_tile,
                    wo_splits[i].node_id());
                auto& wo_tiled = *wo_tiled_;
                auto amx_rhs   = amx::rhs::matrix_view{ wo_tiled.view() };
                amx_rhs.align();
                wo_vec.emplace_back(std::move(wo_tiled));

                auto o_bias_tiled_ = matrix_type::construct_from(
                    o_bias_splits[i],
                    o_bias_splits[i].rows(),
                    model_planner::partition::core_tiling::sz_wo_col_tile,
                    o_bias_splits[i].node_id());
                auto& wo_bias_tiled = *o_bias_tiled_;
                o_bias_vec.emplace_back(std::move(wo_bias_tiled));
            }

            return gqa_weights(
                std::move(wq_vec),
                std::move(wk_vec),
                std::move(wv_vec),
                std::move(q_bias_vec),
                std::move(k_bias_vec),
                std::move(v_bias_vec),
                std::move(wo_vec),
                std::move(o_bias_vec));
        }

        auto gqa_weights::construct_vit_huge_weights(
            const configs::model_config& config,
            basic_matrix_type& query_weight,
            basic_matrix_type& key_weight,
            basic_matrix_type& value_weight,
            basic_matrix_type& q_bias,
            basic_matrix_type& k_bias,
            basic_matrix_type& v_bias,
            basic_matrix_type& output_weight,
            basic_matrix_type& o_bias) -> std::expected<gqa_weights, status::error>
        {
            namespace stdrv = std::ranges::views;

            auto wk_splits =
                *split_matrix_vertically(key_weight, model_planner::get_attn_wkv_node_ids());
            auto wv_splits =
                *split_matrix_vertically(value_weight, model_planner::get_attn_wkv_node_ids());
            auto wq_splits =
                *split_matrix_vertically(query_weight, model_planner::get_attn_wq_node_ids());
            auto wo_splits =
                *split_matrix_vertically(output_weight, model_planner::get_attn_wo_node_ids());

            auto k_bias_splits =
                *split_matrix_vertically(k_bias, model_planner::get_attn_wkv_node_ids());
            auto v_bias_splits =
                *split_matrix_vertically(v_bias, model_planner::get_attn_wkv_node_ids());
            auto q_bias_splits =
                *split_matrix_vertically(q_bias, model_planner::get_attn_wq_node_ids());
            auto o_bias_splits =
                *split_matrix_vertically(o_bias, model_planner::get_attn_wo_node_ids());

            std::vector<matrix_type> wk_vec;
            std::vector<matrix_type> wv_vec;
            std::vector<matrix_type> wq_vec;
            std::vector<matrix_type> wo_vec;
            std::vector<matrix_type> k_bias_vec;
            std::vector<matrix_type> v_bias_vec;
            std::vector<matrix_type> q_bias_vec;
            std::vector<matrix_type> o_bias_vec;
            wk_vec.reserve(wk_splits.size());
            wv_vec.reserve(wv_splits.size());
            wq_vec.reserve(wq_splits.size());
            wo_vec.reserve(wo_splits.size());
            k_bias_vec.reserve(k_bias_splits.size());
            v_bias_vec.reserve(v_bias_splits.size());
            q_bias_vec.reserve(q_bias_splits.size());
            o_bias_vec.reserve(o_bias_splits.size());

            for (auto i : stdrv::iota(std::size_t{}, wk_splits.size()))
            {
                auto wk_tiled_ = matrix_type::construct_from(
                    wk_splits[i],
                    wk_splits[i].rows(),
                    config.dk(),
                    wk_splits[i].node_id());
                auto& wk_tiled = *wk_tiled_;

                auto amx_rhs = amx::rhs::matrix_view{ wk_tiled.view() };
                amx_rhs.align();
                wk_vec.emplace_back(std::move(wk_tiled));

                auto wv_tiled_ = matrix_type::construct_from(
                    wv_splits[i],
                    wv_splits[i].rows(),
                    config.dk(),
                    wv_splits[i].node_id());
                auto& wv_tiled = *wv_tiled_;

                amx_rhs = amx::rhs::matrix_view{ wv_tiled.view() };
                amx_rhs.align();
                wv_vec.emplace_back(std::move(wv_tiled));

                auto k_bias_tiled_ = matrix_type::construct_from(
                    k_bias_splits[i],
                    k_bias_splits[i].rows(),
                    config.dk(),
                    k_bias_splits[i].node_id());
                auto& k_bias_tiled = *k_bias_tiled_;

                k_bias_vec.emplace_back(std::move(k_bias_tiled));

                auto v_bias_tiled_ = matrix_type::construct_from(
                    v_bias_splits[i],
                    v_bias_splits[i].rows(),
                    config.dk(),
                    v_bias_splits[i].node_id());
                auto& v_bias_tiled = *v_bias_tiled_;

                v_bias_vec.emplace_back(std::move(v_bias_tiled));
            }

            for (auto i : stdrv::iota(std::size_t{}, wq_splits.size()))
            {
                auto wq_tiled_ = matrix_type::construct_from(
                    wq_splits[i],
                    wq_splits[i].rows(),
                    config.dk(),
                    wq_splits[i].node_id());
                auto& wq_tiled = *wq_tiled_;

                auto amx_rhs = amx::rhs::matrix_view{ wq_tiled.view() };
                amx_rhs.align();
                wq_vec.emplace_back(std::move(wq_tiled));

                auto q_bias_tiled_ = matrix_type::construct_from(
                    q_bias_splits[i],
                    q_bias_splits[i].rows(),
                    config.dk(),
                    q_bias_splits[i].node_id());
                auto& q_bias_tiled = *q_bias_tiled_;

                q_bias_vec.emplace_back(std::move(q_bias_tiled));
            }

            for (auto i : stdrv::iota(std::size_t{}, wo_splits.size()))
            {
                auto wo_tiled_ = matrix_type::construct_from(
                    wo_splits[i],
                    config.dk(),
                    model_planner::partition::node_tiling::sz_wo_col_tile,
                    model_planner::partition::node_tiling::sz_wo_row_tile,
                    model_planner::partition::node_tiling::sz_wo_col_tile,
                    model_planner::partition::core_tiling::sz_wo_row_tile,
                    model_planner::partition::core_tiling::sz_wo_col_tile,
                    wo_splits[i].node_id());
                auto& wo_tiled = *wo_tiled_;

                auto amx_rhs = amx::rhs::matrix_view{ wo_tiled.view() };
                amx_rhs.align();
                wo_vec.emplace_back(std::move(wo_tiled));

                auto o_bias_tiled_ = matrix_type::construct_from(
                    o_bias_splits[i],
                    o_bias_splits[i].rows(),
                    model_planner::partition::core_tiling::sz_wo_col_tile,
                    o_bias_splits[i].node_id());
                auto& o_bias_tiled = *o_bias_tiled_;

                o_bias_vec.emplace_back(std::move(o_bias_tiled));
            }

            return gqa_weights(
                std::move(wq_vec),
                std::move(wk_vec),
                std::move(wv_vec),
                std::move(q_bias_vec),
                std::move(k_bias_vec),
                std::move(v_bias_vec),
                std::move(wo_vec),
                std::move(o_bias_vec));
        }
    } // namespace weights
} // namespace qk_norm