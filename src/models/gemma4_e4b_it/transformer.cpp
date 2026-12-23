#include "transformer.hpp"

#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/embedding/token_embedding.hpp"
#include "components/lm_head/lm_head.hpp"
#include "components/lm_head/weights.hpp"
#include "components/rms/rms_norm.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/utils/logger.hpp"
#include "core/utils/utils.hpp"
#include "decoder.hpp"
#include "hf_weights.hpp"
#include "layout.hpp"
#include "npy_dump.hpp"
#include "optimizer/model_planner.hpp"
#include "optimizer/utils.hpp"
#include "ple_inputs.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <expected>
#include <memory>
#include <optional>
#include <print>
#include <string>
#include <utility>
#include <vector>

namespace model {
    namespace gemma4_e4b_it {
        namespace {
            // sqrt(2560) rounded to bf16, which is what HF multiplies by.
            constexpr float embed_scale = 50.5F;

            // Prompt rows are split across buffer1 parts like the attention splits them.
            struct row_ref
            {
                std::size_t part;
                std::size_t row;
            };
            auto prompt_rows(std::size_t num_tokens) -> std::vector<row_ref>
            {
                const std::size_t parts = model_planner::partition::input_x_parts;
                const std::size_t M     = model_planner::partition::core_tiling::sz_x_row_M;
                const std::size_t first =
                    parts > 1 ? std::min(num_tokens, M * ceil_divide(ceil_divide(num_tokens, parts), M))
                              : num_tokens;
                std::vector<row_ref> rows;
                for (std::size_t p = 0; p < parts; ++p)
                {
                    const std::size_t begin = p * first;
                    if (begin >= num_tokens) { break; }
                    const std::size_t count = std::min(first, num_tokens - begin);
                    for (std::size_t r = 0; r < count; ++r) { rows.push_back({ p, r }); }
                }
                return rows;
            }

            void select_partition(optimizer::model_type m)
            {
                model_planner::partition::initialize(model_planner::max_threads, m);
            }
        } // namespace

        auto transformer::construct(configs::model_config& model_config, gemma4_e4b_it::hf_weights hf_wts)
            -> std::expected<transformer, status::error>
        {
            constexpr std::size_t L = layout::num_layers;

            auto full_config = model_config.clone();
            full_config.set_dk(layout::full_head_dim);

            // ---- partition-independent pieces (built under the sliding table) ----
            select_partition(optimizer::model_gemma4_e4b_it);

            auto io_buffer = buffer::io_buffer::construct();
            if (auto err = status::check_error(io_buffer)) { return err->propagate(); }
            auto io_buffer_shared = std::make_shared<buffer::io_buffer>(std::move(*io_buffer));

            auto embedding_matrix = std::move(hf_wts.token_embedding.value());
            auto embedding_tiled  = tiled::row_row_major_numa_bf16::construct_from(
                embedding_matrix, embedding_matrix.rows(), embedding_matrix.cols());
            auto embedding_block = component::token_embed::construct(std::move(*embedding_tiled));

            auto ffn_buffer = buffer::ffn_buffer::construct(model_config);
            if (auto err = status::check_error(ffn_buffer)) { return err->propagate(); }
            auto ffn_buffer_shared = std::make_shared<buffer::ffn_buffer>(std::move(*ffn_buffer));

            std::vector<std::optional<decoder>> slots(L);

            auto build_kind = [&](layout::attn_kind kind,
                                  const configs::model_config& cfg,
                                  const std::shared_ptr<buffer::gqa_buffer>& gqa)
            {
                std::vector<std::size_t> owners;
                std::vector<std::size_t> shared;
                for (std::size_t i = 0; i < L; ++i)
                {
                    if (layout::kind_of(i) != kind) { continue; }
                    (layout::is_kv_shared(i) ? shared : owners).push_back(i);
                }

#pragma omp parallel for schedule(dynamic)
                for (std::size_t n = 0; n < owners.size(); ++n)
                {
                    const auto i = owners[n];
                    slots[i].emplace(decoder::construct(
                        cfg, i, io_buffer_shared, gqa, ffn_buffer_shared, hf_wts.decoders.at(i).value(), nullptr));
                }
                for (auto i : shared)
                {
                    auto producer_cache = slots[layout::kv_producer_of(i)]->kv_cache();
                    slots[i].emplace(decoder::construct(
                        cfg, i, io_buffer_shared, gqa, ffn_buffer_shared, hf_wts.decoders.at(i).value(),
                        producer_cache));
                }
            };

            // ---- sliding layers: dk 256 tiles ----
            auto gqa_sliding = buffer::gqa_buffer::construct(model_config);
            if (auto err = status::check_error(gqa_sliding)) { return err->propagate(); }
            auto gqa_sliding_shared = std::make_shared<buffer::gqa_buffer>(std::move(*gqa_sliding));
            build_kind(layout::attn_kind::sliding, model_config, gqa_sliding_shared);

            select_partition(optimizer::model_gemma4_e4b_it_full);
            auto gqa_full = buffer::gqa_buffer::construct(full_config);
            if (auto err = status::check_error(gqa_full)) { select_partition(optimizer::model_gemma4_e4b_it); return err->propagate(); }
            auto gqa_full_shared = std::make_shared<buffer::gqa_buffer>(std::move(*gqa_full));
            build_kind(layout::attn_kind::full, full_config, gqa_full_shared);
            select_partition(optimizer::model_gemma4_e4b_it);

            std::vector<decoder> decoders;
            decoders.reserve(L);
            for (auto& s : slots) { decoders.push_back(std::move(*s)); }

            auto final_rms_block = component::rms_norm::construct(model_config, std::move(hf_wts.final_rmsnorm.value()));
            auto lm_buffer       = buffer::lm_head_buffer::construct(model_config);
            auto lm_wts          = weights::lm_head_weights::construct(hf_wts.lm_head.value());
            auto lmhead_block    = component::lm_head::construct(std::move(lm_wts.value()), std::move(*lm_buffer));

            auto t = transformer(
                model_config.clone(),
                std::move(decoders),
                std::move(*embedding_block),
                std::move(final_rms_block),
                std::move(*lmhead_block),
                io_buffer_shared,
                std::move(hf_wts.ple_embedding.value()),
                std::move(hf_wts.ple_model_projection.value()),
                std::move(hf_wts.ple_projection_norm.value()));

            auto opt = get_env_size("KAI_OPT", 0);
            t.m_optimization = status::has_error(opt) ? 1 : opt.value();
            std::println("Optimization set to {}", t.m_optimization);
            return t;
        }

        void transformer::scale_embedding()
        {
            scale_parallel(m_io_buffer_shared->buffer1[0], embed_scale);
            if (model_planner::max_threads > 24) { scale_parallel(m_io_buffer_shared->buffer1[1], embed_scale); }
        }

        auto transformer::gather_rows(std::size_t num_tokens) const -> std::vector<__bf16>
        {
            constexpr std::size_t H = layout::hidden;
            std::vector<__bf16> out(num_tokens * H);
            const auto rows = prompt_rows(num_tokens);
            for (std::size_t t = 0; t < rows.size(); ++t)
            {
                const auto& m = m_io_buffer_shared->buffer1[rows[t].part];
                for (std::size_t j = 0; j < H; ++j) { out[t * H + j] = m[rows[t].row, j]; }
            }
            return out;
        }

        auto transformer::ple_inputs_for(const std::vector<std::size_t>& tokens, std::size_t num_tokens) const
            -> std::vector<__bf16>
        {
            auto embeds = gather_rows(num_tokens);
            auto ple    = compute_ple_inputs(tokens, embeds, m_ple_embedding, m_ple_model_projection, m_ple_projection_norm);
            if (!ple)
            {
                std::println("compute_ple_inputs failed: {}", ple.error());
                return std::vector<__bf16>(num_tokens * layout::num_layers * layout::ple_dim);
            }
            if (debug_dump::enabled() && num_tokens > 1)
            {
                debug_dump::dump("embed", embeds, { num_tokens, layout::hidden });
                debug_dump::dump("per_layer_inputs", *ple, { num_tokens, layout::num_layers, layout::ple_dim });
            }
            return std::move(*ple);
        }

        auto transformer::forward(const std::vector<std::size_t>& tokens, configs::batch_config& batch) noexcept
            -> std::size_t
        {
            const std::size_t S = tokens.size();
            auto embed_status   = m_embedding.apply(tokens, m_io_buffer_shared->buffer1);
            scale_embedding();

            const auto ple = ple_inputs_for(tokens, S);

            for (std::size_t i = 0; i < m_decoders.size(); ++i)
            {
                if (auto r = m_decoders[i].forward_parallel(batch, ple); !r)
                {
                    std::println("layer {} failed: {}", i, r.error().message());
                }
                if (debug_dump::enabled())
                {
                    char name[32];
                    std::snprintf(name, sizeof(name), "layer_%02zu_out", i);
                    debug_dump::dump(name, gather_rows(S), { S, layout::hidden });
                }
            }

            m_final_norm.forward_parallel(m_io_buffer_shared->buffer1, m_io_buffer_shared->buffer1, batch);
            if (debug_dump::enabled()) { debug_dump::dump("final_norm", gather_rows(S), { S, layout::hidden }); }

            auto lm_result = m_lm_head.forward_parallel(m_io_buffer_shared->buffer1, S);
            return lm_result.value();
        }

        auto transformer::forward_next(std::size_t token_id, configs::batch_config& batch) noexcept -> std::size_t
        {
            auto embed_status = m_embedding.apply(token_id, m_io_buffer_shared->buffer1[0]);
            scale_embedding();

            const auto ple = ple_inputs_for({ token_id }, 1);

            for (auto& d : m_decoders)
            {
                auto r = (m_optimization == 1) ? d.forward_next_opt1(batch, ple) : d.forward_next(batch, ple);
                if (!r) { std::println("decode layer failed: {}", r.error().message()); }
            }

            m_final_norm.forward_next_parallel(m_io_buffer_shared->buffer1[0], m_io_buffer_shared->buffer1[0]);
            auto lm_result = m_lm_head.forward_next_parallel(m_io_buffer_shared->buffer1);
            return lm_result.value();
        }

        auto transformer::resize_for_next_token() -> void
        {
            constexpr std::size_t first_full = 5;
            if (auto e = status::check_and_parse_error(
                    m_io_buffer_shared->resize_for_next_token_generation(),
                    m_decoders[0].resize_for_next_token_generation(),
                    m_decoders[first_full].resize_for_next_token_generation()))
            {
            }
        }

        auto transformer::is_eos(std::size_t token_id) -> bool { return m_config.eos_ids().contains(token_id); }

        void transformer::reset()
        {
            constexpr std::size_t first_full = 5;
            if (auto e = status::check_error(
                    (*m_io_buffer_shared).reset(), m_decoders[0].reset(), m_decoders[first_full].reset()))
            {
                std::println("{}", e->message());
            }
            for (auto& d : m_decoders)
            {
                if (auto e = status::check_error(d.reset_kv_cache())) { std::println("{}", e->message()); }
            }
        }

        auto transformer::eos_token() const -> std::size_t { return *m_config.eos_ids().begin(); }

    } // namespace gemma4_e4b_it
} // namespace model