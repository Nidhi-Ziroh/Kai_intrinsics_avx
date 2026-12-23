#include "decoder.hpp"

#include "components/attention/gqa_qwen3/kv_cache.hpp"
#include "components/attention/gqa_gemma4/gqa_gemma4.hpp"
#include "components/attention/gqa_gemma4/weights.hpp"
#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/ffn/gated_gelu/ffn_gated_gelu.hpp"
#include "components/ffn/swiglu/weights.hpp"
#include "components/rms/rms_norm.hpp"
#include "components/rope/rope_config.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/kernel/elementwise.hpp"
#include "core/utils/utils.hpp"
#include "decoder_weights.hpp"
#include "layout.hpp"
#include "npy_dump.hpp"
#include "optimizer/model_planner.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <expected>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace model {
    namespace gemma4_e4b_it {
        namespace {
            inline auto bf16r(float v) -> float { return static_cast<float>(static_cast<__bf16>(v)); }

            // gelu_pytorch_tanh
            inline auto gelu_tanh(float x) -> float
            {
                constexpr float k = 0.7978845608028654F; // sqrt(2/pi)
                return 0.5F * x * (1.0F + std::tanh(k * (x + 0.044715F * x * x * x)));
            }

            // ---- debug: dump sub-steps of one layer (KAI_DUMP_DIR set; layer from KAI_DUMP_LAYER, default 0)
            auto dump_layer_index() -> std::size_t
            {
                const char* v = std::getenv("KAI_DUMP_LAYER");
                return v ? static_cast<std::size_t>(std::strtoul(v, nullptr, 10)) : 0;
            }

            void dump_step(
                std::size_t layer,
                const char* step,
                const std::vector<tiled::row_row_major_numa_bf16>& buf,
                std::size_t num_tokens)
            {
                if (!debug_dump::enabled() || layer != dump_layer_index()) { return; }

                const std::size_t parts = model_planner::partition::input_x_parts;
                const std::size_t M     = model_planner::partition::core_tiling::sz_x_row_M;
                const std::size_t first =
                    parts > 1 ? std::min(num_tokens, M * ceil_divide(ceil_divide(num_tokens, parts), M))
                              : num_tokens;
                constexpr std::size_t H = layout::hidden;

                std::vector<__bf16> out(num_tokens * H);
                std::size_t t = 0;
                for (std::size_t p = 0; p < parts && t < num_tokens; ++p)
                {
                    const std::size_t count = std::min(first, num_tokens - p * first);
                    for (std::size_t r = 0; r < count; ++r, ++t)
                    {
                        for (std::size_t j = 0; j < H; ++j) { out[t * H + j] = buf[p][r, j]; }
                    }
                }
                char name[96];
                std::snprintf(name, sizeof(name), "layer_%02zu.%s", layer, step);
                debug_dump::dump(name, out, { num_tokens, H });
            }
        } // namespace

        auto decoder::construct(
            const configs::model_config& layer_config,
            std::size_t layer_index,
            std::shared_ptr<buffer::io_buffer> io_buffer,
            std::shared_ptr<buffer::gqa_buffer> gqa_buffer,
            std::shared_ptr<buffer::ffn_buffer> ffn_buffer,
            model::gemma4_e4b_it::decoder_weights& weights,
            std::shared_ptr<qk_norm::component::kv_cache> shared_kv) noexcept -> decoder
        {
            const bool full = layout::kind_of(layer_index) == layout::attn_kind::full;

            auto rms_block =
                component::rms_norm::construct(layer_config, std::move(weights.layer_wts.input_rmsnorm));

            configs::rope_config rope;
            rope.base = full ? layout::full_rope_theta : layout::sliding_rope_theta;
            if (full)
            {
                rope.rope_type                  = ropetype::proportional;
                rope.proportional_rotary_factor = 0.25F;
            }
            else
            {
                rope.rope_type = ropetype::default_type;
            }

            auto& a = weights.layer_wts.attn;
            auto gqa_weights = weights::gqa_weights_gemma4::construct(
                layer_config,
                a.q,
                a.k ? &*a.k : nullptr,
                a.v ? &*a.v : nullptr,
                a.q_norm,
                a.k_norm ? &*a.k_norm : nullptr,
                a.o);
            auto gqa_weights_ptr = std::make_unique<weights::gqa_weights_gemma4>(std::move(*gqa_weights));

            const bool computes_kv = (shared_kv == nullptr);
            std::shared_ptr<qk_norm::component::kv_cache> kv = std::move(shared_kv);
            if (computes_kv)
            {
                auto own = qk_norm::component::kv_cache::construct(layer_config);
                kv       = std::make_shared<qk_norm::component::kv_cache>(std::move(*own));
            }

            auto gqa_block = component::gqa_gemma4::construct(
                layer_config,
                rope,
                std::move(gqa_buffer),
                gqa_weights_ptr,
                std::move(kv),
                computes_kv,
                full ? std::nullopt : std::optional<std::size_t>{ layout::sliding_window });
            gqa_block.set_layer_index(layer_index);

            auto pre_ffn_block =
                component::rms_norm::construct(layer_config, std::move(weights.layer_wts.pre_ffn_rmsnorm));

            auto ffn_weights = weights::ffn_weights::construct(
                weights.layer_wts.mlp.gate,
                weights.layer_wts.mlp.up,
                weights.layer_wts.mlp.down);
            auto ffn_weights_ptr = std::make_unique<weights::ffn_weights>(std::move(*ffn_weights));
            auto ffn_block = component::ffn_gated_gelu::construct(layer_config, std::move(ffn_buffer), ffn_weights_ptr);

            auto post_ffn_block =
                component::rms_norm::construct(layer_config, std::move(weights.layer_wts.post_ffn_rmsnorm));
            auto post_rms_block =
                component::rms_norm::construct(layer_config, std::move(weights.layer_wts.post_attn_rmsnorm));

            return decoder(
                layer_config.clone(),
                layer_index,
                std::move(rms_block),
                std::move(post_rms_block),
                std::move(pre_ffn_block),
                std::move(post_ffn_block),
                std::move(gqa_block),
                std::move(ffn_block),
                std::move(weights.layer_wts.ple),
                weights.layer_wts.layer_scalar,
                std::move(io_buffer));
        }

        // ---------------------------------------------------------------- PLE block
        // Correctness-first: plain loops, bf16 rounding at the same points as HF.
        //   g = gelu_tanh(x @ Wgate) * ple_i          [256]
        //   p = g @ Wproj                             [2560]
        //   x = (x + RMSNorm(p) * w) * layer_scalar
        void decoder::ple_and_scale_row(
            tiled::row_row_major_numa_bf16& x,
            std::size_t row,
            const __bf16* ple_slice) const noexcept
        {
            constexpr std::size_t H = layout::hidden;
            constexpr std::size_t P = layout::ple_dim;

            std::vector<float> xin(H);
            for (std::size_t j = 0; j < H; ++j) { xin[j] = static_cast<float>(x[row, j]); }

            // gate: [2560] @ [2560, 256]
            std::vector<float> acc_g(P, 0.0F);
            for (std::size_t k = 0; k < H; ++k)
            {
                const float xk = xin[k];
                for (std::size_t n = 0; n < P; ++n)
                {
                    acc_g[n] += xk * static_cast<float>(m_ple.input_gate[k, n]);
                }
            }
            std::vector<float> g(P);
            for (std::size_t n = 0; n < P; ++n)
            {
                const float gate = bf16r(acc_g[n]);
                const float act  = bf16r(gelu_tanh(gate));
                g[n]             = bf16r(act * static_cast<float>(ple_slice[n]));
            }

            // projection: [256] @ [256, 2560]
            std::vector<float> acc_p(H, 0.0F);
            for (std::size_t n = 0; n < P; ++n)
            {
                const float gn = g[n];
                for (std::size_t j = 0; j < H; ++j)
                {
                    acc_p[j] += gn * static_cast<float>(m_ple.projection[n, j]);
                }
            }

            float ms = 0.0F;
            for (std::size_t j = 0; j < H; ++j)
            {
                acc_p[j] = bf16r(acc_p[j]);
                ms += acc_p[j] * acc_p[j];
            }
            const float inv_rms = 1.0F / std::sqrt(ms / static_cast<float>(H) + m_model_config.rms_norm_eps());

            for (std::size_t j = 0; j < H; ++j)
            {
                const float y = bf16r(acc_p[j] * inv_rms * static_cast<float>(m_ple.post_norm[j]));
                const float h = bf16r(xin[j] + y);
                x[row, j]     = static_cast<__bf16>(h * m_layer_scalar);
            }
        }

        void decoder::ple_and_scale_prefill(std::size_t num_tokens, const std::vector<__bf16>& ple_inputs) noexcept
        {
            // Same row split as gqa_gemma4::forward_parallel.
            const std::size_t parts = model_planner::partition::input_x_parts;
            const std::size_t M     = model_planner::partition::core_tiling::sz_x_row_M;
            const std::size_t first =
                parts > 1 ? std::min(num_tokens, M * ceil_divide(ceil_divide(num_tokens, parts), M)) : num_tokens;

            struct row_ref
            {
                std::size_t part;
                std::size_t row;
                std::size_t token;
            };
            std::vector<row_ref> rows;
            for (std::size_t p = 0; p < parts; ++p)
            {
                const std::size_t begin = p * first;
                if (begin >= num_tokens) { break; }
                const std::size_t count = std::min(first, num_tokens - begin);
                for (std::size_t r = 0; r < count; ++r) { rows.push_back({ p, r, begin + r }); }
            }

            constexpr std::size_t N = layout::num_layers * layout::ple_dim;
            const std::size_t slice = m_layer_index * layout::ple_dim;

#pragma omp parallel for schedule(dynamic)
            for (std::size_t i = 0; i < rows.size(); ++i)
            {
                const auto& r = rows[i];
                ple_and_scale_row(
                    m_io_buffer_shared->buffer1[r.part],
                    r.row,
                    ple_inputs.data() + r.token * N + slice);
            }
        }

        // ---------------------------------------------------------------- forward
        auto decoder::forward_parallel(configs::batch_config& batch, const std::vector<__bf16>& ple_inputs) noexcept
            -> std::expected<void, status::error>
        {
            const std::size_t S = batch.prompt_at(0).input_size();
            auto& b1            = m_io_buffer_shared->buffer1;
            auto& b2            = m_io_buffer_shared->buffer2;

            m_initial_norm.forward_parallel(b2, b1, batch);
            dump_step(m_layer_index, "input_layernorm", b2, S);

            auto attn = m_attention.forward_parallel(b2, b2, batch);
            if (!attn) { return std::unexpected(attn.error()); }
            dump_step(m_layer_index, "self_attn", b2, S);

            m_post_attn_norm.forward_parallel(b2, b2, batch);
            dump_step(m_layer_index, "post_attention_layernorm", b2, S);
            accumulate(b1, b2);
            dump_step(m_layer_index, "residual_after_attn", b1, S); 

            m_pre_ffn_norm.forward_parallel(b2, b1, batch);
            dump_step(m_layer_index, "pre_feedforward_layernorm", b2, S);

            auto ffn = m_ffn.forward_parallel(b2, b2, batch);
            if (!ffn) { return std::unexpected(ffn.error()); }
            dump_step(m_layer_index, "mlp", b2, S);

            m_post_ffn_norm.forward_parallel(b2, b2, batch);
            dump_step(m_layer_index, "post_feedforward_layernorm", b2, S);
            accumulate(b1, b2);
            dump_step(m_layer_index, "residual_after_ffn", b1, S); // not in HF dump

            // GEMMA4: PLE block + layer_scalar
            ple_and_scale_prefill(batch.prompt_at(0).input_size(), ple_inputs);
            return {};
        }

        auto decoder::forward_next(configs::batch_config& batch, const std::vector<__bf16>& ple_inputs) noexcept
            -> std::expected<void, status::error>
        {
            m_initial_norm.forward_next_parallel(m_io_buffer_shared->buffer2[0], m_io_buffer_shared->buffer1[0]);
            auto attn =
                m_attention.forward_next_parallel(m_io_buffer_shared->buffer2, m_io_buffer_shared->buffer2, batch);
            if (!attn) { return std::unexpected(attn.error()); }

            m_post_attn_norm.forward_next_parallel(m_io_buffer_shared->buffer2[0], m_io_buffer_shared->buffer2[0]);
            kernel::accumulate(m_io_buffer_shared->buffer1[0].data(), m_io_buffer_shared->buffer2[0].data());

            m_pre_ffn_norm.forward_next_parallel(m_io_buffer_shared->buffer2[0], m_io_buffer_shared->buffer1[0]);
            auto ffn = m_ffn.forward_next_parallel(m_io_buffer_shared->buffer2, m_io_buffer_shared->buffer2);
            if (!ffn) { return std::unexpected(ffn.error()); }

            m_post_ffn_norm.forward_next_parallel(m_io_buffer_shared->buffer2[0], m_io_buffer_shared->buffer2[0]);
            kernel::accumulate(m_io_buffer_shared->buffer1[0].data(), m_io_buffer_shared->buffer2[0].data());

            // GEMMA4: PLE block + layer_scalar on the single decode row
            ple_and_scale_row(
                m_io_buffer_shared->buffer1[0],
                0,
                ple_inputs.data() + m_layer_index * layout::ple_dim);
            return {};
        }

        auto decoder::forward_next_opt1(configs::batch_config& batch, const std::vector<__bf16>& ple_inputs) noexcept
            -> std::expected<void, status::error>
        {
            m_initial_norm.forward_next_parallel(m_io_buffer_shared->buffer2[0], m_io_buffer_shared->buffer1[0]);
            auto attn =
                m_attention.forward_next_parallel(m_io_buffer_shared->buffer2, m_io_buffer_shared->buffer2, batch);
            if (!attn) { return std::unexpected(attn.error()); }

            m_post_attn_norm.forward_next_parallel(m_io_buffer_shared->buffer2[0], m_io_buffer_shared->buffer2[0]);
            kernel::accumulate(m_io_buffer_shared->buffer1[0].data(), m_io_buffer_shared->buffer2[0].data());

            m_pre_ffn_norm.forward_next_parallel(m_io_buffer_shared->buffer2[0], m_io_buffer_shared->buffer1[0]);
            auto ffn = m_ffn.forward_next_parallel_optimized(m_io_buffer_shared->buffer2, m_io_buffer_shared->buffer2);
            if (!ffn) { return std::unexpected(ffn.error()); }

            m_post_ffn_norm.forward_next_parallel(m_io_buffer_shared->buffer2[0], m_io_buffer_shared->buffer2[0]);
            kernel::accumulate(m_io_buffer_shared->buffer1[0].data(), m_io_buffer_shared->buffer2[0].data());

            ple_and_scale_row(
                m_io_buffer_shared->buffer1[0],
                0,
                ple_inputs.data() + m_layer_index * layout::ple_dim);
            return {};
        }

        auto decoder::resize_for_next_token_generation() -> std::expected<void, status::error>
        {
            auto r = m_attention.resize_for_next_token_generation();
            if (!r) { return std::unexpected(r.error()); }
            auto f = m_ffn.resize_for_next_token_generation();
            if (!f) { return std::unexpected(f.error()); }
            return {};
        }

        auto decoder::reset() -> std::expected<void, status::error>
        {
            auto r = m_attention.reset();
            if (!r) { return std::unexpected(r.error()); }
            auto f = m_ffn.reset();
            if (!f) { return std::unexpected(f.error()); }
            return {};
        }

        auto decoder::reset_kv_cache() -> std::expected<void, status::error> { return m_attention.reset_kv_cache(); }

    } // namespace gemma4_e4b_it
} // namespace model