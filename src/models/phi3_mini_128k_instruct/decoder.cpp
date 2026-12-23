#include "decoder.hpp"

#include "components/attention/gqa/gqa_softmax_act.hpp"
#include "components/attention/gqa/kv_cache.hpp"
#include "components/attention/gqa/weights.hpp"
#include "components/config/batch.hpp"
#include "components/config/model_config.hpp"
#include "components/ffn/swiglu/ffn_swiglu.hpp"
#include "components/ffn/swiglu/weights.hpp"
#include "components/rms/rms_norm.hpp"
#include "components/rope/rope_config.hpp"
#include "components/shared_storage/buffer.hpp"
#include "core/error/error.hpp"
#include "core/error/error_utils.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/matrix_utils.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "decoder_weights.hpp"
#include <expected>
#include <memory>
#include <utility>

namespace model {
    namespace phi3_mini_128k_instruct {
        auto decoder::construct(
            const configs::model_config& model_config,
            std::shared_ptr<buffer::io_buffer> io_buffer,
            std::shared_ptr<buffer::gqa_buffer> gqa_buffer,
            std::shared_ptr<buffer::ffn_buffer> ffn_storage,
            phi3_mini_128k_instruct::block_layer_weights& wts)
            -> std::expected<decoder, status::error>
        {
            auto rms = component::rms_norm::construct(model_config, wts.input_layernorm);

            auto wq     = std::move(wts.attention_wts.q_wts);
            auto wk     = std::move(wts.attention_wts.k_wts);
            auto wv     = std::move(wts.attention_wts.v_wts);
            auto wo     = std::move(wts.attention_wts.wo);
            auto q_bias = *basic::matrix<__bf16, row_major>::construct(wq.rows(), wq.cols());
            auto k_bias = *basic::matrix<__bf16, row_major>::construct(wk.rows(), wk.cols());
            auto v_bias = *basic::matrix<__bf16, row_major>::construct(wv.rows(), wv.cols());

            auto mha_storage = weights::gqa_weights::construct(
                model_config,
                wq,
                wk,
                wv,
                q_bias,
                k_bias,
                v_bias,
                wo);

            if (!mha_storage) { return mha_storage.error().propagate(); }
            auto mha_unique_storage =
                std::make_unique<weights::gqa_weights>(std::move(mha_storage.value()));

            auto kv_cache     = component::kv_cache::construct(model_config);
            auto kv_cache_ptr = std::make_unique<component::kv_cache>(std::move(*kv_cache));

            configs::rope_config phi3_rope_config;
            phi3_rope_config.base                             = 10000;
            phi3_rope_config.original_max_position_embeddings = 4096;
            phi3_rope_config.max_position_embeddings          = 131072;
            phi3_rope_config.rope_type                        = ropetype::phi3_longrope;
            phi3_rope_config.long_factor                      = {
                1.0700000524520874F, 1.1200000047683716F, 1.149999976158142F,
                1.4199999570846558F, 1.5699999332427979F, 1.7999999523162842F,
                2.129999876022339F,  2.129999876022339F,  3.009999990463257F,
                5.910000324249268F,  6.950000286102295F,  9.070000648498535F,
                9.930000305175781F,  10.710000038146973F, 11.130000114440918F,
                14.609999656677246F, 15.409998893737793F, 19.809999465942383F,
                37.279998779296875F, 38.279998779296875F, 38.599998474121094F,
                40.12000274658203F,  46.20000457763672F,  50.940006256103516F,
                53.66000747680664F,  54.9373893737793F,   56.89738845825195F,
                57.28738784790039F,  59.98738479614258F,  60.86738586425781F,
                60.887386322021484F, 61.71739196777344F,  62.91739273071289F,
                62.957393646240234F, 63.41739273071289F,  63.8173942565918F,
                63.83739471435547F,  63.897396087646484F, 63.93739700317383F,
                64.06739807128906F,  64.11434936523438F,  64.12435150146484F,
                64.15435028076172F,  64.19435119628906F,  64.24435424804688F,
                64.57435607910156F,  64.69000244140625F,  64.76000213623047F
            };
            phi3_rope_config.short_factor = {
                1.1000000000000000F, 1.1000000000000000F, 1.1000000000000000F,
                1.3000000000000003F, 1.3500000000000003F, 1.3500000000000003F,
                1.4000000000000004F, 1.5500000000000005F, 2.0000000000000010F,
                2.0000000000000010F, 2.000000000000001F,  2.000000000000001F,
                2.000000000000001F,  2.000000000000001F,  2.000000000000001F,
                2.000000000000001F,  2.000000000000001F,  2.000000000000001F,
                2.000000000000001F,  2.000000000000001F,  2.000000000000001F,
                2.000000000000001F,  2.000000000000001F,  2.000000000000001F,
                2.000000000000001F,  2.0500000000000007F, 2.0500000000000007F,
                2.0500000000000007F, 2.0500000000000007F, 2.0500000000000007F,
                2.0500000000000007F, 2.1000000000000005F, 2.1000000000000005F,
                2.1500000000000004F, 2.2500000000000000F, 2.2500000000000000F,
                2.2500000000000000F, 2.2500000000000000F, 2.2500000000000000F,
                2.3999999999999995F, 2.4499999999999993F, 2.499999999999999F,
                2.6999999999999984F, 2.6999999999999984F, 2.7499999999999982F,
                2.799999999999998F,  2.8999999999999977F, 3.049999999999997F
            };

            auto mha = component::gqa_softmax::construct(
                model_config,
                phi3_rope_config,
                std::move(gqa_buffer),
                mha_unique_storage,
                kv_cache_ptr);

            auto post_rms =
                component::rms_norm::construct(model_config, wts.post_attention_layernorm);

            auto ffn_weight = weights::ffn_weights::construct(
                wts.linear_wts.w1,
                wts.linear_wts.w2,
                wts.linear_wts.w3);
            auto ffn_weight_ptr =
                std::make_unique<weights::ffn_weights>(std::move(*ffn_weight));
            auto ffn = component::ffn_swiglu::construct(
                model_config,
                std::move(ffn_storage),
                ffn_weight_ptr);

            return decoder{ std::move(rms),
                            std::move(mha),
                            std::move(io_buffer),
                            std::move(post_rms),
                            std::move(ffn) };
        }

        auto decoder::forward_parallel(configs::batch_config& batch) noexcept
            -> std::expected<void, status::error>
        {
            m_rms_norm.forward_parallel(m_io_buffer->buffer2, m_io_buffer->buffer1, batch);

            auto mha_result_state =
                m_mha.forward_parallel(m_io_buffer->buffer2, m_io_buffer->buffer2, batch);
            if (!mha_result_state) { return mha_result_state; }

            auto acc_result = accumulate(m_io_buffer->buffer2, m_io_buffer->buffer1);
            if (!acc_result) { return acc_result.error().propagate(); }

            m_post_atten_rms_norm.forward_parallel(
                m_io_buffer->buffer1,
                m_io_buffer->buffer2,
                batch);

            auto ffn_result_state = m_ffn.forward_batch_deprecated(
                m_io_buffer->buffer1,
                m_io_buffer->buffer1,
                batch);
            if (!ffn_result_state) { return ffn_result_state; }

            auto final_acc_result = accumulate(m_io_buffer->buffer1, m_io_buffer->buffer2);
            if (!final_acc_result) { return final_acc_result; }

            return {};
        }

        auto decoder::forward_next(configs::batch_config& batch) noexcept
            -> std::expected<void, status::error>
        {
            m_rms_norm.forward_next_parallel(m_io_buffer->buffer2[0], m_io_buffer->buffer1[0]);

            auto gqa_result =
                m_mha.forward_next_parallel(m_io_buffer->buffer2, m_io_buffer->buffer2, batch);
            if (!gqa_result) { return gqa_result.error().propagate(); }

            auto acc_result = accumulate(m_io_buffer->buffer2, m_io_buffer->buffer1);
            if (!acc_result) { return acc_result.error().propagate(); }

            m_post_atten_rms_norm.forward_next_parallel(
                m_io_buffer->buffer1[0],
                m_io_buffer->buffer2[0]);

            auto ffn_result = m_ffn.forward_next(m_io_buffer->buffer1, m_io_buffer->buffer1);
            if (!ffn_result) { return ffn_result.error().propagate(); }

            auto final_acc_result = accumulate(m_io_buffer->buffer1, m_io_buffer->buffer2);
            if (!final_acc_result) { return final_acc_result.error().propagate(); }

            return {};
        }

        auto decoder::forward_next_opt1(configs::batch_config& batch) noexcept
            -> std::expected<void, status::error>
        {
            m_rms_norm.forward_next_parallel(m_io_buffer->buffer2[0], m_io_buffer->buffer1[0]);

            auto gqa_result =
                m_mha.forward_next_parallel(m_io_buffer->buffer2, m_io_buffer->buffer2, batch);
            if (!gqa_result) { return gqa_result.error().propagate(); }

            auto acc_result = accumulate(m_io_buffer->buffer2, m_io_buffer->buffer1);
            if (!acc_result) { return acc_result.error().propagate(); }

            m_post_atten_rms_norm.forward_next_parallel(
                m_io_buffer->buffer1[0],
                m_io_buffer->buffer2[0]);

            auto ffn_result =
                m_ffn.forward_next_optimized(m_io_buffer->buffer1, m_io_buffer->buffer1);
            if (!ffn_result) { return ffn_result.error().propagate(); }

            auto final_acc_result = accumulate(m_io_buffer->buffer1, m_io_buffer->buffer2);
            if (!final_acc_result) { return final_acc_result.error().propagate(); }

            return {};
        }

        auto decoder::resize_for_next_token_generation() -> std::expected<void, status::error>
        {
            if (auto first_error = status::check_error(
                    m_mha.resize_for_next_token_generation(),
                    m_ffn.resize_for_next_token_generation()))
            {
                return first_error->propagate();
            }
            return {};
        }

        auto decoder::reset() -> std::expected<void, status::error>
        {
            if (auto first_error = status::check_error(m_mha.reset(), m_ffn.reset()))
            {
                return first_error->propagate();
            }
            return {};
        }

        auto decoder::reset_kv_cache() -> std::expected<void, status::error>
        {
            if (auto first_error = status::check_error(m_mha.reset_kv_cache()))
            {
                return first_error->propagate();
            }
            return {};
        }
    } // namespace phi3_mini_128k_instruct
} // namespace model
