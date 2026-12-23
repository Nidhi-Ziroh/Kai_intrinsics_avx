#include "hf_weight_loader.hpp"

#include "components/loader/common/safe_tensor_loader.hpp"
#include "components/loader/common/safetensor.hpp"
#include "core/error/error.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "encoder_weights.hpp"
#include "hf_weights.hpp"
#include <cstddef>
#include <expected>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace model {
    namespace vit_base {
        auto hf_load_weights(
            const std::unordered_map<std::string, safe_tensor::tensor>& raw,
            model::vit_base::hf_weights& model,
            const std::size_t num_layers) -> std::expected<void, status::error>
        {
            {
                auto w = safe_tensor_loader::tensor_to_cnn_mat<__bf16, row_major>(
                    raw.at("vit.embeddings.patch_embeddings.projection.weight"));

                auto b = safe_tensor_loader::tensor_to_vector<__bf16>(
                    raw.at("vit.embeddings.patch_embeddings.projection.bias"));

                if (!w || !b)
                {
                    return status::error::construct(status::error_code::invalid_operation);
                }

                model.patch_proj_weight = std::move(*w);
                model.patch_proj_bias   = std::move(*b);
            }

            {
                auto pos = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at("vit.embeddings.position_embeddings"));

                if (!pos) { return pos.error().propagate(); }

                model.position_embeddings = std::move(*pos);
            }

            {
                auto cls = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at("vit.embeddings.cls_token"));

                if (!cls) { return cls.error().propagate(); }

                model.cls_token = std::move(*cls);
            }

            model.encoders.clear();
            model.encoders.resize(num_layers);

            std::expected<void, status::error> first_error{};

            for (std::size_t i = 0; i < num_layers; ++i)
            {
                if (!first_error.has_value()) { continue; }

                const auto p = "vit.encoder.layer." + std::to_string(i) + ".";

                auto ln_before_w = safe_tensor_loader::tensor_to_vector<__bf16>(
                    raw.at(p + "layernorm_before.weight"));

                auto ln_before_b = safe_tensor_loader::tensor_to_vector<__bf16>(
                    raw.at(p + "layernorm_before.bias"));

                auto ln_after_w = safe_tensor_loader::tensor_to_vector<__bf16>(
                    raw.at(p + "layernorm_after.weight"));

                auto ln_after_b = safe_tensor_loader::tensor_to_vector<__bf16>(
                    raw.at(p + "layernorm_after.bias"));

                if (!ln_before_w || !ln_before_b || !ln_after_w || !ln_after_b)
                {
                    first_error = std::unexpected(
                        status::error::construct(
                            status::error_code::invalid_operation,
                            "layernorm load failed"));
                    continue;
                }

                auto q = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "attention.attention.query.weight"));

                auto k = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "attention.attention.key.weight"));

                auto v = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "attention.attention.value.weight"));

                auto o = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "attention.output.dense.weight"));

                auto q_bias = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "attention.attention.query.bias"));

                auto k_bias = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "attention.attention.key.bias"));

                auto v_bias = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "attention.attention.value.bias"));

                auto o_bias = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "attention.output.dense.bias"));

                if (!q || !k || !v || !o || !q_bias || !k_bias || !v_bias || !o_bias)
                {
                    first_error = std::unexpected(
                        status::error::construct(
                            status::error_code::invalid_operation,
                            "attention load failed"));
                    continue;
                }

                q->transpose();
                k->transpose();
                v->transpose();
                o->transpose();

                auto attn = model::vit_base::attention_weights::construct(
                    std::move(*q),
                    std::move(*k),
                    std::move(*v),
                    std::move(*o),
                    std::move(*q_bias),
                    std::move(*k_bias),
                    std::move(*v_bias),
                    std::move(*o_bias));

                auto fc1 = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "intermediate.dense.weight"));

                auto fc2 = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "output.dense.weight"));

                auto fc1_bias = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "intermediate.dense.bias"));

                auto fc2_bias = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at(p + "output.dense.bias"));

                if (!fc1 || !fc2 || !fc1_bias || !fc2_bias)
                {
                    first_error = std::unexpected(
                        status::error::construct(
                            status::error_code::invalid_operation,
                            "mlp load failed"));
                    continue;
                }

                fc1->transpose();
                fc2->transpose();

                auto mlp = model::vit_base::mlp_weights{ std::move(*fc1),
                                                         std::move(*fc2),
                                                         std::move(*fc1_bias),
                                                         std::move(*fc2_bias) };

                auto block = model::vit_base::encoder_block_weights{
                    std::move(*ln_before_w), std::move(*ln_before_b), std::move(attn),
                    std::move(*ln_after_w),  std::move(*ln_after_b),  std::move(mlp)
                };

                model.encoders[i] = model::vit_base::encoder_weights{ std::move(block) };
            }

            if (!first_error) { return first_error; }

            {
                auto w =
                    safe_tensor_loader::tensor_to_vector<__bf16>(raw.at("vit.layernorm.weight"));

                auto b = safe_tensor_loader::tensor_to_vector<__bf16>(raw.at("vit.layernorm.bias"));

                if (!w || !b)
                {
                    return status::error::construct(status::error_code::invalid_operation);
                }

                model.final_ln_weight = std::move(*w);
                model.final_ln_bias   = std::move(*b);
            }

            {
                auto w = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(
                    raw.at("classifier.weight"));

                auto b = safe_tensor_loader::tensor_to_vector<__bf16>(raw.at("classifier.bias"));

                if (!w || !b)
                {
                    return status::error::construct(status::error_code::invalid_operation);
                }

                w->transpose();

                model.classifier_weight = std::move(*w);
                model.classifier_bias   = std::move(*b);
            }

            return {};
        }
    } // namespace vit_base
} // namespace model
