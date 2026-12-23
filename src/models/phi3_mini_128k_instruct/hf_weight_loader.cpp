#include "hf_weight_loader.hpp"

#include "components/loader/common/safe_tensor_loader.hpp"
#include "components/loader/common/safetensor.hpp"
#include "core/error/error.hpp"
#include "core/matrices/matrix_details.hpp"
#include "hf_weights.hpp"
#include <cstddef>
#include <expected>
#include <string>
#include <unordered_map>
#include <utility>

namespace model {
    namespace phi3_mini_128k_instruct {
        auto load_hf_weights(
            const std::unordered_map<std::string, safe_tensor::tensor>& raw,
            model::phi3_mini_128k_instruct::hf_weights& model) -> std::expected<void, status::error>
        {
            for (const auto& [name, tensor] : raw)
            {
                if (name == "model.embed_tokens.weight")
                {
                    auto token_embed =
                        safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(tensor);
                    if (!token_embed) { return token_embed.error().propagate(); }
                    model.token_embedding = std::move(token_embed.value());
                }
                else if (name == "model.norm.weight")
                {
                    auto final_layernorm = safe_tensor_loader::tensor_to_vector<__bf16>(tensor);
                    if (!final_layernorm) { return final_layernorm.error().propagate(); }
                    model::phi3_mini_128k_instruct::norm& final_layernorm_obj =
                        model.final_layernorm;
                    final_layernorm_obj.weight = std::move(final_layernorm.value());
                }
                else if (name == "lm_head.weight")
                {
                    auto lm_head_weight =
                        safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(tensor);
                    if (!lm_head_weight) { return lm_head_weight.error().propagate(); }
                    lm_head_weight->transpose();
                    model.lm_head = std::move(lm_head_weight.value());
                }
                else if (name.starts_with("model.layers."))
                {
                    const std::size_t next_dot = name.find('.', 13);
                    const std::size_t block_idx =
                        static_cast<std::size_t>(std::stoi(name.substr(13, next_dot - 13)));
                    model::phi3_mini_128k_instruct::layer_weight& block = model.blocks[block_idx];
                    const std::string rest                              = name.substr(next_dot + 1);

                    if (rest == "input_layernorm.weight")
                    {
                        auto in_ln_wt = safe_tensor_loader::tensor_to_vector<__bf16>(tensor);
                        if (!in_ln_wt) { return in_ln_wt.error().propagate(); }
                        model::phi3_mini_128k_instruct::norm& in_ln_wt_obj = block.input_layernorm;
                        in_ln_wt_obj.weight = std::move(in_ln_wt.value());
                    }
                    else if (rest == "post_attention_layernorm.weight")
                    {
                        auto pt_att_ln_wt = safe_tensor_loader::tensor_to_vector<__bf16>(tensor);
                        if (!pt_att_ln_wt) { return pt_att_ln_wt.error().propagate(); }
                        model::phi3_mini_128k_instruct::norm& pt_att_ln_wt_obj =
                            block.post_attn_layernorm;
                        pt_att_ln_wt_obj.weight = std::move(pt_att_ln_wt.value());
                    }
                    else if (rest == "mlp.down_proj.weight")
                    {
                        auto mlp_dn_wt =
                            safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(tensor);
                        if (!mlp_dn_wt) { return mlp_dn_wt.error().propagate(); }
                        model::phi3_mini_128k_instruct::mlp& mlp_dn_wt_obj = block.mlp_weights;
                        mlp_dn_wt_obj.down_proj_weight = std::move(mlp_dn_wt.value());
                    }
                    else if (rest == "mlp.gate_up_proj.weight")
                    {
                        auto mlp_gt_up_wt =
                            safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(tensor);
                        if (!mlp_gt_up_wt) { return mlp_gt_up_wt.error().propagate(); }
                        model::phi3_mini_128k_instruct::mlp& mlp_gt_up_wt_obj = block.mlp_weights;
                        mlp_gt_up_wt_obj.gate_up_proj_weight = std::move(mlp_gt_up_wt.value());
                    }
                    else if (rest == "self_attn.qkv_proj.weight")
                    {
                        auto sa_qkv_wt =
                            safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(tensor);
                        if (!sa_qkv_wt) { return sa_qkv_wt.error().propagate(); }
                        model::phi3_mini_128k_instruct::attention_wt& sa_qkv_wt_obj = block.attn;
                        sa_qkv_wt_obj.qkv_proj_weight = std::move(sa_qkv_wt.value());
                    }
                    else if (rest == "self_attn.o_proj.weight")
                    {
                        auto sa_o_wt =
                            safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(tensor);
                        if (!sa_o_wt) { return sa_o_wt.error().propagate(); }
                        model::phi3_mini_128k_instruct::attention_wt& sa_o_wt_obj = block.attn;
                        sa_o_wt_obj.o_proj_weight = std::move(sa_o_wt.value());
                    }
                }
            }

            return {};
        }
    } // namespace phi3_mini_128k_instruct
} // namespace model
