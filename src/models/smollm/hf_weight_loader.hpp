#pragma once

#include "components/loader/common/safe_tensor_loader.hpp"
#include "components/loader/common/safetensor.hpp"
#include "core/error/error.hpp"
#include "core/matrices/basic/matrix.hpp"
#include "core/matrices/matrix_details.hpp"
#include "core/matrices/tiled/matrix.hpp"
#include "decoder_weight.hpp"
#include "hf_weights.hpp"

#include <cstddef>
#include <expected>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
namespace model {
    namespace smollm {

        static auto load_weights(
            const std::unordered_map<std::string, safe_tensor::tensor>& raw,
            model::smollm::hf_weights& model) -> std::expected<void, status::error>
        {
            {
                for (const auto& [name, tensor] : raw)
                {
                    if (name == "model.embed_tokens.weight")
                    {
                        auto emb = safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(tensor);
                        model.embedding = std::move(*emb);
                        continue;
                    }

                    if (name == "model.norm.weight")
                    {
                        auto mat10 = safe_tensor_loader::tensor_to_vector<__bf16>(tensor);
                        model.norm = std::move(mat10.value());
                        continue;
                    }

                    if (name.starts_with("model.layers."))
                    {
                        const auto dot = name.find('.', 13);
                        const int idx  = std::stoi(name.substr(13, dot - 13));
                        if (model.layers.size() <= static_cast<size_t>(idx))
                            model.layers.resize(idx + 1);
                        auto& block            = model.layers[idx];
                        const std::string rest = name.substr(dot + 1);

                        if (rest == "input_layernorm.weight")
                        {
                            auto ln        = safe_tensor_loader::tensor_to_vector<__bf16>(tensor);
                            block.input_ln = std::move(*ln);
                        }
                        else if (rest == "post_attention_layernorm.weight")
                        {
                            auto ln2 = safe_tensor_loader::tensor_to_vector<__bf16>(tensor);

                            block.post_attn_ln = std::move(ln2.value());
                        }
                        else if (rest == "self_attn.q_proj.weight")
                        {
                            auto q =
                                safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(tensor);
                            q->transpose();
                            block.self_attn.q = std::move(*q);
                        }
                        else if (rest == "self_attn.k_proj.weight")
                        {
                            auto k =
                                safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(tensor);
                            k->transpose();

                            block.self_attn.k = std::move(*k);
                        }
                        else if (rest == "self_attn.v_proj.weight")
                        {
                            auto v =
                                safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(tensor);
                            v->transpose();
                            block.self_attn.v = std::move(*v);
                        }
                        else if (rest == "self_attn.o_proj.weight")
                        {
                            auto o =
                                safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(tensor);
                            o->transpose();
                            block.self_attn.o = std::move(*o);
                        }
                        else if (rest == "mlp.down_proj.weight")
                        {
                            auto d =
                                safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(tensor);
                            d->transpose();
                            auto d1 = basic::matrix<__bf16, row_major>::construct_from(d.value());
                            block.mlp.down_proj = std::move(d1);
                        }
                        else if (rest == "mlp.gate_proj.weight")
                        {
                            auto g =
                                safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(tensor);
                            g->transpose();
                            auto g1 = basic::matrix<__bf16, row_major>::construct_from(g.value());
                            block.mlp.gate_proj = std::move(g1);
                        }
                        else if (rest == "mlp.up_proj.weight")
                        {
                            auto u =
                                safe_tensor_loader::tensor_to_matrix<__bf16, row_major>(tensor);
                            u->transpose();
                            auto u1 = basic::matrix<__bf16, row_major>::construct_from(u.value());
                            block.mlp.up_proj = std::move(u1);
                        }
                    }
                }
                return {};
            }
        }
    } // namespace smollm

} // namespace model