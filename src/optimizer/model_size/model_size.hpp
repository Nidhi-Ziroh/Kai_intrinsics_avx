#pragma once

#include "optimizer/model_size/allMiniLM.hpp"
#include "optimizer/model_size/bert_base.hpp"
#include "optimizer/model_size/falcon3_1b.hpp"
#include "optimizer/model_size/gemma2_2b_it.hpp"
#include "optimizer/model_size/model_Llama3_1_8B.hpp"
#include "optimizer/model_size/model_Llama3_2_1B_Instruct.hpp"
#include "optimizer/model_size/model_Llama3_2_3B_Instruct.hpp"
#include "optimizer/model_size/model_flan_t5_base.hpp"
#include "optimizer/model_size/model_flan_t5_large.hpp"
#include "optimizer/model_size/model_flan_t5_small.hpp"
#include "optimizer/model_size/model_flan_t5_xl.hpp"
#include "optimizer/model_size/model_flan_t5_xxl.hpp"
#include "optimizer/model_size/model_gemma3_1b_it.hpp"
#include "optimizer/model_size/model_gemma4_e4b_it.hpp"
#include "optimizer/model_size/model_mistral-7b.hpp"
#include "optimizer/model_size/model_phi3_mini_128k_instruct.hpp"
#include "optimizer/model_size/model_phi4_mini_instruct.hpp"
#include "optimizer/model_size/model_qwen3_0_6B.hpp"
#include "optimizer/model_size/model_qwen3_14B.hpp"
#include "optimizer/model_size/model_qwen3_1_7B.hpp"
#include "optimizer/model_size/model_qwen3_4B.hpp"
#include "optimizer/model_size/model_qwen3_8B.hpp"
#include "optimizer/model_size/model_qwen_25_1_5B.hpp"
#include "optimizer/model_size/model_qwen_25_1_7b.hpp"
#include "optimizer/model_size/model_tinyllama-chat_1.1b.hpp"
#include "optimizer/model_size/model_vit_base.hpp"
#include "optimizer/model_size/model_vit_huge.hpp"
#include "optimizer/model_size/model_vit_large.hpp"
#include "optimizer/model_size/model_whisper_base.hpp"
#include "optimizer/model_size/model_whisper_large_v2.hpp"
#include "optimizer/model_size/model_whisper_large_v3.hpp"
#include "optimizer/model_size/model_whisper_large_v3_turbo.hpp"
#include "optimizer/model_size/model_whisper_medium.hpp"
#include "optimizer/model_size/model_whisper_small.hpp"
#include "optimizer/model_size/model_whisper_tiny.hpp"

#include <cstddef>
namespace optimizer {
    enum model_type
    {
        model_qwen25_1_5B,
        model_qwen25_7B,
        model_smollm_135k,
        model_falcon3_1B,
        model_phi3_mini_128k_instruct,
        model_phi4_mini_instruct,
        model_mistral_7b,
        model_Llama3_1_8B,
        model_tinyllama_1_1B_chat,
        model_gemma2_2b_it,
        model_Llama3_2_1B_Instruct,
        model_whisper_small,
        model_whisper_tiny,
        model_whisper_base,
        model_whisper_medium,
        model_whisper_large_v2,
        model_whisper_large_v3,
        model_whisper_large_v3_turbo,
        model_vit_base_patch16_224,
        model_Llama3_2_3B_Instruct,
        model_flan_t5_large,
        model_gemma3_1b_it,
        model_gemma4_e4b_it,
        model_gemma4_e4b_it_full,
        model_qwen3_1_7B,
        model_qwen3_4B,
        model_bert_base,
        model_qwen3_8B,
        model_vit_large_patch16_224,
        model_qwen3_14B,
        model_qwen3_0_6B,
        model_allMiniLM,
        model_flan_t5_base,
        model_flan_t5_small,
        model_flan_t5_xl,
        model_flan_t5_xxl,
        model_vit_huge_patch14_224
    };

    struct model_smollm_135k
    {
        static constexpr std::size_t input_size = 128;
        static constexpr std::size_t vector_dim = 576;
        static constexpr std::size_t inner_dim  = 1536;
    };

    template <model_type M>
    struct model_params;

    template <>
    struct model_params<model_qwen25_1_5B> : model_qwen25_1_5B
    {
    };

    template <>
    struct model_params<model_qwen25_7B> : model_qwen25_7B
    {
    };
    template <>
    struct model_params<model_smollm_135k> : model_smollm_135k
    {
    };

    template <>
    struct model_params<model_falcon3_1B> : model_falcon3_1B
    {
    };

    template <>
    struct model_params<model_phi3_mini_128k_instruct> : model_phi3_mini_128k_instruct
    {
    };

    template <>
    struct model_params<model_phi4_mini_instruct> : model_phi4_mini_instruct
    {
    };
    template <>
    struct model_params<model_Llama3_1_8B> : model_Llama3_1_8B
    {
    };
    template <>
    struct model_params<model_tinyllama_1_1B_chat> : model_tinyllama_1_1B_chat
    {
    };

    template <>
    struct model_params<model_mistral_7b> : model_mistral_7b
    {
    };

    template <>
    struct model_params<model_gemma2_2b_it> : model_gemma2_2b_it
    {
    };

    template <>
    struct model_params<model_Llama3_2_1B_Instruct> : model_Llama3_2_1B_Instruct
    {
    };

    template <>
    struct model_params<model_whisper_small> : model_whisper_small
    {
    };

    template <>
    struct model_params<model_whisper_tiny> : model_whisper_tiny
    {
    };

    template <>
    struct model_params<model_whisper_base> : model_whisper_base
    {
    };

    template <>
    struct model_params<model_whisper_medium> : model_whisper_medium
    {
    };

    template <>
    struct model_params<model_whisper_large_v2> : model_whisper_large_v2
    {
    };

    template <>
    struct model_params<model_whisper_large_v3> : model_whisper_large_v3
    {
    };

    template <>
    struct model_params<model_whisper_large_v3_turbo> : model_whisper_large_v3_turbo
    {
    };

    template <>
    struct model_params<model_Llama3_2_3B_Instruct> : model_Llama3_2_3B_Instruct
    {
    };

    template <>
    struct model_params<model_flan_t5_large> : model_flan_t5_large
    {
    };

    template <>
    struct model_params<model_qwen3_1_7B> : model_qwen3_1_7B
    {
    };

    template <>
    struct model_params<model_gemma3_1b_it> : model_gemma3_1b_it
    {
    };

    template <>
    struct model_params<model_gemma4_e4b_it> : model_gemma4_e4b_it
    {
    };

    template <>
    struct model_params<model_gemma4_e4b_it_full> : model_gemma4_e4b_it_full
    {
    };

    template <>
    struct model_params<model_qwen3_4B> : model_qwen3_4B
    {
    };

    template <>
    struct model_params<model_vit_base_patch16_224> : model_vit_base_patch16_224
    {
    };

    template <>
    struct model_params<model_qwen3_8B> : model_qwen3_8B
    {
    };

    template <>
    struct model_params<model_vit_large_patch16_224> : model_vit_large_patch16_224
    {
    };

    template <>
    struct model_params<model_qwen3_14B> : model_qwen3_14B
    {
    };

    template <>
    struct model_params<model_qwen3_0_6B> : model_qwen3_0_6B
    {
    };

    template <>
    struct model_params<optimizer::model_bert_base> : model_bert_base
    {
    };

    template <>
    struct model_params<optimizer::model_allMiniLM> : model_allMiniLM
    {
    };

    template <>
    struct model_params<optimizer::model_flan_t5_small> : model_flan_t5_small
    {
    };

    template <>
    struct model_params<optimizer::model_flan_t5_xl> : model_flan_t5_xl
    {
    };

    template <>
    struct model_params<optimizer::model_flan_t5_xxl> : model_flan_t5_xxl
    {
    };

    template <>
    struct model_params<optimizer::model_flan_t5_base> : model_flan_t5_base
    {
    };

    template <>
    struct model_params<model_vit_huge_patch14_224> : model_vit_huge_patch14_224
    {
    };
} // namespace optimizer