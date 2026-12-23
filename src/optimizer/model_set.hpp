#pragma once

#include "model_size/model_size.hpp"
#include <string_view>
#include <unordered_map>

inline const std::unordered_map<std::string_view, optimizer::model_type> model_map = {
    // Qwen 2.5 / 1.5B family
    {                "Qwen/Qwen2.5-1.5B-Instruct",             optimizer::model_qwen25_1_5B },
    { "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",             optimizer::model_qwen25_1_5B },
    {           "Qwen/Qwen2.5-Math-1.5B-Instruct",             optimizer::model_qwen25_1_5B },
    {          "Qwen/Qwen2.5-Coder-1.5B-Instruct",             optimizer::model_qwen25_1_5B },

    {                  "Qwen/Qwen2.5-7B-Instruct",               optimizer::model_qwen25_7B },
    {   "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",               optimizer::model_qwen25_7B },
    {             "Qwen/Qwen2.5-Math-7B-Instruct",               optimizer::model_qwen25_7B },
    {            "Qwen/Qwen2.5-Coder-7B-Instruct",               optimizer::model_qwen25_7B },

    // Mistral
    {        "mistralai/Mistral-7B-Instruct-v0.1",              optimizer::model_mistral_7b },
    // Falcon
    {                "tiiuae/Falcon3-1B-Instruct",              optimizer::model_falcon3_1B },
    // Phi
    {        "microsoft/Phi-3-mini-128k-instruct", optimizer::model_phi3_mini_128k_instruct },
    {             "microsoft/Phi-4-mini-instruct",      optimizer::model_phi4_mini_instruct },
    // TinyLlama
    {        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",     optimizer::model_tinyllama_1_1B_chat },
    // Whisper
    {                      "openai/whisper-small",           optimizer::model_whisper_small },
    {                       "openai/whisper-tiny",            optimizer::model_whisper_tiny },
    {                       "openai/whisper-base",            optimizer::model_whisper_base },
    {                     "openai/whisper-medium",          optimizer::model_whisper_medium },
    {                   "openai/whisper-large-v2",        optimizer::model_whisper_large_v2 },
    {                   "openai/whisper-large-v3",        optimizer::model_whisper_large_v3 },
    {             "openai/whisper-large-v3-turbo",  optimizer::model_whisper_large_v3_turbo },
    // Gemma2-2b-it
    {                      "google/gemma-2-2b-it",            optimizer::model_gemma2_2b_it },
    {                      "google/gemma-3-1b-it",            optimizer::model_gemma3_1b_it },
    {                     "google/gemma-4-e4b-it",           optimizer::model_gemma4_e4b_it },
    // qwen3
    {                             "Qwen/Qwen3-8B",                optimizer::model_qwen3_8B },
    {                           "Qwen/Qwen3-1.7B",              optimizer::model_qwen3_1_7B },
    {                            "Qwen/Qwen3-14B",               optimizer::model_qwen3_14B },
    {                             "Qwen/Qwen3-4B",                optimizer::model_qwen3_4B },
    {                           "Qwen/Qwen3-0.6B",              optimizer::model_qwen3_0_6B },

    // vit_base
    {               "google/vit-base-patch16-224",    optimizer::model_vit_base_patch16_224 },

    {                      "google/gemma-3-1b-it",            optimizer::model_gemma3_1b_it },
    {                             "Qwen/Qwen3-4B",                optimizer::model_qwen3_4B },

    // bert_base
    {             "google-bert/bert-base-uncased",               optimizer::model_bert_base },

    // vit_large
    {              "google/vit-large-patch16-224",   optimizer::model_vit_large_patch16_224 },
    // Llama 3 family
    {          "meta-llama/Llama-3.1-8B-Instruct",             optimizer::model_Llama3_1_8B },
    {          "meta-llama/Llama-3.2-3B-Instruct",    optimizer::model_Llama3_2_3B_Instruct },
    {          "meta-llama/Llama-3.2-1B-Instruct",    optimizer::model_Llama3_2_1B_Instruct },
    {    "sentence-transformers/all-MiniLM-L6-v2",               optimizer::model_allMiniLM },

    // Flan T5
    {                      "google/flan-t5-large",           optimizer::model_flan_t5_large },
    {                       "google/flan-t5-base",            optimizer::model_flan_t5_base },
    {                        "google/flan-t5-xxl",             optimizer::model_flan_t5_xxl },
    {                      "google/flan-t5-small",           optimizer::model_flan_t5_small },
    {                         "google/flan-t5-xl",              optimizer::model_flan_t5_xl },
    // vit_huge
    {         "google/vit-huge-patch14-224-in21k",    optimizer::model_vit_huge_patch14_224 },
};
