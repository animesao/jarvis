#include "jarvis/model/qwen3_transformer.h"
#include "jarvis/tensor/ops.h"
#include "jarvis/tensor/tensor.h"

#include "transformer_fixture_helpers.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#ifndef JARVIS_QWEN3_TRANSFORMER_GOLDEN_FILE
#error "JARVIS_QWEN3_TRANSFORMER_GOLDEN_FILE must point to the checked-in reference fixture"
#endif

namespace {

using jarvis::tensor::DataType;
using jarvis::tensor::Tensor;
using jarvis::model::Qwen3AttentionMask;
using jarvis::model::Qwen3RotaryEmbeddings;
using namespace jarvis::tensor::ops;

int failures = 0;
double reference_absolute_tolerance = 2e-5;
double reference_relative_tolerance = 2e-5;

#define CHECK(condition)                                                            \
    do {                                                                            \
        if (!(condition)) {                                                         \
            std::cerr << __FILE__ << ':' << __LINE__ << ": CHECK failed: "         \
                      << #condition << '\n';                                       \
            ++failures;                                                             \
        }                                                                           \
    } while (false)

void compare_tensor(const std::string_view label,
                    const Tensor& actual,
                    const jarvis_test::JsonValue& expected) {
    try {
        jarvis_test::check_tensor(actual, expected,
                                  reference_absolute_tolerance,
                                  reference_relative_tolerance);
    } catch (const std::exception& error) {
        std::cerr << label << ": " << error.what() << '\n';
        ++failures;
    }
}

const jarvis_test::JsonValue& find_weight(
    const jarvis_test::JsonArray& weights,
    const std::string_view name) {
    for (const jarvis_test::JsonValue& value : weights) {
        const auto& object = jarvis_test::object(value, "model weight");
        if (jarvis::model::detail::as_string(
                jarvis_test::member(object, "name"), "weight name") == name) {
            return value;
        }
    }
    throw std::runtime_error("golden fixture has no model weight named " + std::string(name));
}

void test_fixture_provenance(const jarvis_test::JsonValue& fixture) {
    const auto& root = jarvis_test::object(fixture, "transformer fixture root");
    const auto& provenance = jarvis_test::object(
        jarvis_test::member(root, "provenance"), "fixture provenance");
    CHECK(jarvis::model::detail::as_string(
        jarvis_test::member(provenance, "transformers_version"), "Transformers version") ==
        "4.52.4");
    CHECK(jarvis::model::detail::as_string(
        jarvis_test::member(provenance, "torch_version"), "PyTorch version") ==
        "2.6.0+cu124");
    CHECK(jarvis::model::detail::as_string(
        jarvis_test::member(provenance, "source_revision"), "reference revision") ==
        "51f94ea06d19a6308c61bbb4dc97c40aabd12bad");
    CHECK(jarvis::model::detail::as_string(
        jarvis_test::member(provenance, "generator_version"), "generator version") ==
        "1.1.0");
    const auto& hashes = jarvis_test::object(
        jarvis_test::member(provenance, "source_files_sha256"), "source hashes");
    CHECK(jarvis::model::detail::as_string(
        jarvis_test::member(hashes, "modeling_qwen3.py"), "modeling_qwen3.py hash") ==
        "69d13b8f2ea9fae48ce595c90b00df7a3df478a9a66fbcdf970f964a4e2bc462");
    CHECK(jarvis::model::detail::as_string(
        jarvis_test::member(hashes, "configuration_qwen3.py"),
        "configuration_qwen3.py hash") ==
        "87f0d17326c44f2dfe1bfc329faf9201ab4b19a89ad555da085b4cc81461b201");
    CHECK(jarvis::model::detail::as_string(
        jarvis_test::member(hashes, "modeling_rope_utils.py"),
        "modeling_rope_utils.py hash") ==
        "3a0bcdd0d4223c7645fc4bdcc53ff43d16689ead85e0751ed604dd173dba4358");
    const auto& tolerance = jarvis_test::object(
        jarvis_test::member(provenance, "tolerance"), "fixture tolerance");
    reference_absolute_tolerance = jarvis_test::number(
        jarvis_test::member(tolerance, "f32_absolute"), "absolute tolerance");
    reference_relative_tolerance = jarvis_test::number(
        jarvis_test::member(tolerance, "f32_relative"), "relative tolerance");
    CHECK(std::abs(reference_absolute_tolerance - 2e-5) < 1e-15);
    CHECK(std::abs(reference_relative_tolerance - 2e-5) < 1e-15);
}

void test_reference_operations(const jarvis_test::JsonValue& fixture) {
    const auto& root = jarvis_test::object(fixture, "transformer fixture root");
    const auto& inputs = jarvis_test::object(
        jarvis_test::member(root, "inputs"), "fixture inputs");
    const auto& config = jarvis_test::object(
        jarvis_test::member(root, "config"), "fixture config");
    const auto& expected = jarvis_test::object(
        jarvis_test::member(root, "expected"), "fixture expected values");
    const auto& weights = jarvis_test::array(
        jarvis_test::member(root, "weights"), "fixture weights");

    const Tensor hidden = jarvis_test::tensor(
        jarvis_test::member(inputs, "hidden_states"));
    const Tensor token_ids = jarvis_test::tensor(
        jarvis_test::member(inputs, "token_ids"));
    const Tensor embedding_weight = jarvis_test::tensor(
        find_weight(weights, "model.embed_tokens.weight"));
    const Tensor embedded = embedding_lookup(embedding_weight, token_ids);
    compare_tensor("F32 embedding lookup", embedded,
                   jarvis_test::member(expected, "embedding_output"));

    const Tensor bf16_embedding = jarvis_test::tensor(
        find_weight(weights, "model.embed_tokens.weight"), DataType::BF16);
    compare_tensor("BF16 embedding lookup", embedding_lookup(bf16_embedding, token_ids),
                   jarvis_test::member(expected, "embedding_output_bf16"));

    const Tensor rms_input = jarvis_test::tensor(
        jarvis_test::member(inputs, "rms_norm_input"));
    const Tensor rms_weight = jarvis_test::tensor(
        jarvis_test::member(root, "rms_norm_weight"));
    const float epsilon = static_cast<float>(
        jarvis_test::number(jarvis_test::member(config, "rms_norm_eps"), "rms_norm_eps"));
    compare_tensor("F32 RMSNorm", rms_norm(rms_input, rms_weight, epsilon),
                   jarvis_test::member(expected, "rms_norm_output"));
    const Tensor bf16_rms_input = jarvis_test::tensor(
        jarvis_test::member(inputs, "rms_norm_bf16_input"), DataType::BF16);
    const Tensor bf16_rms_weight = jarvis_test::tensor(
        jarvis_test::member(inputs, "rms_norm_bf16_weight"), DataType::BF16);
    compare_tensor("BF16-input RMSNorm with F32 output",
                   rms_norm(bf16_rms_input, bf16_rms_weight, epsilon),
                   jarvis_test::member(expected, "rms_norm_bf16_output"));

    const Tensor input_norm_weight = jarvis_test::tensor(
        find_weight(weights, "model.layers.0.input_layernorm.weight"));
    const Tensor normalized = rms_norm(hidden, input_norm_weight, epsilon);
    compare_tensor("decoder input RMSNorm", normalized,
                   jarvis_test::member(expected, "input_layernorm_output"));

    const Tensor q_weight = jarvis_test::tensor(
        find_weight(weights, "model.layers.0.self_attn.q_proj.weight"));
    const Tensor k_weight = jarvis_test::tensor(
        find_weight(weights, "model.layers.0.self_attn.k_proj.weight"));
    const Tensor v_weight = jarvis_test::tensor(
        find_weight(weights, "model.layers.0.self_attn.v_proj.weight"));
    const Tensor q_projection = linear(q_weight, normalized);
    const Tensor k_projection = linear(k_weight, normalized);
    const Tensor v_projection = linear(v_weight, normalized);
    compare_tensor("rank-3 Q projection", q_projection,
                   jarvis_test::member(expected, "q_projection"));
    compare_tensor("rank-3 K projection", k_projection,
                   jarvis_test::member(expected, "k_projection"));
    compare_tensor("rank-3 V projection", v_projection,
                   jarvis_test::member(expected, "v_projection"));
    compare_tensor("BF16 Q projection", linear(
                       jarvis_test::tensor(
                           find_weight(weights, "model.layers.0.self_attn.q_proj.weight"),
                           DataType::BF16), normalized),
                   jarvis_test::member(expected, "q_projection_bf16_weight"));

    const std::size_t batch = hidden.shape()[0];
    const std::size_t sequence = hidden.shape()[1];
    const std::size_t query_heads = static_cast<std::size_t>(
        jarvis_test::number(jarvis_test::member(config, "num_attention_heads"), "num_attention_heads"));
    const std::size_t kv_heads = static_cast<std::size_t>(
        jarvis_test::number(jarvis_test::member(config, "num_key_value_heads"), "num_key_value_heads"));
    const std::size_t head_dim = static_cast<std::size_t>(
        jarvis_test::number(jarvis_test::member(config, "head_dim"), "head_dim"));
    const std::size_t q_size = query_heads * head_dim;

    Tensor q_heads_sequence = q_projection.reshape({batch, sequence, query_heads, head_dim});
    Tensor k_heads_sequence = k_projection.reshape({batch, sequence, kv_heads, head_dim});
    compare_tensor("Q RMSNorm input layout", q_heads_sequence,
                   jarvis_test::member(expected, "q_norm_input"));
    compare_tensor("K RMSNorm input layout", k_heads_sequence,
                   jarvis_test::member(expected, "k_norm_input"));
    const Tensor q_norm_weight = jarvis_test::tensor(
        find_weight(weights, "model.layers.0.self_attn.q_norm.weight"));
    const Tensor k_norm_weight = jarvis_test::tensor(
        find_weight(weights, "model.layers.0.self_attn.k_norm.weight"));
    Tensor q_norm = rms_norm(q_heads_sequence, q_norm_weight, epsilon);
    Tensor k_norm = rms_norm(k_heads_sequence, k_norm_weight, epsilon);
    compare_tensor("Q per-head RMSNorm", q_norm,
                   jarvis_test::member(expected, "q_norm_output"));
    compare_tensor("K per-head RMSNorm", k_norm,
                   jarvis_test::member(expected, "k_norm_output"));

    const auto& position_spec = jarvis_test::object(
        jarvis_test::member(inputs, "position_ids"), "position IDs");
    const std::vector<std::size_t> positions = jarvis_test::sizes(
        jarvis_test::member(position_spec, "values"), "position IDs");
    const double rope_theta = jarvis_test::number(
        jarvis_test::member(config, "rope_theta"), "rope_theta");
    Qwen3RotaryEmbeddings rope = jarvis::model::qwen3_rope_embeddings(
        batch, sequence, head_dim, rope_theta, positions);
    compare_tensor("RoPE cosine table", rope.cosine,
                   jarvis_test::member(expected, "rope_cosine"));
    compare_tensor("RoPE sine table", rope.sine,
                   jarvis_test::member(expected, "rope_sine"));

    Tensor query_for_rope = contiguous_copy(q_norm);
    Tensor key_for_rope = contiguous_copy(k_norm);
    jarvis::model::apply_qwen3_rope_in_place(query_for_rope, key_for_rope, rope);
    compare_tensor("rotate-half Q", query_for_rope,
                   jarvis_test::member(expected, "query_rope_output"));
    compare_tensor("rotate-half K", key_for_rope,
                   jarvis_test::member(expected, "key_rope_output"));

    const Tensor query_transposed = query_for_rope.transpose(1, 2);
    const Tensor key_transposed = key_for_rope.transpose(1, 2);
    const Tensor value_transposed = v_projection.reshape(
        {batch, sequence, kv_heads, head_dim}).transpose(1, 2);
    const Tensor raw_scores = jarvis::model::qwen3_grouped_query_attention_scores(
        query_transposed, key_transposed);
    compare_tensor("scaled GQA scores", raw_scores,
                   jarvis_test::member(expected, "attention_scores"));

    const auto& padding_spec = jarvis_test::object(
        jarvis_test::member(inputs, "key_padding_mask"), "key padding mask");
    const std::vector<std::uint8_t> padding = jarvis_test::bytes(
        jarvis_test::member(padding_spec, "values"), "key padding mask values");
    const Qwen3AttentionMask mask{positions, positions, padding};
    Tensor scores_for_softmax = contiguous_copy(raw_scores);
    jarvis::model::qwen3_causal_masked_softmax_in_place(scores_for_softmax, mask);
    compare_tensor("causal masked softmax", scores_for_softmax,
                   jarvis_test::member(expected, "attention_probabilities"));

    const auto attention = jarvis::model::qwen3_grouped_query_attention(
        query_transposed, key_transposed, value_transposed, mask, true);
    compare_tensor("GQA probabilities", attention.probabilities,
                   jarvis_test::member(expected, "attention_probabilities"));
    compare_tensor("GQA head output", attention.output,
                   jarvis_test::member(expected, "attention_output_heads"));

    const Tensor attention_sequence = attention.output.transpose(1, 2);
    const Tensor flattened_attention = contiguous_copy(attention_sequence).reshape(
        {batch, sequence, q_size});
    const Tensor output_projection_weight = jarvis_test::tensor(
        find_weight(weights, "model.layers.0.self_attn.o_proj.weight"));
    const Tensor projected_attention = linear(output_projection_weight, flattened_attention);
    compare_tensor("attention output projection", projected_attention,
                   jarvis_test::member(expected, "attention_projection"));

    const Tensor attention_residual = residual_add(hidden, projected_attention);
    compare_tensor("attention residual", attention_residual,
                   jarvis_test::member(expected, "attention_residual"));
    const Tensor post_norm_weight = jarvis_test::tensor(
        find_weight(weights, "model.layers.0.post_attention_layernorm.weight"));
    const Tensor post_normalized = rms_norm(attention_residual, post_norm_weight, epsilon);
    compare_tensor("post-attention RMSNorm", post_normalized,
                   jarvis_test::member(expected, "post_attention_norm"));

    const Tensor gate_weight = jarvis_test::tensor(
        find_weight(weights, "model.layers.0.mlp.gate_proj.weight"));
    const Tensor up_weight = jarvis_test::tensor(
        find_weight(weights, "model.layers.0.mlp.up_proj.weight"));
    const Tensor down_weight = jarvis_test::tensor(
        find_weight(weights, "model.layers.0.mlp.down_proj.weight"));
    const Tensor gate = linear(gate_weight, post_normalized);
    const Tensor up = linear(up_weight, post_normalized);
    compare_tensor("MLP gate projection", gate,
                   jarvis_test::member(expected, "mlp_gate_projection"));
    compare_tensor("MLP up projection", up,
                   jarvis_test::member(expected, "mlp_up_projection"));
    const Tensor activated_gate = silu(gate);
    compare_tensor("SiLU activation", activated_gate,
                   jarvis_test::member(expected, "mlp_activated_gate"));
    const Tensor gated_hidden = multiply(activated_gate, up);
    compare_tensor("SwiGLU product", gated_hidden,
                   jarvis_test::member(expected, "mlp_gated_hidden"));
    const Tensor mlp_output = jarvis::model::qwen3_mlp(
        post_normalized, gate_weight, up_weight, down_weight);
    compare_tensor("Qwen3 MLP", mlp_output,
                   jarvis_test::member(expected, "mlp_output"));
    compare_tensor("decoder residual result", residual_add(attention_residual, mlp_output),
                   jarvis_test::member(expected, "decoder_layer_output"));

    CHECK(k_projection.shape() == std::vector<std::size_t>(
        {batch, sequence, kv_heads * head_dim}));
}

void test_attention_mask_extremes() {
    using jarvis::model::qwen3_causal_masked_softmax_in_place;
    using jarvis::tensor::Tensor;

    const std::array<float, 2> masked_values{{1.0F, 2.0F}};
    Tensor all_masked = Tensor::from_f32({1, 1, 1, 2}, masked_values);
    const std::array<std::uint8_t, 2> padding{{0U, 0U}};
    qwen3_causal_masked_softmax_in_place(
        all_masked, jarvis::model::Qwen3AttentionMask{{}, {}, padding});
    CHECK(all_masked.get(0) == 0.0F && all_masked.get(1) == 0.0F);

    const std::array<float, 3> large_values{{10000.0F, 9999.0F, -10000.0F}};
    Tensor large = Tensor::from_f32({1, 1, 1, 3}, large_values);
    qwen3_causal_masked_softmax_in_place(large);
    jarvis_test::check_close(large.get(0), 0.7310586F, 2e-6, 2e-6);
    jarvis_test::check_close(large.get(1), 0.2689414F, 2e-6, 2e-6);
    CHECK(large.get(2) == 0.0F);

    const std::array<float, 2> negative_infinities{{
        -std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity()}};
    Tensor all_negative_infinity = Tensor::from_f32(
        {1, 1, 1, 2}, negative_infinities);
    qwen3_causal_masked_softmax_in_place(all_negative_infinity);
    CHECK(all_negative_infinity.get(0) == 0.5F && all_negative_infinity.get(1) == 0.5F);
}

}  // namespace

int main() {
    try {
        std::string fixture_text;
        const jarvis_test::JsonValue fixture = jarvis_test::parse_fixture(
            JARVIS_QWEN3_TRANSFORMER_GOLDEN_FILE, fixture_text);
        test_fixture_provenance(fixture);
        test_reference_operations(fixture);
        test_attention_mask_extremes();
    } catch (const std::exception& error) {
        std::cerr << "Unexpected Transformer reference-test exception: "
                  << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " pinned Qwen3 numerical reference check(s) failed\n";
        return 1;
    }
    std::cout << "Pinned Qwen3 Transformer operation goldens passed.\n";
    return 0;
}
