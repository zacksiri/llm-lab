// Local probe for the Inkling per-head Flash Attention mask split.
// Pass --shard-mask to give each rank the mask rows for its own query heads.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#ifdef INKLING_PROBE_CUDA
#include "ggml-cuda.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string_view>
#include <vector>

static ggml_backend_meta_split_state split(const ggml_tensor * tensor, void * user_data) {
    const std::string_view name = tensor->name;
    const bool shard_mask = *static_cast<const bool *>(user_data);
    ggml_backend_meta_split_state state = {};
    state.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    state.n_segments = state.nr[0] = 1;
    if (name == "relative_projection" || name == "sink_projection") {
        state.axis = GGML_BACKEND_SPLIT_AXIS_1;
        state.ne[0] = state.ne[1] = tensor->ne[1]/2;
    } else if (name == "q" || name == "k" || name == "v" || (name == "mask" && shard_mask)) {
        state.axis = GGML_BACKEND_SPLIT_AXIS_2;
        state.ne[0] = state.ne[1] = tensor->ne[2]/2;
    }
    return state;
}

int main(int argc, char ** argv) {
    bool shard_mask = false;
    bool cuda = false;
    bool relative = false;
    int64_t queries = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg = argv[i];
        if (arg == "--shard-mask") {
            shard_mask = true;
        } else if (arg == "--cuda") {
            cuda = true;
        } else if (arg == "--prefill") {
            queries = 16;
        } else if (arg == "--relative") {
            relative = true;
        } else {
            return 2;
        }
    }
    if (relative && shard_mask) {
        return 2;
    }
    ggml_backend_t cpu = nullptr;
    ggml_backend_dev_t devices[2];
    if (cuda) {
#ifdef INKLING_PROBE_CUDA
        auto * reg = ggml_backend_cuda_reg();
        if (ggml_backend_reg_dev_count(reg) != 2) {
            std::fprintf(stderr, "Select exactly two CUDA devices with CUDA_VISIBLE_DEVICES\n");
            return 2;
        }
        devices[0] = ggml_backend_reg_dev_get(reg, 0);
        devices[1] = ggml_backend_reg_dev_get(reg, 1);
#else
        std::fprintf(stderr, "Probe was built without CUDA\n");
        return 2;
#endif
    } else {
        cpu = ggml_backend_cpu_init();
        devices[0] = devices[1] = ggml_backend_get_device(cpu);
    }
    auto * dev = ggml_backend_meta_device(devices, 2, split, &shard_mask);
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    auto * buft = ggml_backend_get_default_buffer_type(backend);
    auto * weights = ggml_init({ggml_tensor_overhead()*12, nullptr, true});
    auto * compute = ggml_init({ggml_tensor_overhead()*48 + ggml_graph_overhead(), nullptr, true});
    constexpr int64_t dim = 128;
    constexpr int64_t tokens = 256;
    constexpr int64_t heads = 24;
    constexpr int64_t kv_heads = 8;
    auto * q = ggml_set_name(ggml_new_tensor_3d(weights, GGML_TYPE_F32, dim, queries, heads), "q");
    auto * k = ggml_set_name(ggml_new_tensor_3d(weights, GGML_TYPE_F16, dim, tokens, kv_heads), "k");
    auto * v = ggml_set_name(ggml_new_tensor_3d(weights, GGML_TYPE_F16, dim, tokens, kv_heads), "v");
    auto * mask = ggml_set_name(ggml_new_tensor_3d(weights, GGML_TYPE_F16, tokens, queries, shard_mask ? heads : 1), "mask");
    constexpr int64_t extent = 32;
    constexpr int64_t rel_dim = 16;
    ggml_tensor * projection = nullptr;
    ggml_tensor * sink_projection = nullptr;
    ggml_tensor * input = nullptr;
    ggml_tensor * bias = nullptr;
    ggml_tensor * positions = nullptr;
    if (relative) {
        projection = ggml_set_name(ggml_new_tensor_2d(weights, GGML_TYPE_F32, rel_dim, rel_dim*heads), "relative_projection");
        sink_projection = ggml_set_name(ggml_new_tensor_2d(weights, GGML_TYPE_F32, rel_dim, heads), "sink_projection");
        input = ggml_new_tensor_2d(weights, GGML_TYPE_F32, rel_dim, queries);
        bias = ggml_new_tensor_2d(weights, GGML_TYPE_F32, rel_dim, extent);
        positions = ggml_new_tensor_2d(weights, GGML_TYPE_I32, tokens, queries);
    }
    auto * buffer = ggml_backend_alloc_ctx_tensors_from_buft(weights, buft);
    if (buffer == nullptr) {
        return 1;
    }
    std::vector<float> zeros(ggml_nelements(q), 0);
    std::vector<ggml_fp16_t> keys(ggml_nelements(k), ggml_fp32_to_fp16(0));
    std::vector<ggml_fp16_t> values(ggml_nelements(v));
    std::vector<ggml_fp16_t> mask_data(ggml_nelements(mask), ggml_fp32_to_fp16(-INFINITY));
    for (int64_t head = 0; head < kv_heads; ++head) {
        for (int64_t pos = 0; pos < tokens; ++pos) {
            for (int64_t i = 0; i < dim; ++i) {
                values[(head*tokens + pos)*dim + i] = ggml_fp32_to_fp16(float(pos + 1));
            }
        }
    }
    for (int64_t head = 0; head < mask->ne[2]; ++head) {
        for (int64_t query = 0; query < queries; ++query) {
            mask_data[(head*queries + query)*tokens + head + query] = ggml_fp32_to_fp16(0);
            if (relative) {
                mask_data[query*tokens + query + 1] = ggml_fp32_to_fp16(0);
            }
        }
    }
    ggml_backend_tensor_set(q, zeros.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(k, keys.data(), 0, ggml_nbytes(k));
    ggml_backend_tensor_set(v, values.data(), 0, ggml_nbytes(v));
    ggml_backend_tensor_set(mask, mask_data.data(), 0, ggml_nbytes(mask));
    ggml_tensor * sinks = nullptr;
    if (relative) {
        std::vector<float> projected(ggml_nelements(projection), 0.0f);
        std::vector<float> table_data(ggml_nelements(bias), 0.0f);
        std::vector<float> sink_data(ggml_nelements(sink_projection), 0.0f);
        std::vector<float> input_data(ggml_nelements(input), 0.0f);
        std::vector<int32_t> ids(ggml_nelements(positions));
        for (int64_t head = 0; head < heads; ++head) {
            sink_data[head*rel_dim] = head/16.0f;
            projected[head*rel_dim*rel_dim] = (head + 1)/32.0f;
        }
        for (int64_t query = 0; query < queries; ++query) {
            input_data[query*rel_dim] = 1.0f;
        }
        for (int64_t row = 0; row < extent; ++row) {
            table_data[row*rel_dim] = row/8.0f;
        }
        for (int64_t i = 0; i < ggml_nelements(positions); ++i) {
            ids[i] = i % extent;
        }
        ggml_backend_tensor_set(projection, projected.data(), 0, ggml_nbytes(projection));
        ggml_backend_tensor_set(sink_projection, sink_data.data(), 0, ggml_nbytes(sink_projection));
        ggml_backend_tensor_set(input, input_data.data(), 0, ggml_nbytes(input));
        ggml_backend_tensor_set(bias, table_data.data(), 0, ggml_nbytes(bias));
        ggml_backend_tensor_set(positions, ids.data(), 0, ggml_nbytes(positions));
        auto * rel = ggml_reshape_3d(compute, ggml_mul_mat(compute, projection, input), rel_dim, heads, queries);
        auto * sink_logits = ggml_mul_mat(compute, sink_projection, input);
        auto * table = ggml_mul_mat(compute, ggml_pad(compute, bias, 0, 1, 0, 0), rel);
        table = ggml_sub(compute, table, ggml_reshape_3d(compute, sink_logits, 1, heads, queries));
        table = ggml_cont(compute, ggml_permute(compute, table, 1, 0, 2, 3));
        auto * relative_mask = ggml_get_rows(compute, table, positions);
        relative_mask = ggml_reshape_4d(compute, relative_mask, heads, tokens, queries, 1);
        relative_mask = ggml_cont(compute, ggml_permute(compute, relative_mask, 2, 0, 1, 3));
        mask = ggml_cast(compute, ggml_add(compute, relative_mask, ggml_cast(compute, mask, GGML_TYPE_F32)), GGML_TYPE_F16);
        sinks = ggml_fill(compute, ggml_view_1d(compute, sink_logits, heads, 0), 0.0f);
    }
    auto * out = ggml_flash_attn_ext(compute, q, k, v, mask, 1.0f, 0.0f, 0.0f);
    ggml_flash_attn_ext_add_sinks(out, sinks);
    auto * graph = ggml_new_graph(compute);
    ggml_build_forward_expand(graph, out);
    auto * allocator = ggml_gallocr_new(buft);
    if (!ggml_gallocr_alloc_graph(allocator, graph) || ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        return 1;
    }
    std::vector<float> result(ggml_nelements(out));
    ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
    bool ok = true;
    float max_relative_error = 0.0f;
    for (int64_t query = 0; query < queries; ++query) {
        for (int64_t head = 0; head < heads; ++head) {
            float expected = float(query + (shard_mask ? head : 0) + 1);
            if (relative) {
                const float a = std::exp((head + 1)*query/256.0f - head/16.0f);
                const float b = std::exp((head + 1)*(query + 1)/256.0f - head/16.0f);
                expected = ((query + 1)*a + (query + 2)*b)/(1 + a + b);
            }
            for (int64_t i = 0; i < dim; ++i) {
                const float actual = result[(query*heads + head)*dim + i];
                const float relative_error = std::abs(actual - expected)/expected;
                max_relative_error = std::max(max_relative_error, relative_error);
                // The CUDA prefill kernel can round the result through F16.
                if (!(relative_error < (relative ? 1e-3f : 5e-4f))) {
                    if (ok) {
                        std::fprintf(stderr, "query %lld head %lld: got %g, expected %g\n",
                                static_cast<long long>(query), static_cast<long long>(head), actual, expected);
                    }
                    ok = false;
                }
            }
        }
    }
    std::printf("%s, %lld queries, %s mask: %s (max relative error %.3g)\n",
            cuda ? "CUDA Meta" : "CPU Meta", static_cast<long long>(queries),
            relative ? "relative-position" : shard_mask ? "head-sharded" : "broadcast",
            ok ? "pass" : "fail", max_relative_error);
    ggml_gallocr_free(allocator);
    ggml_backend_buffer_free(buffer);
    ggml_free(compute);
    ggml_free(weights);
    ggml_backend_free(backend);
    if (cpu != nullptr) {
        ggml_backend_free(cpu);
    }
    return ok ? 0 : 1;
}
