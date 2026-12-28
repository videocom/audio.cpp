#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpp.h>

#include <cstdint>
#include <exception>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kSkip = 77;
constexpr int64_t kHidden = 1024;
constexpr int64_t kFrames = 340;
constexpr int64_t kCodebookDim = 64;
constexpr int64_t kCodebookSize = 1024;
constexpr int kStages = 8;
constexpr int kRuns = 300;

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void fill(ggml_tensor * tensor, std::mt19937 & rng, float scale) {
    std::normal_distribution<float> normal(0.0f, scale);
    std::vector<float> values(static_cast<size_t>(ggml_nelements(tensor)));
    for (float & value : values) {
        value = normal(rng);
    }
    ggml_backend_tensor_set(tensor, values.data(), 0, values.size() * sizeof(float));
}

// A residual quantizer: the integer outputs land in memory that held floats earlier in the same graph.
// An index read back as a float bit pattern is one the host read before it could see the GPU's write.
int64_t count_stale_indices(ggml_backend_t backend) {
    std::mt19937 rng(1);
    ggml_context_ptr weights(ggml_init({ggml_tensor_overhead() * 64, nullptr, true}));
    require(weights != nullptr, "ggml_init failed");
    std::vector<ggml_tensor *> project_in;
    std::vector<ggml_tensor *> codebooks;
    std::vector<ggml_tensor *> project_out;
    for (int stage = 0; stage < kStages; ++stage) {
        project_in.push_back(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kHidden, kCodebookDim));
        codebooks.push_back(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kCodebookDim, kCodebookSize));
        project_out.push_back(ggml_new_tensor_2d(weights.get(), GGML_TYPE_F32, kCodebookDim, kHidden));
    }
    ggml_backend_buffer_ptr weight_buffer(ggml_backend_alloc_ctx_tensors(weights.get(), backend));
    require(weight_buffer != nullptr, "weight allocation failed");
    for (int stage = 0; stage < kStages; ++stage) {
        fill(project_in[stage], rng, 0.03f);
        fill(codebooks[stage], rng, 1.0f);
        fill(project_out[stage], rng, 0.03f);
    }

    int64_t stale = 0;
    for (int run = 0; run < kRuns; ++run) {
        ggml_context_ptr ctx(ggml_init({1024 * 1024, nullptr, true}));
        require(ctx != nullptr, "ggml_init failed");
        ggml_tensor * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, kHidden, kFrames);
        ggml_set_input(input);
        ggml_tensor * residual = input;
        for (int i = 0; i < 24; ++i) {
            residual = ggml_add(
                ctx.get(), ggml_scale(ctx.get(), ggml_sin(ctx.get(), residual), 1.01f), ggml_scale(ctx.get(), input, 0.1f));
        }
        ggml_cgraph * graph = ggml_new_graph(ctx.get());
        std::vector<ggml_tensor *> indices;
        for (int stage = 0; stage < kStages; ++stage) {
            ggml_tensor * projected = ggml_mul_mat(ctx.get(), project_in[stage], residual);
            ggml_tensor * scores = ggml_mul_mat(ctx.get(), codebooks[stage], projected);
            ggml_tensor * index = ggml_argmax(ctx.get(), scores);
            ggml_set_output(index);
            ggml_build_forward_expand(graph, index);
            indices.push_back(index);
            ggml_tensor * embedded = ggml_get_rows(ctx.get(), codebooks[stage], index);
            residual = ggml_sub(ctx.get(), residual, ggml_mul_mat(ctx.get(), project_out[stage], embedded));
        }
        // A new allocation for every run, as every new process or session makes one.
        ggml_gallocr_ptr allocator(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)));
        require(ggml_gallocr_alloc_graph(allocator.get(), graph), "graph allocation failed");
        fill(input, rng, 1.0f);
        require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "graph compute failed");
        ggml_backend_synchronize(backend);
        std::vector<int32_t> values(static_cast<size_t>(kFrames));
        for (ggml_tensor * index : indices) {
            ggml_backend_tensor_get(index, values.data(), 0, values.size() * sizeof(int32_t));
            for (const int32_t value : values) {
                stale += value < 0 || value >= kCodebookSize ? 1 : 0;
            }
        }
    }
    return stale;
}

// A graph whose second node needs scratch memory the backend does not have yet: the backend then submits the first
// node and synchronizes in the middle of building the graph.
void require_scratch_growth_works(ggml_backend_t backend, const std::string & name) {
    constexpr int64_t kSize = 96;
    ggml_context_ptr ctx(ggml_init({1024 * 1024, nullptr, true}));
    require(ctx != nullptr, "ggml_init failed");
    ggml_tensor * identity = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, kSize, kSize);
    ggml_tensor * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, kSize, kSize);
    ggml_tensor * doubled = ggml_add(ctx.get(), input, input);
    ggml_tensor * output = ggml_mul_mat(ctx.get(), identity, ggml_transpose(ctx.get(), doubled));
    ggml_cgraph * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    require(buffer != nullptr, "scratch graph allocation failed");
    std::vector<float> values(static_cast<size_t>(kSize * kSize), 0.0f);
    for (int64_t i = 0; i < kSize; ++i) {
        values[static_cast<size_t>(i * kSize + i)] = 1.0f;
    }
    ggml_backend_tensor_set(identity, values.data(), 0, values.size() * sizeof(float));
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>(i % 509);  // exact in half precision, which the shader may use
    }
    ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
    require(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "scratch graph compute failed");
    ggml_backend_synchronize(backend);
    std::vector<float> result(values.size());
    ggml_backend_tensor_get(output, result.data(), 0, result.size() * sizeof(float));
    for (int64_t row = 0; row < kSize; ++row) {
        for (int64_t column = 0; column < kSize; ++column) {
            require(result[static_cast<size_t>(row * kSize + column)] ==
                        2.0f * values[static_cast<size_t>(column * kSize + row)],
                name + ": wrong result after the scratch memory grew");
        }
    }
}

}  // namespace

int main() {
    try {
        ggml_backend_load_all();
        int tested = 0;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t device = ggml_backend_dev_get(i);
            const std::string name = ggml_backend_dev_name(device);
            // Only integrated GPUs read results straight from mapped device memory.
            if (name.rfind("Vulkan", 0) != 0 || ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_IGPU) {
                continue;
            }
            ggml_backend_ptr backend(ggml_backend_dev_init(device, nullptr));
            require(backend != nullptr, "failed to initialize " + name);
            require_scratch_growth_works(backend.get(), name);
            const int64_t stale = count_stale_indices(backend.get());
            require(stale == 0, name + ": " + std::to_string(stale) + " indices were read before the GPU's write was visible");
            ++tested;
        }
        if (tested == 0) {
            std::cout << "vulkan_host_read_test skipped: no integrated Vulkan device\n";
            return kSkip;
        }
        std::cout << "vulkan_host_read_test passed on " << tested << " device(s)\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "vulkan_host_read_test failed: " << error.what() << "\n";
        return 1;
    }
}
