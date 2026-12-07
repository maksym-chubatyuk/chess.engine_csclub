#pragma once
#include <torch/torch.h>
#include <fstream>

const int SQUARES = 64, MOVES = SQUARES * SQUARES, CODES = 16, D_MODEL = 256, LAYERS = 13, HEADS = 8, HEAD_DIM = 32, FFN_HIDDEN = 768;
const int SMOL_TOKEN = 16, SMOL_HIDDEN = 128, SMOL_GEN = 128, POLICY_DIM = 256, VALUE_TOKEN = 32, VALUE_HIDDEN = 256, BINS = 128, SOURCES = 2;
const double NORM_EPS = 1e-6;
const auto DEVICE = torch::cuda::is_available() ? torch::kCUDA : torch::kCPU;

torch::Tensor mm16(const torch::Tensor& a, const torch::Tensor& b) {
    auto& c = at::globalContext();
    c.setAllowFP16AccumulationCuBLAS(true);
    auto y = a.mm(b);
    c.setAllowFP16AccumulationCuBLAS(false);
    return y;
}

struct F16Linear : torch::autograd::Function<F16Linear> {
    static torch::Tensor forward(torch::autograd::AutogradContext* ctx, torch::Tensor x, torch::Tensor w) {
        ctx->save_for_backward({x, w});
        return mm16(x, w.t());
    }
    static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx, torch::autograd::variable_list g) {
        auto x = ctx->get_saved_variables()[0], w = ctx->get_saved_variables()[1];
        return {mm16(g[0], w), g[0].t().mm(x)};
    }
};

torch::Tensor project(const torch::Tensor& w, const torch::Tensor& x) {
    auto shape = x.sizes().vec();
    shape.back() = w.size(0);
    return F16Linear::apply(x.reshape({-1, x.size(-1)}), w).view(shape);
}

torch::Tensor rms(const torch::Tensor& x, const torch::Tensor& w) { return torch::rms_norm(x, {x.size(-1)}, w, NORM_EPS); }

struct Layer {
    torch::Tensor norm1, smol_token, smol_fc, smol_norm1, smol_gen, smol_norm2, bias, qkv, proj, norm2, gate_up, down;
};

struct NetImpl : torch::nn::Module {
    torch::Tensor add(const std::string& name, const torch::Tensor& t) { return register_parameter(name, t); }
    torch::Tensor w(const std::string& name, int out, int in, double gain = 1) { return add(name, torch::randn({out, in}) * (gain / std::sqrt(in))); }

    torch::Tensor embed = w("embed", D_MODEL, CODES), pos = add("pos", torch::randn({SQUARES, D_MODEL}) * 0.1), halfmove = add("halfmove", torch::zeros(D_MODEL));
    torch::Tensor smol_out = w("smol_out", SQUARES * SQUARES, SMOL_GEN, 0.1);
    std::vector<Layer> layers;
    torch::Tensor norm = add("norm", torch::ones(D_MODEL));
    torch::Tensor policy_q = w("policy_q", POLICY_DIM, D_MODEL), policy_k = w("policy_k", POLICY_DIM, D_MODEL);
    torch::Tensor value_token = w("value_token", VALUE_TOKEN, D_MODEL), value_fc = w("value_fc", VALUE_HIDDEN, SQUARES * VALUE_TOKEN);
    torch::Tensor value_fc_bias = add("value_fc_bias", torch::zeros(VALUE_HIDDEN)), value_out = w("value_out", SOURCES * BINS, VALUE_HIDDEN);
    torch::Tensor value_out_bias = add("value_out_bias", torch::zeros(SOURCES * BINS));

    NetImpl() {
        double out_gain = 1 / std::sqrt(2.0 * LAYERS);
        for (int i = 0; i < LAYERS; i++) {
            auto n = "l" + std::to_string(i) + "_";
            layers.push_back({add(n + "norm1", torch::ones(D_MODEL)), w(n + "smol_token", SMOL_TOKEN, D_MODEL),
                              w(n + "smol_fc", SMOL_HIDDEN, SQUARES * SMOL_TOKEN), add(n + "smol_norm1", torch::ones(SMOL_HIDDEN)),
                              w(n + "smol_gen", HEADS * SMOL_GEN, SMOL_HIDDEN), add(n + "smol_norm2", torch::ones(SMOL_GEN)),
                              add(n + "bias", torch::zeros({HEADS, SQUARES, SQUARES})), w(n + "qkv", 3 * D_MODEL, D_MODEL),
                              w(n + "proj", D_MODEL, D_MODEL, out_gain), add(n + "norm2", torch::ones(D_MODEL)),
                              w(n + "gate_up", 2 * FFN_HIDDEN, D_MODEL), w(n + "down", D_MODEL, FFN_HIDDEN, out_gain)});
        }
        to(DEVICE, torch::kHalf);
    }

    std::pair<torch::Tensor, torch::Tensor> forward(const torch::Tensor& codes, const torch::Tensor& halfmoves) {
        auto b = codes.size(0);
        auto x = project(embed, torch::one_hot(codes, CODES).to(torch::kHalf)) + pos + halfmoves.view({b, 1, 1}) * halfmove;
        for (auto& l : layers) {
            auto h = rms(x, l.norm1);
            auto s = rms(torch::silu(project(l.smol_fc, project(l.smol_token, h).flatten(1))), l.smol_norm1);
            s = rms(project(l.smol_gen, s).view({b, HEADS, SMOL_GEN}), l.smol_norm2);
            auto bias = project(smol_out, s).view({b, HEADS, SQUARES, SQUARES}) + l.bias;
            auto q = project(l.qkv, h).view({b, SQUARES, 3, HEADS, HEAD_DIM}).permute({2, 0, 3, 1, 4});
            auto a = torch::scaled_dot_product_attention(q[0], q[1], q[2], bias);
            x = x + project(l.proj, a.transpose(1, 2).reshape({b, SQUARES, D_MODEL}));
            auto gu = project(l.gate_up, rms(x, l.norm2)).chunk(2, -1);
            x = x + project(l.down, torch::silu(gu[0]) * gu[1]);
        }
        x = rms(x, norm);
        auto policy = torch::matmul(project(policy_q, x) * (1 / std::sqrt(POLICY_DIM)), project(policy_k, x).transpose(1, 2)).view({b, MOVES});
        auto v = torch::silu(project(value_fc, project(value_token, x).flatten(1)) + value_fc_bias);
        return {policy, (project(value_out, v) + value_out_bias).view({b, SOURCES, BINS})};
    }
};
TORCH_MODULE(Net);
