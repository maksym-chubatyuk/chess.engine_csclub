#pragma once
#include <torch/torch.h>
#include <fstream>

extern "C" int lmt_f16_gemm_scaled(const void* x, const void* w, void* y, const void* scale, long long M, int N, int K);

const int SQUARES = 64, PLANES = 18, D_MODEL = 320, LAYERS = 10, HEADS = 10, FFN_HIDDEN = 768;
const int HEAD_TOKEN_DIM = 32, HEAD_HIDDEN = 256, BINS = 128;
const double NORM_EPS = 1e-6;

torch::Tensor pow2(const torch::Tensor& t, int limit) {
    return torch::exp2((torch::floor(torch::log2(t.abs().amax().to(torch::kFloat))) - (limit - 1)).clamp_min(-64));
}

torch::Tensor mm(torch::Tensor a, torch::Tensor b, int la, int lb) {
    auto sa = pow2(a, la), sb = lb ? pow2(b, lb) : torch::ones({}, sa.options());
    int64_t m = a.size(0);
    a = torch::constant_pad_nd((a / sa).to(torch::kHalf), {0, 0, 0, (128 - m % 128) % 128}).contiguous();
    b = (b / sb).to(torch::kHalf).contiguous();
    auto s = (sa * sb).reshape(1);
    auto y = torch::empty({a.size(0), b.size(0)}, a.options());
    TORCH_CHECK(!lmt_f16_gemm_scaled(a.data_ptr(), b.data_ptr(), y.data_ptr(), s.data_ptr(), a.size(0), b.size(0), a.size(1)));
    return y.slice(0, 0, m);
}

struct F16Linear : torch::autograd::Function<F16Linear> {
    static torch::Tensor forward(torch::autograd::AutogradContext* ctx, torch::Tensor x, torch::Tensor w) {
        ctx->save_for_backward({x, w});
        return mm(x, w, 8, 0);
    }
    static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx, torch::autograd::variable_list g) {
        auto x = ctx->get_saved_variables()[0], w = ctx->get_saved_variables()[1];
        return {mm(g[0], w.t(), 8, 0), mm(g[0].t(), x.t(), 4, 4)};
    }
};

torch::Tensor linear(torch::nn::Linear& l, const torch::Tensor& x) {
    auto shape = x.sizes().vec();
    shape.back() = l->weight.size(0);
    return F16Linear::apply(x.reshape({-1, x.size(-1)}), l->weight).view(shape);
}

struct RMSNormImpl : torch::nn::Module {
    torch::Tensor weight = register_parameter("weight", torch::ones(D_MODEL));
    torch::Tensor forward(const torch::Tensor& x) { return torch::rms_norm(x, {D_MODEL}, weight, NORM_EPS); }
};
TORCH_MODULE(RMSNorm);

torch::nn::Linear dense(int in, int out, bool bias = true) {
    return torch::nn::Linear(torch::nn::LinearOptions(in, out).bias(bias));
}

struct BlockImpl : torch::nn::Module {
    RMSNorm norm1 = register_module("norm1", RMSNorm());
    torch::nn::Linear qkv = register_module("qkv", dense(D_MODEL, 3 * D_MODEL, false));
    torch::Tensor attn_bias = register_parameter("attn_bias", torch::zeros({HEADS, SQUARES, SQUARES}));
    torch::nn::Linear proj = register_module("proj", dense(D_MODEL, D_MODEL, false));
    RMSNorm norm2 = register_module("norm2", RMSNorm());
    torch::nn::Linear gate_up = register_module("gate_up", dense(D_MODEL, 2 * FFN_HIDDEN, false));
    torch::nn::Linear down = register_module("down", dense(FFN_HIDDEN, D_MODEL, false));

    torch::Tensor forward(torch::Tensor x) {
        auto b = x.size(0);
        auto q = linear(qkv, norm1(x)).view({b, SQUARES, 3, HEADS, D_MODEL / HEADS}).permute({2, 0, 3, 1, 4});
        auto a = torch::scaled_dot_product_attention(q[0], q[1], q[2], attn_bias);
        x = x + linear(proj, a.transpose(1, 2).reshape({b, SQUARES, D_MODEL}));
        auto gu = linear(gate_up, norm2(x)).chunk(2, -1);
        return x + linear(down, torch::silu(gu[0]) * gu[1]);
    }
};
TORCH_MODULE(Block);

struct ValueNetImpl : torch::nn::Module {
    torch::nn::Linear embed = register_module("embed", dense(PLANES, D_MODEL));
    torch::Tensor pos = register_parameter("pos", torch::randn({SQUARES, D_MODEL}) * 0.02);
    torch::nn::ModuleList blocks = register_module("blocks", torch::nn::ModuleList());
    RMSNorm norm = register_module("norm", RMSNorm());
    torch::nn::Linear head_token = register_module("head_token", dense(D_MODEL, HEAD_TOKEN_DIM));
    torch::nn::Linear head_fc = register_module("head_fc", dense(SQUARES * HEAD_TOKEN_DIM, HEAD_HIDDEN));
    torch::nn::Linear head_out = register_module("head_out", dense(HEAD_HIDDEN, BINS));

    ValueNetImpl() {
        for (int i = 0; i < LAYERS; i++) blocks->push_back(Block());
        to(torch::kCUDA, torch::kHalf);
    }

    torch::Tensor forward(const torch::Tensor& tokens) {
        auto x = embed(tokens.to(torch::kHalf)) + pos;
        for (auto& block : *blocks) x = block->as<BlockImpl>()->forward(x);
        x = head_token(norm(x)).flatten(1);
        return head_out(torch::silu(head_fc(x)));
    }
};
TORCH_MODULE(ValueNet);

torch::Tensor tokens(const torch::Tensor& x) {
    auto pieces = torch::one_hot(x.slice(1, 0, 64).to(torch::kLong), 13).slice(2, 1);
    auto castle = x.select(1, 64).to(torch::kLong).unsqueeze(1).bitwise_right_shift(torch::arange(4, x.device())).bitwise_and(1);
    auto ep = torch::one_hot(x.select(1, 65).to(torch::kLong), 65).slice(1, 0, 64).unsqueeze(2);
    auto halfmove = (x.select(1, 66).to(torch::kDouble) / 100).to(torch::kFloat).view({-1, 1, 1});
    return torch::cat({pieces.to(torch::kFloat), castle.unsqueeze(1).expand({-1, 64, 4}).to(torch::kFloat),
                       ep.to(torch::kFloat), halfmove.expand({-1, 64, 1})}, 2);
}

torch::Tensor targets(const torch::Tensor& x) { return x.slice(1, 68, 72).contiguous().view(torch::kFloat).squeeze(1); }

torch::Tensor hl_gauss(const torch::Tensor& logits, const torch::Tensor& target) {
    auto edges = torch::linspace(0, 1, BINS + 1, target.options());
    auto cdf = torch::erf((edges - target.unsqueeze(1)) / (0.75 / BINS * std::sqrt(2.0)));
    auto p = cdf.slice(1, 1) - cdf.slice(1, 0, BINS);
    return -(p / p.sum(1, true) * logits.to(torch::kFloat).log_softmax(1)).sum(1).mean();
}

struct AdamW {
    const double B1 = 0.9, B2 = 0.95, EPS = 1e-8, WD = 0.01;
    torch::Tensor p, g, m, r, c, decay;
    double scale = 4096;
    int t = 0;

    AdamW(ValueNet& net) {
        int64_t n = 0, at = 0;
        for (auto& q : net->parameters()) n += q.numel();
        auto o = torch::TensorOptions().dtype(torch::kHalf).device(torch::kCUDA);
        p = torch::empty({n}, o), g = torch::zeros({n}, o), m = torch::zeros({n}, o), r = torch::zeros({n}, o), c = torch::zeros({n}, o);
        decay = torch::zeros({n}, o.dtype(torch::kFloat));
        torch::NoGradGuard no_grad;
        for (auto& kv : net->named_parameters()) {
            auto& name = kv.key();
            auto q = kv.value();
            int64_t k = q.numel();
            p.slice(0, at, at + k).copy_(q.flatten());
            q.set_data(p.slice(0, at, at + k).view_as(q));
            q.mutable_grad() = g.slice(0, at, at + k).view_as(q);
            decay.slice(0, at, at + k).fill_(name.find("norm") == std::string::npos && name != "pos" && name.find("attn_bias") == std::string::npos);
            at += k;
        }
    }

    void rescale(double f) {
        scale *= f;
        m.mul_(f), r.mul_(f);
    }

    void step(double lr) {
        torch::NoGradGuard no_grad;
        double top = g.abs().max().item<double>();
        if (!std::isfinite(top)) return rescale(1.0 / 16);
        t++;
        double bc1 = 1 - std::pow(B1, t), bc2 = 1 - std::pow(B2, t);
        auto gf = g.to(torch::kFloat);
        auto mf = m.to(torch::kFloat).lerp_(gf, 1 - B1);
        auto rf = (r.to(torch::kFloat).square() * B2 + gf.square() * (1 - B2)).sqrt();
        m.copy_(mf);
        r.copy_(rf);
        auto pf = p.to(torch::kFloat);
        auto u = mf / bc1 / (rf / std::sqrt(bc2) + EPS * scale) * -lr - decay * pf * (lr * WD) + c.to(torch::kFloat);
        auto n = (pf + u).to(torch::kHalf);
        c.copy_(u - (n.to(torch::kFloat) - pf));
        p.copy_(n);
        rescale(std::min(2.0, std::exp2(13 - std::floor(std::log2(top)))));
    }
};

void copy(ValueNet& dst, ValueNet& src) {
    torch::NoGradGuard no_grad;
    auto d = dst->parameters(), s = src->parameters();
    for (size_t i = 0; i < d.size(); i++) d[i].copy_(s[i]);
}

void save(ValueNet& net, const std::string& path) {
    std::string header = "{";
    std::vector<torch::Tensor> data;
    size_t offset = 0;
    for (auto& kv : net->named_parameters()) {
        auto t = kv.value().detach().to(torch::kCPU).contiguous();
        std::string shape;
        for (auto d : t.sizes()) shape += (shape.empty() ? "" : ",") + std::to_string(d);
        header += (offset ? "," : "") + std::string("\"") + kv.key() + "\":{\"dtype\":\"F16\",\"shape\":[" + shape +
                  "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + t.nbytes()) + "]}";
        offset += t.nbytes();
        data.push_back(t);
    }
    header += "}";
    header.resize((header.size() + 7) / 8 * 8, ' ');
    uint64_t size = header.size();
    std::ofstream out(path + ".tmp", std::ios::binary);
    out.write((char*)&size, 8).write(header.data(), size);
    for (auto& t : data) out.write((char*)t.data_ptr(), t.nbytes());
    out.close();
    std::rename((path + ".tmp").c_str(), path.c_str());
}

void load(ValueNet& net, const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::string file((std::istreambuf_iterator<char>(in)), {});
    uint64_t size = *(uint64_t*)file.data();
    std::string header = file.substr(8, size);
    torch::NoGradGuard no_grad;
    for (auto& kv : net->named_parameters()) {
        auto at = header.find("data_offsets\":[", header.find("\"" + kv.key() + "\"")) + 15;
        auto data = file.data() + 8 + size + std::stoull(header.substr(at));
        kv.value().copy_(torch::from_blob((void*)data, kv.value().sizes(), torch::kHalf));
    }
}
