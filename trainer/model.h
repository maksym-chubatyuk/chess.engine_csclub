#pragma once
#include <ATen/cuda/CUDAContext.h>
#include <torch/torch.h>
#include <fstream>

const int SQUARES = 64, MOVES = SQUARES * SQUARES, CODES = 16, D_MODEL = 256, LAYERS = 13, HEADS = 8, HEAD_DIM = 32, FFN_HIDDEN = 768;
const int SMOL_TOKEN = 16, SMOL_HIDDEN = 128, SMOL_GEN = 128, POLICY_DIM = 256, VALUE_TOKEN = 32, VALUE_HIDDEN = 256, BINS = 128, SOURCES = 2;
const auto DEVICE = torch::kCUDA;

extern "C" {
void rms_fwd(const void* a, const void* b, void* sum, const void* w, void* y, int ldy, float* rstd, int rows, int dim, int act, cudaStream_t s);
void rms_bwd(const void* dy, const void* x, const float* rstd, const void* w, const void* res, void* dx, float* gw, int rows, int dim, int act, cudaStream_t s);
void swiglu(const void* gu, void* out, int rows, int f, cudaStream_t s);
void swiglu_bwd(const void* d, const void* gu, void* dgu, int rows, int f, cudaStream_t s);
void adamw(void* p, const void* g, void* m, void* r, void* c, const void* decay, int64_t n, float* st, cudaStream_t s);
}

using T = torch::Tensor;

cudaStream_t stream() { return at::cuda::getCurrentCUDAStream(); }
void* ptr(const T& t) { return t.defined() ? t.data_ptr() : nullptr; }

void wgrad(const T& p, const T& dy, const T& x) {
    T g = p.grad();
    if (dy.size(0) % 1024) at::mm_out(g, dy.t(), x);
    else at::sum_out(g, at::bmm(dy.view({-1, 1024, dy.size(1)}).transpose(1, 2), x.view({-1, 1024, x.size(1)})), 0);
}

struct Norm {
    T y, rstd, sum;
};

Norm rms(const T& a, const T& b, const T& w, int act = 0, T y = {}) {
    int dim = w.size(0), rows = a.numel() / dim;
    Norm n{y.defined() ? y : torch::empty({rows, dim}, a.options()), torch::empty({rows}, a.options().dtype(torch::kFloat))};
    if (b.defined()) n.sum = torch::empty({rows, dim}, a.options());
    rms_fwd(a.data_ptr(), ptr(b), ptr(n.sum), w.data_ptr(), n.y.data_ptr(), n.y.stride(0), n.rstd.data_ptr<float>(), rows, dim, act, stream());
    return n;
}

T rms_back(const T& dy, const T& x, const T& rstd, const T& w, const T& gw, const T& res = {}, int act = 0) {
    int dim = w.size(0), rows = x.numel() / dim;
    auto dx = torch::empty({rows, dim}, x.options());
    rms_bwd(dy.data_ptr(), x.data_ptr(), rstd.data_ptr<float>(), w.data_ptr(), ptr(res), dx.data_ptr(), gw.data_ptr<float>(), rows, dim, act, stream());
    return dx;
}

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
};
TORCH_MODULE(Net);

struct Saved {
    T x, h1, rstd1, st, a, rstd_s1, s1, gp, rstd_s2, s_aug, waug, qkv, bias, o, lse, seed, offset, xmid, h2, rstd2, gu, act;
};

struct Model {
    Net net;
    int64_t b;
    std::vector<Saved> sv{LAYERS};
    T acc, so_acc, facc, gtmp;
    std::vector<std::array<T, 4>> nacc;

    Model(int64_t batch) : b(batch) {
        at::globalContext().setAllowFP16AccumulationCuBLAS(true);
        auto f = torch::TensorOptions().dtype(torch::kFloat).device(DEVICE);
        acc = torch::zeros({LAYERS * (2 * D_MODEL + SMOL_HIDDEN + SMOL_GEN) + D_MODEL + MOVES * SMOL_GEN}, f);
        int64_t at = 0;
        auto take = [&](int64_t n) {
            at += n;
            return acc.slice(0, at - n, at);
        };
        for (int l = 0; l < LAYERS; l++) nacc.push_back({take(D_MODEL), take(SMOL_HIDDEN), take(SMOL_GEN), take(D_MODEL)});
        facc = take(D_MODEL), so_acc = take(MOVES * SMOL_GEN).view({MOVES, SMOL_GEN});
        gtmp = torch::empty({MOVES, SMOL_GEN + HEADS}, f);
        auto eye = torch::eye(HEADS, f.dtype(torch::kHalf)).repeat({b, 1});
        for (auto& s : sv) {
            s.s_aug = torch::cat({torch::zeros({b * HEADS, SMOL_GEN}, eye.options()), eye}, 1);
            s.waug = torch::empty({MOVES, SMOL_GEN + HEADS}, eye.options());
        }
    }

    T step(const T& r, const T& state) {
        torch::NoGradGuard no_grad;
        auto& n = *net;
        auto sq = r.slice(1, 0, 32).to(torch::kLong);
        auto u16 = [&](int i) { return r.select(1, i).to(torch::kLong) + r.select(1, i + 1).to(torch::kLong) * 256; };
        auto codes = torch::stack({sq.bitwise_and(15), sq.bitwise_right_shift(4)}, 2).view({-1});
        auto move = u16(34), source = r.select(1, 37).to(torch::kLong), hm = r.select(1, 36).to(torch::kHalf) / 100;
        acc.zero_();

        auto oh = torch::one_hot(codes, CODES).to(torch::kHalf);
        auto x = (oh.mm(n.embed.t()).view({b, SQUARES, D_MODEL}) + n.pos + hm.view({b, 1, 1}) * n.halfmove).view({-1, D_MODEL});
        auto nr = rms(x, {}, n.layers[0].norm1);
        sv[0].x = x, sv[0].h1 = nr.y, sv[0].rstd1 = nr.rstd;
        T xfin, xf, rstdf;
        for (int l = 0; l < LAYERS; l++) {
            auto& s = sv[l];
            auto& L = n.layers[l];
            s.st = s.h1.mm(L.smol_token.t()).view({b, -1});
            s.a = s.st.mm(L.smol_fc.t());
            nr = rms(s.a, {}, L.smol_norm1, 1);
            s.s1 = nr.y, s.rstd_s1 = nr.rstd;
            s.gp = s.s1.mm(L.smol_gen.t()).view({-1, SMOL_GEN});
            s.rstd_s2 = rms(s.gp, {}, L.smol_norm2, 0, s.s_aug.slice(1, 0, SMOL_GEN)).rstd;
            s.waug.slice(1, 0, SMOL_GEN).copy_(n.smol_out);
            s.waug.slice(1, SMOL_GEN).copy_(L.bias.view({HEADS, -1}).t());
            s.bias = s.s_aug.mm(s.waug.t()).view({b, HEADS, SQUARES, SQUARES});
            s.qkv = s.h1.mm(L.qkv.t());
            auto q = s.qkv.view({b, SQUARES, 3, HEADS, HEAD_DIM}).permute({2, 0, 3, 1, 4});
            std::tie(s.o, s.lse, s.seed, s.offset) = at::_scaled_dot_product_efficient_attention(q[0], q[1], q[2], s.bias, true);
            nr = rms(s.x, s.o.transpose(1, 2).reshape({-1, D_MODEL}).mm(L.proj.t()), L.norm2);
            s.xmid = nr.sum, s.h2 = nr.y, s.rstd2 = nr.rstd;
            s.gu = s.h2.mm(L.gate_up.t());
            s.act = torch::empty({s.gu.size(0), FFN_HIDDEN}, s.gu.options());
            swiglu(s.gu.data_ptr(), s.act.data_ptr(), s.gu.size(0), FFN_HIDDEN, stream());
            nr = rms(s.xmid, s.act.mm(L.down.t()), l + 1 < LAYERS ? n.layers[l + 1].norm1 : n.norm);
            if (l + 1 < LAYERS) sv[l + 1].x = nr.sum, sv[l + 1].h1 = nr.y, sv[l + 1].rstd1 = nr.rstd;
            else xfin = nr.sum, xf = nr.y, rstdf = nr.rstd;
        }

        auto pq = xf.mm(n.policy_q.t()).view({b, SQUARES, POLICY_DIM}), pk = xf.mm(n.policy_k.t()).view({b, SQUARES, POLICY_DIM});
        auto policy = at::bmm(pq, pk.transpose(1, 2)).mul_(1 / std::sqrt(POLICY_DIM)).view({b, MOVES});
        auto vt = xf.mm(n.value_token.t()).view({b, -1});
        auto vh = vt.mm(n.value_fc.t()) + n.value_fc_bias;
        auto va = torch::silu(vh);
        auto vo = (va.mm(n.value_out.t()) + n.value_out_bias).view({b, SOURCES, BINS});

        auto lp = policy.to(torch::kFloat).log_softmax(1);
        auto policy_loss = -lp.gather(1, move.view({-1, 1})).mean();
        auto idx = source.view({-1, 1, 1}).expand({-1, 1, BINS});
        auto lv = vo.gather(1, idx).squeeze(1).to(torch::kFloat).log_softmax(1);
        auto edges = torch::linspace(0, 1, BINS + 1, lv.options());
        auto cdf = torch::erf((edges - (u16(32).to(torch::kFloat) / 65535).unsqueeze(1)) / (0.75 / BINS * std::sqrt(2.0)));
        auto p = cdf.slice(1, 1) - cdf.slice(1, 0, BINS);
        p = p / p.sum(1, true);
        auto value_loss = -(p * lv).sum(1).mean();
        auto accuracy = (policy.argmax(1) == move).to(torch::kFloat).mean();

        auto k = state.slice(0, 0, 1) / b;
        auto dpol = lp.exp();
        dpol.scatter_add_(1, move.view({-1, 1}), torch::full({b, 1}, -1.0f, dpol.options()));
        auto dP = (dpol * (k / std::sqrt(POLICY_DIM))).to(torch::kHalf).view({b, SQUARES, SQUARES});
        auto dvo = torch::zeros({b, SOURCES, BINS}, vo.options());
        dvo.scatter_(1, idx, ((lv.exp() - p) * k).to(torch::kHalf).unsqueeze(1));
        dvo = dvo.view({b, -1});
        T g = n.value_out_bias.grad();
        at::sum_out(g, dvo, 0);
        wgrad(n.value_out, dvo, va);
        auto dvh = at::silu_backward(dvo.mm(n.value_out), vh);
        g = n.value_fc_bias.grad();
        at::sum_out(g, dvh, 0);
        wgrad(n.value_fc, dvh, vt);
        auto dvt = dvh.mm(n.value_fc).view({-1, VALUE_TOKEN});
        wgrad(n.value_token, dvt, xf);
        auto dpq = at::bmm(dP, pk).view({-1, POLICY_DIM}), dpk = at::bmm(dP.transpose(1, 2), pq).view({-1, POLICY_DIM});
        wgrad(n.policy_q, dpq, xf);
        wgrad(n.policy_k, dpk, xf);
        auto dxf = dpq.mm(n.policy_q);
        dxf.addmm_(dpk, n.policy_k);
        dxf.addmm_(dvt, n.value_token);
        auto dx = rms_back(dxf, xfin, rstdf, n.norm, facc);

        for (int l = LAYERS - 1; l >= 0; l--) {
            auto& s = sv[l];
            auto& L = n.layers[l];
            wgrad(L.down, dx, s.act);
            auto dgu = torch::empty_like(s.gu);
            swiglu_bwd(dx.mm(L.down).data_ptr(), s.gu.data_ptr(), dgu.data_ptr(), s.gu.size(0), FFN_HIDDEN, stream());
            wgrad(L.gate_up, dgu, s.h2);
            auto dxmid = rms_back(dgu.mm(L.gate_up), s.xmid, s.rstd2, L.norm2, nacc[l][3], dx);
            wgrad(L.proj, dxmid, s.o.transpose(1, 2).reshape({-1, D_MODEL}));
            auto q = s.qkv.view({b, SQUARES, 3, HEADS, HEAD_DIM}).unbind(2);
            auto [dq, dk, dv, db] = at::_efficient_attention_backward(dxmid.mm(L.proj).view({b, SQUARES, HEADS, HEAD_DIM}), q[0], q[1], q[2], s.bias, s.o.transpose(1, 2), {}, {}, SQUARES, SQUARES, s.lse, 0.0, s.seed, s.offset, 0, true, {}, {}, {}, true);
            TORCH_CHECK((char*)dk.data_ptr() == (char*)dq.data_ptr() + 2 * D_MODEL && dq.stride(1) == 3 * D_MODEL);
            auto dqkv = dq.as_strided({b * SQUARES, 3 * D_MODEL}, {3 * D_MODEL, 1});
            wgrad(L.qkv, dqkv, s.h1);
            auto dh1 = dqkv.mm(L.qkv);
            auto db2 = db.view({-1, MOVES});
            at::globalContext().setAllowFP16AccumulationCuBLAS(false);
            at::mm_out(gtmp, db2.t(), s.s_aug, torch::kFloat);
            at::globalContext().setAllowFP16AccumulationCuBLAS(true);
            so_acc.add_(gtmp.slice(1, 0, SMOL_GEN));
            L.bias.grad().view({HEADS, -1}).copy_(gtmp.slice(1, SMOL_GEN).t());
            auto dgp = rms_back(db2.mm(n.smol_out), s.gp, s.rstd_s2, L.smol_norm2, nacc[l][2]).view({b, -1});
            wgrad(L.smol_gen, dgp, s.s1);
            auto da = rms_back(dgp.mm(L.smol_gen), s.a, s.rstd_s1, L.smol_norm1, nacc[l][1], {}, 1);
            wgrad(L.smol_fc, da, s.st);
            auto dst = da.mm(L.smol_fc).view({-1, SMOL_TOKEN});
            wgrad(L.smol_token, dst, s.h1);
            dh1.addmm_(dst, L.smol_token);
            dx = rms_back(dh1, s.x, s.rstd1, L.norm1, nacc[l][0], dxmid);
        }

        wgrad(n.embed, dx, oh);
        g = n.pos.grad();
        at::sum_out(g, dx.view({b, SQUARES, D_MODEL}), 0);
        g = n.halfmove.grad();
        at::sum_out(g, at::mm(hm.view({1, b}), dx.view({b, -1})).view({SQUARES, D_MODEL}), 0);
        for (int l = 0; l < LAYERS; l++) {
            auto& L = n.layers[l];
            T ws[4] = {L.norm1, L.smol_norm1, L.smol_norm2, L.norm2};
            for (int i = 0; i < 4; i++) ws[i].grad().copy_(nacc[l][i]);
        }
        n.norm.grad().copy_(facc);
        n.smol_out.grad().copy_(so_acc);
        return torch::stack(std::vector<T>{value_loss, policy_loss, accuracy});
    }
};
