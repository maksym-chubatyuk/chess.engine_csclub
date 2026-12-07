#include <chrono>
#include <cstdio>
#include <filesystem>
#include <numeric>
#include <random>

#include "model.h"
#include "record.h"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

const std::string WEIGHTS = "weights.safetensors", CHECKPOINT = "checkpoint.bin";
const int BATCH = 512, WARMUP = 2000;
const double LR = 5e-4;

template <class... A> std::string fmt(const char* f, A... a) {
    char s[256];
    snprintf(s, sizeof s, f, a...);
    return s;
}

std::string hms(double seconds) {
    int t = seconds;
    return fmt("%02d:%02d:%02d", t / 3600, t / 60 % 60, t % 60);
}

struct AdamW {
    const double B1 = 0.9, B2 = 0.95, EPS = 1e-8, WD = 0.1;
    torch::Tensor p, g, m, r, c, decay;
    double scale = 4096;
    int t = 0;

    AdamW(Net& net) {
        int64_t n = 0, at = 0;
        for (auto& q : net->parameters()) n += q.numel();
        auto o = torch::TensorOptions().dtype(torch::kHalf).device(DEVICE);
        p = torch::empty({n}, o), g = torch::zeros({n}, o), m = torch::zeros({n}, o), r = torch::zeros({n}, o), c = torch::zeros({n}, o);
        decay = torch::zeros({n}, o.dtype(torch::kFloat));
        torch::NoGradGuard no_grad;
        for (auto& kv : net->named_parameters()) {
            auto q = kv.value();
            int64_t k = q.numel();
            p.slice(0, at, at + k).copy_(q.flatten());
            q.set_data(p.slice(0, at, at + k).view_as(q));
            q.mutable_grad() = g.slice(0, at, at + k).view_as(q);
            decay.slice(0, at, at + k).fill_(q.dim() == 2 && kv.key() != "pos");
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

void save(Net& net, const std::string& path) {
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
    fs::rename(path + ".tmp", path);
}

struct Progress {
    int shard = 0, t = 0;
    int64_t offset = 0, step = 0;
    double scale = 0;
    float value_loss = 0, policy_loss = 0, accuracy = 0;
};

struct Run {
    Net net;
    AdamW opt{net};
    Progress at, snap_at;
    std::vector<torch::Tensor> snap;
    Clock::time_point snapped, saved = Clock::now();
    int64_t failed = -1;

    std::vector<torch::Tensor> state() { return {opt.p, opt.m, opt.r, opt.c}; }

    Run() {
        for (auto& x : state()) snap.push_back(torch::empty_like(x, torch::TensorOptions().device(torch::kCPU)));
        snapshot();
    }

    void snapshot() {
        at.t = opt.t, at.scale = opt.scale, snap_at = at;
        auto s = state();
        for (size_t i = 0; i < s.size(); i++) snap[i].copy_(s[i]);
        snapped = Clock::now();
        if (snapped - saved >= std::chrono::hours(1)) save();
    }

    void tick() {
        if (Clock::now() - snapped >= std::chrono::minutes(1)) snapshot();
    }

    void restore() {
        at = snap_at, opt.t = at.t, opt.scale = at.scale;
        torch::NoGradGuard no_grad;
        auto s = state();
        for (size_t i = 0; i < s.size(); i++) s[i].copy_(snap[i]);
    }

    void save() {
        std::ofstream out(CHECKPOINT + ".tmp", std::ios::binary);
        out.write((char*)&snap_at, sizeof snap_at);
        for (auto& x : snap) out.write((char*)x.data_ptr(), x.nbytes());
        out.close();
        fs::rename(CHECKPOINT + ".tmp", CHECKPOINT);
        ::save(net, WEIGHTS);
        saved = Clock::now();
    }

    void load() {
        std::ifstream in(CHECKPOINT, std::ios::binary);
        in.read((char*)&snap_at, sizeof snap_at);
        for (auto& x : snap) in.read((char*)x.data_ptr(), x.nbytes());
        restore();
    }

    void rollback() {
        TORCH_CHECK(at.step != failed, "loss is not finite again at step ", at.step);
        failed = at.step;
        restore();
    }
};

torch::Tensor hl_gauss(const torch::Tensor& logits, const torch::Tensor& target) {
    auto edges = torch::linspace(0, 1, BINS + 1, target.options());
    auto cdf = torch::erf((edges - target.unsqueeze(1)) / (0.75 / BINS * std::sqrt(2.0)));
    auto p = cdf.slice(1, 1) - cdf.slice(1, 0, BINS);
    return -(p / p.sum(1, true) * logits.to(torch::kFloat).log_softmax(1)).sum(1).mean();
}

std::vector<float> train_step(Net& net, AdamW& opt, const torch::Tensor& r, double lr) {
    auto sq = r.slice(1, 0, 32).to(torch::kLong);
    auto u16 = [&](int i) { return r.select(1, i).to(torch::kLong) + r.select(1, i + 1).to(torch::kLong) * 256; };
    auto codes = torch::stack({sq.bitwise_and(15), sq.bitwise_right_shift(4)}, 2).view({-1, SQUARES});
    auto move = u16(34), source = r.select(1, 37).to(torch::kLong);
    opt.g.zero_();
    auto [policy, value] = net->forward(codes, r.select(1, 36).to(torch::kHalf) / 100);
    auto v = value.gather(1, source.view({-1, 1, 1}).expand({-1, 1, BINS})).squeeze(1);
    auto value_loss = hl_gauss(v, u16(32).to(torch::kFloat) / 65535);
    auto policy_loss = torch::nn::functional::cross_entropy(policy.to(torch::kFloat), move);
    ((value_loss + policy_loss) * opt.scale).backward();
    opt.step(lr);
    auto s = torch::stack({value_loss, policy_loss, (policy.argmax(1) == move).to(torch::kFloat).mean()}).cpu();
    return {s[0].item<float>(), s[1].item<float>(), s[2].item<float>()};
}

int main() {
    TORCH_CHECK(fs::exists("data/ready"), "no data yet, run: make data/ready");
    Run run;
    if (fs::exists(CHECKPOINT)) run.load();
    auto& at = run.at;
    std::vector<int> order(SHARDS);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), std::mt19937_64(0));
    int64_t total = 0;
    for (int k = 0; k < SHARDS; k++) total += fs::file_size(shard(k)) / sizeof(Record) / BATCH;
    int loaded = -1;
    torch::Tensor data, perm;
    double rate = 0;
    while (at.shard < SHARDS) {
        auto t0 = Clock::now();
        if (at.shard != loaded) {
            auto path = shard(order[at.shard]);
            std::vector<Record> r(fs::file_size(path) / sizeof(Record));
            std::ifstream(path, std::ios::binary).read((char*)r.data(), r.size() * sizeof(Record));
            data = torch::from_blob(r.data(), {(int64_t)r.size(), (int64_t)sizeof(Record)}, torch::kUInt8).to(DEVICE, torch::kUInt8, false, true);
            perm = torch::randperm((int64_t)r.size(), at::make_generator<at::CPUGeneratorImpl>(at.shard)).to(DEVICE);
            loaded = at.shard;
        }
        if (at.offset + BATCH > data.size(0)) {
            at.offset = 0, at.shard++;
            continue;
        }
        double lr = LR * std::min(1.0, (at.step + 1.0) / WARMUP) * 0.5 * (1 + std::cos(M_PI * at.step / total));
        auto s = train_step(run.net, run.opt, data.index_select(0, perm.slice(0, at.offset, at.offset + BATCH)), lr);
        if (!std::isfinite(s[0] + s[1])) {
            run.rollback();
            continue;
        }
        double k = at.step ? 0.995 : 0;
        at.value_loss = k * at.value_loss + (1 - k) * s[0];
        at.policy_loss = k * at.policy_loss + (1 - k) * s[1];
        at.accuracy = k * at.accuracy + (1 - k) * s[2];
        at.offset += BATCH, at.step++;
        double dt = std::chrono::duration<double>(Clock::now() - t0).count();
        rate = rate ? 0.99 * rate + 0.01 * BATCH / dt : BATCH / dt;
        run.tick();
        if (at.step % 10) continue;
        int done = 30 * at.step / total;
        printf("\r\033[K[%s%s] %5.1f%%  value %.4f  policy %.4f  top-1 %.1f%%  %.0f pos/s  %s left", std::string(done, '#').c_str(),
               std::string(30 - done, '.').c_str(), 100.0 * at.step / total, at.value_loss, at.policy_loss, 100 * at.accuracy, rate,
               hms((total - at.step) * BATCH / rate).c_str());
        fflush(stdout);
    }
    run.snapshot();
    run.save();
    printf("\ndone, weights in %s\n", WEIGHTS.c_str());
}
