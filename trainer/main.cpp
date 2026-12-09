#include <chrono>
#include <cstdio>
#include <filesystem>
#include <numeric>
#include <random>

#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>

#include "model.h"
#include "record.h"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

const std::string WEIGHTS = "../weights.safetensors", CHECKPOINT = "checkpoint.bin";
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
    torch::Tensor p, g, m, r, c, decay, state;

    AdamW(Net& net) {
        int64_t n = 0, at = 0;
        for (auto& q : net->parameters()) n += q.numel();
        TORCH_CHECK(n % 8 == 0);
        auto o = torch::TensorOptions().dtype(torch::kHalf).device(DEVICE);
        p = torch::empty({n}, o), g = torch::zeros({n}, o), m = torch::zeros({n}, o), r = torch::zeros({n}, o), c = torch::zeros({n}, o);
        decay = torch::zeros({n}, o.dtype(torch::kUInt8));
        state = torch::tensor({4096.0f, 0.0f, 0.0f, 0.0f}).to(DEVICE);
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

    void step() { adamw(p.data_ptr(), g.data_ptr(), m.data_ptr(), r.data_ptr(), c.data_ptr(), decay.data_ptr(), p.numel(), state.data_ptr<float>(), stream()); }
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
    Model model{BATCH};
    Net net = model.net;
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
        auto st = opt.state.cpu();
        at.scale = st[0].item<float>(), at.t = st[1].item<float>(), snap_at = at;
        auto s = state();
        for (size_t i = 0; i < s.size(); i++) snap[i].copy_(s[i]);
        snapped = Clock::now();
        if (snapped - saved >= std::chrono::hours(1)) save();
    }

    void tick() {
        if (Clock::now() - snapped >= std::chrono::minutes(1)) snapshot();
    }

    void restore() {
        at = snap_at;
        torch::NoGradGuard no_grad;
        opt.state.copy_(torch::tensor({(float)at.scale, (float)at.t, 0.0f, 0.0f}));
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

int main() {
    TORCH_CHECK(fs::exists("data/ready"), "no data yet, run: make data/ready");
    auto side = at::cuda::getStreamFromPool();
    c10::cuda::CUDAStreamGuard guard(side);
    Run run;
    if (fs::exists(CHECKPOINT)) run.load();
    auto& at = run.at;
    std::vector<int> order(SHARDS);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), std::mt19937_64(0));
    int64_t total = 0;
    for (int k = 0; k < SHARDS; k++) total += fs::file_size(shard(k)) / sizeof(Record) / BATCH;
    int loaded = -1;
    torch::Tensor data, perm, batch = torch::empty({BATCH, (int64_t)sizeof(Record)}, torch::TensorOptions().dtype(torch::kUInt8).device(DEVICE)), stats;
    at::cuda::CUDAGraph graph;
    int warm = 0;
    auto train = [&] {
        stats = run.model.step(batch, run.opt.state);
        run.opt.step();
    };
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
        at::index_select_out(batch, data, 0, perm.slice(0, at.offset, at.offset + BATCH));
        run.opt.state.slice(0, 3).fill_(lr);
        if (warm == 3) graph.capture_begin(), train(), graph.capture_end();
        if (warm++ < 3) train();
        else graph.replay();
        auto h = stats.cpu();
        auto s = h.data_ptr<float>();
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
