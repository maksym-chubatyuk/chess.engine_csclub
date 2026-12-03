#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <future>
#include <numeric>
#include <random>
#include <thread>

#include "chess.h"
#include "model.h"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

const std::string WEIGHTS = "weights.safetensors";
const int64_t DATA_BYTES = 350'000'000'000;
const int SHARDS = 256, SKIP_PLIES = 10, BATCH = 1024, CHUNK = 4096;
const double LR1 = 5e-4, LR2 = 1e-4;
const int WARMUP1 = 2000, WARMUP2 = 100;
const int GAMES = 1024, STEPS = 1000, ARENA = 256, MAX_PLIES = 400, BUFFER = 2000000;
const double TAU = 0.03, WIN = 0.55;

std::mt19937_64 rng{std::random_device{}()};

template <class... A> std::string fmt(const char* f, A... a) {
    char s[256];
    snprintf(s, sizeof s, f, a...);
    return s;
}

void show(const std::string& s, Clock::time_point t0) {
    int t = std::chrono::duration_cast<std::chrono::seconds>(Clock::now() - t0).count();
    printf("\r\033[K%s  %02d:%02d:%02d", s.c_str(), t / 3600, t / 60 % 60, t % 60);
    fflush(stdout);
}

std::string shard(int i) { return fmt("data/shard_%03d.bin", i); }

std::vector<Record> read(const std::string& path) {
    std::vector<Record> r(fs::file_size(path) / sizeof(Record));
    std::ifstream(path, std::ios::binary).read((char*)r.data(), r.size() * sizeof(Record));
    return r;
}

void parallel(int n, const std::function<void(int)>& f) {
    std::vector<std::thread> threads;
    int k = std::thread::hardware_concurrency();
    for (int w = 0; w < k; w++) threads.emplace_back([&, w] { for (int i = w; i < n; i += k) f(i); });
    for (auto& t : threads) t.join();
}

torch::Tensor gpu(const Record* r, int64_t n) {
    return torch::from_blob((void*)r, {n, (int64_t)sizeof(Record)}, torch::kUInt8).to(torch::kCUDA);
}

double lr_at(int64_t step, int64_t total, double peak, int64_t warmup) {
    if (step < warmup) return peak * (step + 1) / warmup;
    return peak * 0.5 * (1 + std::cos(M_PI * (step - warmup) / (total - warmup)));
}

float train_step(ValueNet& net, AdamW& opt, const torch::Tensor& x, double lr) {
    opt.g.zero_();
    auto loss = hl_gauss(net->forward(tokens(x)), targets(x));
    (loss * opt.scale).backward();
    opt.step(lr);
    float l = loss.item<float>();
    TORCH_CHECK(std::isfinite(l), "loss is not finite");
    return l;
}

std::vector<float> value(ValueNet& net, const std::vector<Record>& r) {
    torch::NoGradGuard no_grad;
    auto centers = (torch::arange(BINS, torch::kCUDA).to(torch::kFloat) + 0.5) / BINS;
    std::vector<float> out;
    for (size_t i = 0; i < r.size(); i += CHUNK) {
        auto v = net->forward(tokens(gpu(&r[i], std::min<size_t>(CHUNK, r.size() - i)))).to(torch::kFloat).softmax(1).matmul(centers).cpu();
        out.insert(out.end(), v.data_ptr<float>(), v.data_ptr<float>() + v.numel());
    }
    return out;
}

double win(double cp) { return 1 / (1 + std::exp(-0.00368208 * cp)); }

void eval_line(const std::string& s, auto& write) {
    size_t best = 0;
    int depth = -1;
    for (auto p = s.find("\"pvs\""); p != std::string::npos; p = s.find("\"pvs\"", p + 1)) {
        int d = atoi(&s[s.find("\"depth\":", p) + 8]);
        if (d > depth) depth = d, best = p;
    }
    if (depth < 0) return;
    auto f = s.find("\"fen\":\"") + 7, cp = s.find("\"cp\":", best), mate = s.find("\"mate\":", best);
    Board b = from_fen(s.substr(f, s.find('"', f) - f));
    if (!legal(b).empty()) write(b, cp < mate ? win(atof(&s[cp + 5])) : atoi(&s[mate + 7]) > 0);
}

void game_line(const std::string& s, auto& write) {
    std::istringstream in(s);
    Board b = start();
    double pending = -1;
    int ply = 0;
    for (std::string t; in >> t;) {
        if (t == "{") {
            for (std::string c; in >> c && c != "}";)
                if (c == "[%eval" && in >> c && ply >= SKIP_PLIES) pending = c[0] == '#' ? atoi(&c[1]) > 0 : win(100 * atof(c.c_str()));
            continue;
        }
        if (isdigit(t[0])) {
            if (t.back() == '.') continue;
            return;
        }
        Move m = san(b, t);
        if (m.from < 0) return;
        if (pending >= 0) write(b, pending);
        b = make(b, m);
        ply++;
        pending = -1;
    }
}

std::vector<std::string> lines(FILE* in, bool eval) {
    std::vector<std::string> v;
    char* line = nullptr;
    size_t cap = 0;
    while (v.size() < 100000 && getline(&line, &cap, in) > 0)
        if (eval || (std::string_view(line).starts_with("1. ") && strstr(line, "[%eval"))) v.emplace_back(line);
    free(line);
    return v;
}

void prepare() {
    if (fs::exists("data/ready")) return;
    std::vector<std::string> files;
    int64_t budget = DATA_BYTES, n = 0;
    for (auto& e : fs::directory_iterator("data"))
        if (e.path().extension() == ".zst") files.push_back(e.path()), budget -= e.file_size();
    std::sort(files.rbegin(), files.rend());
    std::stable_partition(files.begin(), files.end(), [](auto& f) { return f.find("_eval") != std::string::npos; });
    std::vector<std::ofstream> out;
    for (int i = 0; i < SHARDS; i++) out.emplace_back(shard(i), std::ios::binary);
    auto t0 = Clock::now();
    for (auto& file : files) {
        bool eval = file.find("_eval") != std::string::npos;
        FILE* in = popen(("zstd -dc " + file).c_str(), "r");
        for (auto batch = lines(in, eval); !batch.empty() && n * (int64_t)sizeof(Record) < budget;) {
            auto next = std::async(std::launch::async, lines, in, eval);
            std::vector<std::vector<Record>> recs(batch.size());
            parallel(batch.size(), [&](int i) {
                auto write = [&](const Board& b, double white) { recs[i].push_back(encode(b, b.white ? white : 1 - white)); };
                eval ? eval_line(batch[i], write) : game_line(batch[i], write);
            });
            for (auto& v : recs)
                for (auto& r : v) out[rng() % SHARDS].write((char*)&r, sizeof r), n++;
            show(fmt("preparing data  %.0fM positions", n / 1e6), t0);
            batch = next.get();
        }
        pclose(in);
    }
    for (auto& o : out) o.close();
    std::ofstream("data/ready");
    printf("\n");
}

double status(const Board& b, const std::vector<Board>& history) {
    if (legal(b).empty()) return in_check(b) ? !b.white : 0.5;
    int reps = std::count_if(history.begin(), history.end(), [&](const Board& h) {
        return h.sq == b.sq && h.white == b.white && h.castle == b.castle && h.ep == b.ep;
    });
    return b.halfmove >= 100 || reps >= 2 || history.size() >= MAX_PLIES ? 0.5 : -1;
}

std::vector<double> play(int n, ValueNet a, ValueNet b, std::vector<Record>* out, const std::function<void()>& tick) {
    ValueNet nets[2] = {a, b};
    std::vector<std::vector<Board>> games(n, {start()});
    std::vector<double> result(n, -1);
    for (int active = n; active; tick()) {
        std::vector<std::vector<Board>> kids(n);
        std::vector<std::vector<double>> score(n), done(n);
        std::vector<Record> ask[2];
        std::vector<std::pair<int, int>> at[2];
        parallel(n, [&](int i) {
            if (result[i] >= 0) return;
            const Board& now = games[i].back();
            for (Move m : legal(now)) {
                Board c = make(now, m);
                double st = status(c, games[i]);
                kids[i].push_back(c);
                done[i].push_back(st);
                score[i].push_back(st < 0 ? 0 : now.white ? st : 1 - st);
            }
        });
        for (int i = 0; i < n; i++)
            for (size_t j = 0; j < kids[i].size(); j++) {
                if (done[i][j] >= 0) continue;
                int k = (i % 2 == 0) != games[i].back().white;
                ask[k].push_back(encode(kids[i][j], 0));
                at[k].push_back({i, (int)j});
            }
        for (int k = 0; k < 2; k++) {
            auto v = value(nets[k], ask[k]);
            for (size_t j = 0; j < v.size(); j++) score[at[k][j].first][at[k][j].second] = 1 - v[j];
        }
        for (int i = 0; i < n; i++) {
            if (result[i] >= 0) continue;
            double top = *std::max_element(score[i].begin(), score[i].end());
            std::vector<double> w;
            for (double s : score[i]) w.push_back(std::exp((s - top) / TAU));
            int j = std::discrete_distribution<int>(w.begin(), w.end())(rng);
            games[i].push_back(kids[i][j]);
            if (done[i][j] < 0) continue;
            result[i] = done[i][j];
            active--;
            if (out)
                for (size_t p = 0; p + 1 < games[i].size(); p++)
                    out->push_back(encode(games[i][p], games[i][p].white ? result[i] : 1 - result[i]));
        }
    }
    return result;
}

// stage 1
void stage1(ValueNet& net, AdamW& opt) {
    std::vector<int> order(SHARDS);
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    int64_t total = 0, step = 0;
    for (int i = 0; i < SHARDS; i++) total += fs::file_size(shard(i)) / sizeof(Record) / BATCH;
    float loss = 0;
    auto t0 = Clock::now();
    for (int i : order) {
        auto r = read(shard(i));
        std::shuffle(r.begin(), r.end(), rng);
        auto data = gpu(r.data(), r.size());
        for (int64_t j = 0; j + BATCH <= data.size(0); j += BATCH, step++) {
            float l = train_step(net, opt, data.slice(0, j, j + BATCH), lr_at(step, total, LR1, WARMUP1));
            loss = step ? 0.99 * loss + 0.01 * l : l;
            if (step % 10) continue;
            int done = 30 * step / total;
            show(fmt("stage 1  [%s%s] %5.1f%%  loss %.4f", std::string(done, '#').c_str(), std::string(30 - done, '.').c_str(),
                     100.0 * step / total, loss), t0);
        }
    }
    save(net, WEIGHTS);
    printf("\n");
}

// stage 2
void stage2(ValueNet& net, AdamW& opt) {
    ValueNet best;
    copy(best, net);
    std::vector<Record> buffer;
    size_t head = 0;
    int round = 1, best_round = 0;
    float loss = 0, arena = 0;
    auto t0 = Clock::now();
    auto ui = [&](const char* phase) {
        show(fmt("stage 2  round %d  %-9s  loss %.4f  arena %.0f%%  best round %d", round, phase, loss, 100 * arena, best_round), t0);
    };
    for (;; round++) {
        std::vector<Record> fresh;
        play(GAMES, best, best, &fresh, [&] { ui("self-play"); });
        for (auto& r : fresh) buffer.size() < BUFFER ? buffer.push_back(r) : void(buffer[head++ % BUFFER] = r);
        auto old = read(shard(rng() % SHARDS));
        std::vector<Record> batch(BATCH);
        for (int s = 0; s < STEPS; s++) {
            for (int j = 0; j < BATCH; j++) batch[j] = j < BATCH / 2 ? buffer[rng() % buffer.size()] : old[rng() % old.size()];
            float l = train_step(net, opt, gpu(batch.data(), BATCH), lr_at(s, STEPS, LR2, WARMUP2));
            loss = loss ? 0.99 * loss + 0.01 * l : l;
            ui("training");
        }
        auto result = play(ARENA, net, best, nullptr, [&] { ui("arena"); });
        arena = 0;
        for (int i = 0; i < ARENA; i++) arena += (i % 2 ? 1 - result[i] : result[i]) / ARENA;
        if (arena > WIN) copy(best, net), save(best, WEIGHTS), best_round = round;
    }
}

int main() {
    prepare();
    ValueNet net;
    AdamW opt(net);
    if (fs::exists(WEIGHTS)) load(net, WEIGHTS);
    else stage1(net, opt);
    stage2(net, opt);
}
