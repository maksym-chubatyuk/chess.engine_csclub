#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <random>
#include <sstream>
#include <thread>
#include <vector>

#include "binpack/binpack.h"
#include "record.h"

namespace fs = std::filesystem;

const int FLUSH = 4096, PARSERS = 4;
const uint64_t KEEP = UINT64_MAX / 15, SEEN = 1ull << 28;

struct Board {
    std::array<int8_t, 64> sq{};
    bool white = true;
    int castle = 0, ep = -1, halfmove = 0;
};

Board from_fen(const std::string& fen) {
    Board b;
    std::istringstream in(fen);
    std::string placement, side, castle, ep;
    in >> placement >> side >> castle >> ep >> b.halfmove;
    int r = 7, f = 0;
    for (char c : placement) {
        if (c == '/') r--, f = 0;
        else if (isdigit(c)) f += c - '0';
        else {
            int p = std::string("pnbrqk").find(tolower(c)) + 1;
            b.sq[r * 8 + f++] = isupper(c) ? p : -p;
        }
    }
    b.white = side == "w";
    for (char c : castle) b.castle |= c == 'K' ? 1 : c == 'Q' ? 2 : c == 'k' ? 4 : c == 'q' ? 8 : 0;
    b.ep = ep.size() == 2 ? (ep[1] - '1') * 8 + ep[0] - 'a' : -1;
    return b;
}

Record encode(const Board& b, double value, int from, int to, int source) {
    Record r{};
    int flip = b.white ? 0 : 56, sign = b.white ? 1 : -1;
    uint8_t code[64];
    for (int s = 0; s < 64; s++) {
        int p = b.sq[s] * sign;
        code[s ^ flip] = p > 0 ? p : p < 0 ? 6 - p : 0;
    }
    int own = b.white ? b.castle & 3 : b.castle >> 2, opp = b.white ? b.castle >> 2 : b.castle & 3;
    if (own & 1 && code[7] == 4) code[7] = 14;
    if (own & 2 && code[0] == 4) code[0] = 14;
    if (opp & 1 && code[63] == 10) code[63] = 15;
    if (opp & 2 && code[56] == 10) code[56] = 15;
    if (b.ep >= 0) {
        int e = b.ep ^ flip;
        if ((e % 8 > 0 && code[e - 9] == 1) || (e % 8 < 7 && code[e - 7] == 1)) code[e] = 13;
    }
    for (int s = 0; s < 64; s++) r.sq[s / 2] |= code[s] << (s % 2 * 4);
    r.value = std::lround(std::clamp(value, 0.0, 1.0) * 65535);
    r.move = (from ^ flip) | (to ^ flip) << 6;
    r.halfmove = std::min(b.halfmove, 100);
    r.source = source;
    return r;
}

FILE* out[SHARDS];
std::mutex out_lock[SHARDS];
std::atomic<int64_t> kept[2];
std::vector<std::atomic<uint64_t>> seen(SEEN);
std::vector<double> q_of(65536);

bool first(const Record& r) {
    uint64_t h = 0, w[4];
    memcpy(w, r.sq, 32);
    for (auto x : w) {
        h = (h ^ x) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 29;
    }
    uint64_t bit = 1ull << (h & 63);
    return !(seen[(h >> 6) % SEEN].fetch_or(bit) & bit);
}

struct Writer {
    std::vector<Record> buf[SHARDS];
    std::mt19937_64 rng;
    int source;

    Writer(uint64_t seed, int source) : rng(seed), source(source) {}

    void flush(int k) {
        std::lock_guard g(out_lock[k]);
        fwrite(buf[k].data(), sizeof(Record), buf[k].size(), out[k]);
        kept[source] += buf[k].size();
        buf[k].clear();
    }

    void put(const Record& r) {
        int k = rng() % SHARDS;
        buf[k].push_back(r);
        if (buf[k].size() >= FLUSH) flush(k);
    }

    ~Writer() {
        for (int k = 0; k < SHARDS; k++) flush(k);
    }
};

void leela(std::string path, uint64_t seed) {
    FILE* pipe = popen(("zstd -dcqf --long=31 '" + path + "' | tar -xOf -").c_str(), "r");
    binpack::CompressedTrainingDataEntryReader in("/dev/fd/" + std::to_string(fileno(pipe)), std::ios::in | std::ios::binary);
    Writer w(seed, 0);
    std::mt19937_64 rng(seed);
    while (in.hasNext()) {
        auto e = in.next();
        if (rng() >= KEEP) continue;
        Board b;
        for (int s = 0; s < 64; s++) {
            auto pc = e.pos.pieceAt(chess::Square(s));
            if (pc != chess::Piece::none()) b.sq[s] = ((int)pc.type() + 1) * (pc.color() == chess::Color::White ? 1 : -1);
        }
        b.white = e.pos.sideToMove() == chess::Color::White;
        b.castle = (int)e.pos.castlingRights();
        b.ep = e.pos.epSquare() == chess::Square::none() ? -1 : (int)e.pos.epSquare();
        b.halfmove = e.pos.rule50Counter();
        int from = (int)e.move.from, to = (int)e.move.to;
        if (e.move.type == chess::MoveType::Castle) to = to > from ? from + 2 : from - 2;
        auto r = encode(b, (q_of[e.score + 32768] + 1) / 2, from, to, 0);
        if (first(r)) w.put(r);
    }
    pclose(pipe);
}

void lichess_line(const std::string& s, Writer& w) {
    size_t best = 0;
    int depth = -1;
    for (auto p = s.find("\"pvs\""); p != std::string::npos; p = s.find("\"pvs\"", p + 1)) {
        auto d = s.find("\"depth\":", p);
        if (d == std::string::npos) break;
        if (atoi(&s[d + 8]) > depth) depth = atoi(&s[d + 8]), best = p;
    }
    auto line = s.find("\"line\":\"", best);
    if (depth < 0 || line == std::string::npos || line + 12 > s.size() || s[line + 8] == '"') return;
    auto f = s.find("\"fen\":\"") + 7;
    Board b = from_fen(s.substr(f, s.find('"', f) - f));
    for (auto [bit, k, r] : {std::array{1, 4, 7}, {2, 4, 0}, {4, 60, 63}, {8, 60, 56}})
        if (b.castle & bit && (std::abs(b.sq[k]) != 6 || std::abs(b.sq[r]) != 4)) return;
    auto cp = s.find("\"cp\":", best), mate = s.find("\"mate\":", best);
    double white = cp < mate ? 1 / (1 + std::exp(-0.00368208 * atof(&s[cp + 5]))) : atoi(&s[mate + 7]) > 0;
    const char* m = &s[line + 8];
    int from = (m[1] - '1') * 8 + m[0] - 'a', to = (m[3] - '1') * 8 + m[2] - 'a';
    if (from < 0 || from > 63 || to < 0 || to > 63 || b.sq[from] * (b.white ? 1 : -1) <= 0) return;
    if (std::abs(b.sq[from]) == 6 && std::abs(to - from) > 2 && to / 8 == from / 8) to = from + (to > from ? 2 : -2);
    w.put(encode(b, b.white ? white : 1 - white, from, to, 1));
}

void lichess(FILE* in, std::mutex& lock, uint64_t seed) {
    Writer w(seed, 1);
    std::vector<std::string> batch;
    char* line = nullptr;
    size_t cap = 0;
    for (;;) {
        batch.clear();
        {
            std::lock_guard g(lock);
            for (int i = 0; i < FLUSH && getline(&line, &cap, in) > 0; i++) batch.emplace_back(line);
        }
        if (batch.empty()) break;
        for (auto& s : batch) lichess_line(s, w);
    }
    free(line);
}

int main() {
    if (fs::exists("data/ready")) return puts("data/ready exists, nothing to do"), 0;
    for (int s = 0; s < 65536; s++) {
        double lo = -1, hi = 1;
        for (int i = 0; i < 60; i++) {
            double m = (lo + hi) / 2;
            (660.6 * m / (1 - 0.9751875 * std::pow(m, 10)) < s - 32768 ? lo : hi) = m;
        }
        q_of[s] = (lo + hi) / 2;
    }
    for (int k = 0; k < SHARDS; k++) out[k] = fopen(shard(k).c_str(), "wb");
    std::vector<std::thread> threads;
    for (auto& e : fs::directory_iterator("data"))
        if (e.path().string().ends_with(".tar.zst")) threads.emplace_back(leela, e.path().string(), threads.size());
    FILE* evals = popen("zstd -dcqf data/lichess_db_eval.jsonl.zst", "r");
    std::mutex evals_lock;
    for (int i = 0; i < PARSERS; i++) threads.emplace_back(lichess, evals, std::ref(evals_lock), 1000 + i);
    std::atomic<bool> done = false;
    auto t0 = std::chrono::steady_clock::now();
    std::thread ui([&] {
        while (!done) {
            int t = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - t0).count();
            printf("\r\033[Kbuilding data  leela %.0fM  lichess %.0fM  %02d:%02d:%02d", kept[0] / 1e6, kept[1] / 1e6, t / 3600, t / 60 % 60, t % 60);
            fflush(stdout);
            std::this_thread::sleep_for(std::chrono::seconds(1));
        }
    });
    for (auto& t : threads) t.join();
    pclose(evals);
    for (auto f : out) fclose(f);
    done = true;
    ui.join();
    std::ofstream("data/ready");
    printf("\ndone: %ld positions\n", kept[0] + kept[1]);
}
