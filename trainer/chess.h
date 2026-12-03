#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

enum { EMPTY, PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING };

const int N[8][2] = {{1, 2}, {2, 1}, {-1, 2}, {-2, 1}, {1, -2}, {2, -1}, {-1, -2}, {-2, -1}};
const int D[8][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}};

struct Move { int from, to; };

struct Board {
    std::array<int8_t, 64> sq{};
    bool white = true;
    int castle = 0;
    int ep = -1;
    int halfmove = 0;
};

inline Board from_fen(const std::string& fen) {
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
    b.ep = ep == "-" ? -1 : (ep[1] - '1') * 8 + ep[0] - 'a';
    return b;
}

inline Board start() { return from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0"); }

inline bool on(int r, int f) { return r >= 0 && r < 8 && f >= 0 && f < 8; }

inline bool attacked(const Board& b, int s, bool by_white) {
    int sign = by_white ? 1 : -1, r = s / 8, f = s % 8;
    auto is = [&](int rr, int ff, int p) { return on(rr, ff) && b.sq[rr * 8 + ff] == p * sign; };
    if (is(r - sign, f - 1, PAWN) || is(r - sign, f + 1, PAWN)) return true;
    for (auto& d : N) if (is(r + d[0], f + d[1], KNIGHT)) return true;
    for (auto& d : D) if (is(r + d[0], f + d[1], KING)) return true;
    for (int i = 0; i < 8; i++) {
        int rr = r + D[i][0], ff = f + D[i][1];
        while (on(rr, ff) && !b.sq[rr * 8 + ff]) rr += D[i][0], ff += D[i][1];
        if (is(rr, ff, QUEEN) || is(rr, ff, i < 4 ? ROOK : BISHOP)) return true;
    }
    return false;
}

inline int king(const Board& b, bool white) {
    return std::find(b.sq.begin(), b.sq.end(), white ? KING : -KING) - b.sq.begin();
}

inline bool in_check(const Board& b) { return attacked(b, king(b, b.white), !b.white); }

inline Board make(Board b, Move m) {
    int sign = b.white ? 1 : -1, p = b.sq[m.from] * sign;
    b.halfmove = p == PAWN || b.sq[m.to] ? 0 : b.halfmove + 1;
    if (p == PAWN && m.to == b.ep) b.sq[m.to - 8 * sign] = 0;
    if (p == KING && std::abs(m.to - m.from) == 2) std::swap(b.sq[m.to > m.from ? m.from + 3 : m.from - 4], b.sq[(m.from + m.to) / 2]);
    b.sq[m.to] = p == PAWN && (m.to < 8 || m.to >= 56) ? QUEEN * sign : b.sq[m.from];
    b.sq[m.from] = 0;
    b.ep = p == PAWN && std::abs(m.to - m.from) == 16 ? (m.from + m.to) / 2 : -1;
    for (int s : {m.from, m.to}) b.castle &= ~(s == 0 ? 2 : s == 7 ? 1 : s == 56 ? 8 : s == 63 ? 4 : s == 4 ? 3 : s == 60 ? 12 : 0);
    b.white = !b.white;
    return b;
}

inline std::vector<Move> legal(const Board& b) {
    std::vector<Move> moves;
    int sign = b.white ? 1 : -1;
    auto add = [&](int from, int to) {
        Board n = make(b, {from, to});
        if (!attacked(n, king(n, b.white), !b.white)) moves.push_back({from, to});
    };
    for (int s = 0; s < 64; s++) {
        int p = b.sq[s] * sign, r = s / 8, f = s % 8;
        if (p <= 0) continue;
        if (p == PAWN) {
            int t = s + 8 * sign;
            if (!b.sq[t]) {
                add(s, t);
                if (r == (b.white ? 1 : 6) && !b.sq[t + 8 * sign]) add(s, t + 8 * sign);
            }
            for (int df : {-1, 1})
                if (on(r, f + df) && (b.sq[t + df] * sign < 0 || t + df == b.ep)) add(s, t + df);
        } else if (p == KNIGHT || p == KING) {
            for (auto& d : p == KNIGHT ? N : D)
                if (on(r + d[0], f + d[1]) && b.sq[s + d[0] * 8 + d[1]] * sign <= 0) add(s, s + d[0] * 8 + d[1]);
        } else {
            for (int i = p == BISHOP ? 4 : 0; i < (p == ROOK ? 4 : 8); i++)
                for (int rr = r + D[i][0], ff = f + D[i][1]; on(rr, ff); rr += D[i][0], ff += D[i][1]) {
                    if (b.sq[rr * 8 + ff] * sign > 0) break;
                    add(s, rr * 8 + ff);
                    if (b.sq[rr * 8 + ff]) break;
                }
        }
    }
    int base = b.white ? 0 : 56;
    if (b.castle & (b.white ? 1 : 4) && !b.sq[base + 5] && !b.sq[base + 6] &&
        !attacked(b, base + 4, !b.white) && !attacked(b, base + 5, !b.white))
        add(base + 4, base + 6);
    if (b.castle & (b.white ? 2 : 8) && !b.sq[base + 1] && !b.sq[base + 2] && !b.sq[base + 3] &&
        !attacked(b, base + 4, !b.white) && !attacked(b, base + 3, !b.white))
        add(base + 4, base + 2);
    return moves;
}

inline Move san(const Board& b, std::string s) {
    while (!s.empty() && std::string("+#?!").find(s.back()) != std::string::npos) s.pop_back();
    if (s.size() < 2) return {-1, -1};
    int p = PAWN, to;
    if (s == "O-O" || s == "O-O-O") p = KING, to = king(b, b.white) + (s == "O-O" ? 2 : -2);
    else {
        if (s.find('=') != std::string::npos) {
            if (s.back() != 'Q') return {-1, -1};
            s.resize(s.find('='));
        }
        if (isupper(s[0])) p = std::string("PNBRQK").find(s[0]) + 1, s.erase(0, 1);
        to = (s[s.size() - 1] - '1') * 8 + s[s.size() - 2] - 'a';
        s.resize(s.size() - 2);
    }
    for (Move m : legal(b)) {
        if (m.to != to || std::abs(b.sq[m.from]) != p) continue;
        bool ok = true;
        for (char c : s) ok &= c >= 'a' && c <= 'h' ? m.from % 8 == c - 'a' : c >= '1' && c <= '8' ? m.from / 8 == c - '1' : true;
        if (ok) return m;
    }
    return {-1, -1};
}

struct Record {
    uint8_t sq[64];
    uint8_t castle, ep, halfmove, pad;
    float target;
};

inline Record encode(const Board& b, float target) {
    Record r{};
    int flip = b.white ? 0 : 56, sign = b.white ? 1 : -1;
    for (int s = 0; s < 64; s++) {
        int p = b.sq[s] * sign;
        r.sq[s ^ flip] = p > 0 ? p : p < 0 ? 6 - p : 0;
    }
    int white = b.castle & 3, black = b.castle >> 2;
    r.castle = b.white ? white | black << 2 : black | white << 2;
    r.ep = b.ep < 0 ? 64 : b.ep ^ flip;
    r.halfmove = std::min(b.halfmove, 100);
    r.target = target;
    return r;
}
