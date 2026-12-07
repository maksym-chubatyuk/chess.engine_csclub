#pragma once
#include <cstdint>
#include <cstdio>
#include <string>

const int SHARDS = 256;

struct Record {
    uint8_t sq[32];
    uint16_t value, move;
    uint8_t halfmove, source, pad[2];
};
static_assert(sizeof(Record) == 40);

inline std::string shard(int k) {
    char s[32];
    snprintf(s, sizeof s, "data/shard_%03d.bin", k);
    return s;
}
