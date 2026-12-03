#!/bin/sh
cd "$(dirname "$0")"
mkdir -p data
for url in https://database.lichess.org/lichess_db_eval.jsonl.zst $(curl -s https://database.lichess.org/standard/list.txt | head -4); do
    curl -sSL -C - -o "data/$(basename "$url")" "$url" &
done
wait
