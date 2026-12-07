#!/bin/sh
cd "$(dirname "$0")"
mkdir -p data
for m in 01-jan 02-feb 03-mar 04-apr 05-may 06-jun 07-jul 08-aug 09-sep; do
    curl -sSL -C - -o "data/test80-2024-$m-2tb7p.tar.zst" "https://huggingface.co/datasets/linrock/test80-2024/resolve/main/test80-2024-$m-2tb7p.tar.zst" &
done
curl -sSL -C - -o data/lichess_db_eval.jsonl.zst https://database.lichess.org/lichess_db_eval.jsonl.zst &
wait
