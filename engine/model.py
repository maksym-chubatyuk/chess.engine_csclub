from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

PIECES = "PNBRQKpnbrqk"
BATCH = 1024
WEIGHTS = Path(__file__).resolve().parent.parent / "weights.safetensors"


def square(name):
    return (int(name[1]) - 1) * 8 + "abcdefgh".index(name[0])


def encode(fen):
    board, turn, castling, ep, *rest = fen.split()
    codes = np.zeros(64, np.int64)
    rank, file = 7, 0
    for c in board:
        if c == "/":
            rank, file = rank - 1, 0
        elif c.isdigit():
            file += int(c)
        else:
            codes[rank * 8 + file] = PIECES.index(c) + 1
            file += 1
    white = turn == "w"
    if not white:
        codes = codes.reshape(8, 8)[::-1].reshape(64)
        codes = np.where(codes > 6, codes - 6, np.where(codes > 0, codes + 6, 0))
    own, opp = ("KQ", "kq") if white else ("kq", "KQ")
    for right, sq, rook, mark in ((own[0], 7, 4, 14), (own[1], 0, 4, 14), (opp[0], 63, 10, 15), (opp[1], 56, 10, 15)):
        if right in castling and codes[sq] == rook:
            codes[sq] = mark
    if ep != "-":
        e = square(ep) ^ (0 if white else 56)
        if (e % 8 > 0 and codes[e - 9] == 1) or (e % 8 < 7 and codes[e - 7] == 1):
            codes[e] = 13
    return codes, min(int(rest[0]) if rest else 0, 100) / 100


def rms(x, w):
    return F.rms_norm(x, (x.shape[-1],), w, 1e-6)


class Net:
    def __init__(self, path=WEIGHTS):
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.dtype = torch.float32 if self.device == "cpu" else torch.float16
        self.w = {k: v.to(self.device, self.dtype) for k, v in load_file(path).items()}
        self.layers = sum(k.endswith("_qkv") for k in self.w)
        self.heads = self.w["l0_bias"].shape[0]
        bins = self.w["value_out"].shape[0] // 2
        self.centers = (torch.arange(bins, device=self.device, dtype=torch.float32) + 0.5) / bins

    def forward(self, codes, halfmoves):
        w, b = self.w, codes.shape[0]
        x = w["embed"].t()[codes] + w["pos"] + halfmoves.view(b, 1, 1) * w["halfmove"]
        for i in range(self.layers):
            n = f"l{i}_"
            h = rms(x, w[n + "norm1"])
            s = rms(F.silu(F.linear(F.linear(h, w[n + "smol_token"]).flatten(1), w[n + "smol_fc"])), w[n + "smol_norm1"])
            s = rms(F.linear(s, w[n + "smol_gen"]).view(b, self.heads, -1), w[n + "smol_norm2"])
            bias = F.linear(s, w["smol_out"]).view(b, self.heads, 64, 64) + w[n + "bias"]
            q, k, v = F.linear(h, w[n + "qkv"]).view(b, 64, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
            x = x + F.linear(a.transpose(1, 2).reshape(b, 64, -1), w[n + "proj"])
            gate, up = F.linear(rms(x, w[n + "norm2"]), w[n + "gate_up"]).chunk(2, -1)
            x = x + F.linear(F.silu(gate) * up, w[n + "down"])
        x = rms(x, w["norm"])
        q = F.linear(x, w["policy_q"])
        policy = (q / q.shape[-1] ** 0.5 @ F.linear(x, w["policy_k"]).transpose(1, 2)).flatten(1)
        v = F.silu(F.linear(F.linear(x, w["value_token"]).flatten(1), w["value_fc"]) + w["value_fc_bias"])
        value = (F.linear(v, w["value_out"]) + w["value_out_bias"]).view(b, 2, -1)[:, 0]
        return policy.float(), value.float().softmax(-1) @ self.centers

    @torch.inference_mode()
    def evaluate(self, fens, moves):
        out = []
        for i in range(0, len(fens), BATCH):
            encoded = [encode(f) for f in fens[i : i + BATCH]]
            codes = torch.from_numpy(np.stack([c for c, _ in encoded])).to(self.device)
            halfmoves = torch.tensor([h for _, h in encoded], device=self.device, dtype=self.dtype)
            policy, win = self.forward(codes, halfmoves)
            policy, win = policy.cpu().numpy(), win.cpu().tolist()
            for j, fen in enumerate(fens[i : i + BATCH]):
                flip = 0 if fen.split()[1] == "w" else 56
                logits = policy[j, [(square(m[:2]) ^ flip) + 64 * (square(m[2:4]) ^ flip) for m in moves[i + j]]]
                p = np.exp(logits - logits.max())
                out.append((win[j], (p / p.sum()).tolist()))
        return out
