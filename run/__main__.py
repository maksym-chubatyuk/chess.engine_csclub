import random
import threading

import pygame
import pygame.freetype

from engine import Net, best_move
from validator import State

SIZE, PANEL, LINE = 80, 220, 26
WIDTH = 8 * SIZE + PANEL
LIGHT, DARK, PICKED, PREMOVE = (238, 238, 210), (118, 150, 86), (246, 246, 105), (130, 160, 210)
SOLID, HOLLOW = dict(zip("pnbrqk", "♟♞♝♜♛♚")), dict(zip("pnbrqk", "♙♘♗♖♕♔"))
FONTS = ["segoeuisymbol", "applesymbols", "dejavusans", "freeserif"]


def name(square):
    return "abcdefgh"[square[0]] + str(square[1] + 1)


def pieces(fen):
    rows = fen.split()[0].split("/")
    return {(f, 7 - r): c for r, row in enumerate(rows) for f, c in enumerate("".join("." * int(c) if c.isdigit() else c for c in row)) if c != "."}


def turn(state):
    return state.fen().split()[1]


def key(state):
    return " ".join(state.fen().split()[:4])


def result(state, history, me):
    status = state.status()
    if status == "checkmate":
        return "You lost" if turn(state) == me else "You won"
    if status == "stalemate":
        return "Draw by stalemate"
    if history.count(history[-1]) >= 3:
        return "Draw by repetition"
    if "draw" in state.get_legal_moves():
        return "Draw by 50 move rule"
    return ""


def main():
    me = None
    net = Net()
    state = State()
    history, moves = [key(state)], []
    picked = premove = None
    message, reply = "", []

    def think():
        position = state.copy()
        threading.Thread(target=lambda: reply.append(best_move(position, net)), daemon=True).start()

    def play(move):
        nonlocal message
        state.move_piece(move)
        moves.append(move)
        history.append(key(state))
        message = result(state, history, me)
        if not message and turn(state) != me:
            think()

    def find(start, end):
        return next((m for m in state.get_legal_moves() if m[:4] == name(start) + name(end) and m[4:] in ("", "q")), None)

    def flip(f, r):
        return (f, 7 - r) if me != "b" else (7 - f, r)

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, 8 * SIZE + 50))
    pygame.display.set_caption("Chess")
    paths = filter(None, map(pygame.font.match_font, FONTS + pygame.font.get_fonts()))
    glyphs = "".join(SOLID.values()) + "".join(HOLLOW.values())
    font = next(f for path in paths if None not in (f := pygame.freetype.Font(path, SIZE * 3 // 4)).get_metrics(glyphs))
    text, small = pygame.font.SysFont(None, 40), pygame.font.SysFont(None, 28)
    clock = pygame.time.Clock()
    while True:
        if reply:
            play(reply.pop())
            if premove and not message:
                move = find(*premove)
                if move:
                    play(move)
            premove = None
        board = pieces(state.fen())
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
            if event.type == pygame.MOUSEBUTTONDOWN and not me and event.pos[1] >= 8 * SIZE:
                me = ("w", "b", random.choice("wb"))[event.pos[0] * 3 // WIDTH]
                if me == "b":
                    think()
            elif event.type == pygame.MOUSEBUTTONDOWN and me and not message and event.pos[0] < 8 * SIZE and event.pos[1] < 8 * SIZE:
                square = flip(event.pos[0] // SIZE, event.pos[1] // SIZE)
                own = square in board and board[square].isupper() == (me == "w")
                if turn(state) == me:
                    move = picked and find(picked, square)
                    picked = None if move else square if own else None
                    if move:
                        play(move)
                        board = pieces(state.fen())
                elif picked and not own:
                    premove, picked = (picked, square), None
                else:
                    premove, picked = None, square if own else None
        board = pieces(state.fen())
        mate = message in ("You won", "You lost")
        screen.fill((40, 40, 40))
        for f in range(8):
            for r in range(8):
                x, y = (f * SIZE, (7 - r) * SIZE) if me != "b" else ((7 - f) * SIZE, r * SIZE)
                color = PICKED if (f, r) == picked else PREMOVE if premove and (f, r) in premove else LIGHT if (f + r) % 2 else DARK
                pygame.draw.rect(screen, color, (x, y, SIZE, SIZE))
                piece = board.get((f, r))
                if not piece:
                    continue
                center = (x + SIZE // 2, y + SIZE // 2)
                if mate and piece in "Kk":
                    pygame.draw.circle(screen, (220, 40, 40) if piece.isupper() == (turn(state) == "w") else (40, 200, 40), center, SIZE // 2 - 4)
                layers = [(SOLID, "white"), (HOLLOW, "black")] if piece.isupper() else [(SOLID, "black")]
                for table, color in layers:
                    glyph, _ = font.render(table[piece.lower()], color)
                    screen.blit(glyph, glyph.get_rect(center=center))
        lines = [f"{i // 2 + 1}. " + " ".join(moves[i : i + 2]) for i in range(0, len(moves), 2)]
        for i, line in enumerate(lines[-(8 * SIZE // LINE - 1) :]):
            screen.blit(small.render(line, True, "white"), (8 * SIZE + 16, 12 + i * LINE))
        for i, choice in enumerate(("White", "Black", "Random") if not me else ()):
            pygame.draw.rect(screen, (80, 80, 80), (i * WIDTH // 3 + 8, 8 * SIZE + 6, WIDTH // 3 - 16, 38), border_radius=6)
            label = text.render(choice, True, "white")
            screen.blit(label, label.get_rect(center=((2 * i + 1) * WIDTH // 6, 8 * SIZE + 25)))
        label = text.render(message, True, "white")
        screen.blit(label, label.get_rect(center=(WIDTH // 2, 8 * SIZE + 25)))
        pygame.display.flip()
        clock.tick(30)


main()
