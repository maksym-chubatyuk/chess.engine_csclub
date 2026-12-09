import random
import threading

import pygame
import pygame.freetype

from engine import Net, best_move
from validator import State as _State

SIZE, PANEL, LINE = 80, 220, 26
WIDTH = 8 * SIZE + PANEL
LIGHT, DARK = (238, 238, 210), (118, 150, 86)
LAST_C = (214, 205, 105, 120)
PICKED_C = (30, 170, 80, 110)
PREMOVE_C = (90, 140, 220, 110)
HOVER_C = (255, 255, 255, 70)
CHECK_C = (220, 40, 40, 120)
DOT_C = (15, 15, 15, 110)
ANIM_MS = 200
SOLID, HOLLOW = dict(zip("pnbrqk", "♟♞♝♜♛♚")), dict(zip("pnbrqk", "♙♘♗♖♕♔"))
FONTS = ["segoeuisymbol", "applesymbols", "dejavusans", "freeserif"]
TAKEBACK = pygame.Rect(8 * SIZE + 16, 8 * SIZE - 58, PANEL - 32, 42)
HAND = getattr(pygame, "SYSTEM_CURSOR_HAND", None)


class Game:
    def __init__(self, moves=()):
        self._s = _State()
        self.moves = list(moves)
        for m in self.moves:
            self._s.move_piece(m)

    def fen(self):
        return self._s.fen()

    def status(self):
        return self._s.status()

    def get_legal_moves(self):
        return self._s.get_legal_moves()

    def move_piece(self, movement):
        if self._s.move_piece(movement):
            self.moves.append(movement)
            return True
        return False

    def copy(self):
        return Game(self.moves)

    def undo(self, n):
        return Game(self.moves[:-n])


def name(square):
    return "abcdefgh"[square[0]] + str(square[1] + 1)


def sq(text):
    return ("abcdefgh".index(text[0]), int(text[1]) - 1)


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
    state = Game()
    history = [key(state)]
    picked = premove = None
    last_move = None
    anim = None
    drag = None
    message, reply = "", []
    gen = 0
    cursor = None

    def think():
        position = state.copy()

        def work(g):
            try:
                move = best_move(position, net)
            except Exception:
                move = None
            reply.append((g, move))

        threading.Thread(target=work, args=(gen,), daemon=True).start()

    def play(move):
        nonlocal message, last_move, anim, premove, drag
        before = pieces(state.fen())
        frm, to = sq(move[:2]), sq(move[2:4])
        if not state.move_piece(move):
            return False
        history.append(key(state))
        last_move = (frm, to)
        slide = []
        if piece := before.get(frm):
            slide.append((piece, frm, to))
            if piece in "Kk" and abs(to[0] - frm[0]) == 2:
                rf, rt = ((7, frm[1]), (5, frm[1])) if to[0] > frm[0] else ((0, frm[1]), (3, frm[1]))
                if before.get(rf):
                    slide.append((before[rf], rf, rt))
        anim = (pygame.time.get_ticks(), slide) if slide else None
        message = result(state, history, me)
        if message:
            premove = drag = None
        if not message and turn(state) != me:
            think()
        return True

    def take_back():
        nonlocal state, message, last_move, anim, picked, premove, gen, drag
        if not state.moves:
            return
        gen += 1
        reply.clear()
        state = state.undo(2 if turn(state) == me and len(state.moves) > 1 else 1)
        del history[len(state.moves) + 1:]
        last_move = (sq(state.moves[-1][:2]), sq(state.moves[-1][2:4])) if state.moves else None
        anim = picked = premove = drag = None
        message = result(state, history, me)
        if not message and turn(state) != me:
            think()

    def find(start, end):
        return next((m for m in state.get_legal_moves() if m[:4] == name(start) + name(end) and m[4:] in ("", "q")), None)

    def flip(f, r):
        return (f, 7 - r) if me != "b" else (7 - f, r)

    def center(f, r):
        x, y = flip(f, r)
        return (x * SIZE + SIZE // 2, y * SIZE + SIZE // 2)

    def targets_from(square):
        return {sq(m[2:4]): m for m in state.get_legal_moves() if m[:2] == name(square)}

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, 8 * SIZE + 50))
    pygame.display.set_caption("Chess")
    paths = filter(None, map(pygame.font.match_font, FONTS + pygame.font.get_fonts()))
    glyphs = "".join(SOLID.values()) + "".join(HOLLOW.values())
    font = bigfont = None
    for path in paths:
        if None not in (f := pygame.freetype.Font(path, SIZE * 3 // 4)).get_metrics(glyphs):
            font = f
            bigfont = pygame.freetype.Font(path, SIZE * 3 // 4 * 23 // 20)
            break
    text, small = pygame.font.SysFont(None, 40), pygame.font.SysFont(None, 28)
    overlay = pygame.Surface((8 * SIZE, 8 * SIZE), pygame.SRCALPHA)
    clock = pygame.time.Clock()

    def draw_piece(piece, at, big=False):
        layers = [(SOLID, "white"), (HOLLOW, "black")] if piece.isupper() else [(SOLID, "black")]
        for table, color in layers:
            glyph, _ = (bigfont if big else font).render(table[piece.lower()], color)
            screen.blit(glyph, glyph.get_rect(center=at))

    def tint(square, color):
        x, y = flip(*square)
        pygame.draw.rect(overlay, color, (x * SIZE, y * SIZE, SIZE, SIZE))

    while True:
        now = pygame.time.get_ticks()
        if reply:
            g, move = reply.pop(0)
            if g == gen and move:
                play(move)
        if anim and now - anim[0] >= ANIM_MS:
            anim = None
        if premove and not anim and not message and turn(state) == me:
            move = find(*premove)
            premove = None
            if move:
                play(move)
        board = pieces(state.fen())
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return
            if event.type == pygame.KEYDOWN and (event.key in (pygame.K_BACKSPACE, pygame.K_u) or (event.key == pygame.K_z and event.mod & (pygame.KMOD_CTRL | pygame.KMOD_META))):
                take_back()
            elif event.type == pygame.MOUSEBUTTONDOWN and TAKEBACK.collidepoint(event.pos):
                take_back()
            elif event.type == pygame.MOUSEBUTTONDOWN and not me and event.pos[1] >= 8 * SIZE:
                me = ("w", "b", random.choice("wb"))[event.pos[0] * 3 // WIDTH]
                if me == "b":
                    think()
            elif event.type == pygame.MOUSEBUTTONDOWN and me and not message and (not anim or turn(state) != me) and event.pos[0] < 8 * SIZE and event.pos[1] < 8 * SIZE:
                square = flip(event.pos[0] // SIZE, event.pos[1] // SIZE)
                own = square in board and board[square].isupper() == (me == "w")
                if own:
                    drag = (board[square], square, picked == square)
                    picked, premove = square, None
                elif turn(state) == me and picked and (move := find(picked, square)):
                    picked = None
                    play(move)
                    board = pieces(state.fen())
                elif turn(state) != me and picked:
                    premove, picked = (picked, square), None
                else:
                    premove, picked = None, None
            if event.type == pygame.MOUSEBUTTONUP and drag:
                _, frm, was = drag
                drag = None
                if not message and (event.pos[0] >= 8 * SIZE or event.pos[1] >= 8 * SIZE):
                    picked = None
                elif not message and (target := flip(event.pos[0] // SIZE, event.pos[1] // SIZE)) == frm:
                    picked = None if was else frm
                elif not message and board.get(target) and board[target].isupper() == (me == "w"):
                    picked = frm
                elif not message and turn(state) == me:
                    picked = None
                    if move := find(frm, target):
                        play(move)
                        board = pieces(state.fen())
                elif not message:
                    premove, picked = (frm, target), None
        board = pieces(state.fen())
        mine = picked if picked and board.get(picked) and board[picked].isupper() == (me == "w") else None
        targets = targets_from(mine) if mine and turn(state) == me else {}
        mouse = pygame.mouse.get_pos()
        hover = flip(mouse[0] // SIZE, mouse[1] // SIZE) if mouse[0] < 8 * SIZE and mouse[1] < 8 * SIZE else None
        hover_own = bool(me and hover and board.get(hover) and board[hover].isupper() == (me == "w"))
        want = HAND if HAND and (drag or hover_own or hover in targets) else pygame.SYSTEM_CURSOR_ARROW
        if want != cursor:
            try:
                pygame.mouse.set_cursor(want)
            except pygame.error:
                pass
            cursor = want
        sliding = {to for _, _, to in anim[1]} if anim else set()
        mate = message in ("You won", "You lost")
        screen.fill((40, 40, 40))
        for f in range(8):
            for r in range(8):
                x, y = flip(f, r)
                pygame.draw.rect(screen, LIGHT if (f + r) % 2 else DARK, (x * SIZE, y * SIZE, SIZE, SIZE))
        overlay.fill((0, 0, 0, 0))
        if last_move:
            tint(last_move[0], LAST_C)
            tint(last_move[1], LAST_C)
        if premove:
            tint(premove[0], PREMOVE_C)
            tint(premove[1], PREMOVE_C)
        if picked and not premove:
            tint(picked, PICKED_C)
        if hover_own or hover in targets:
            tint(hover, HOVER_C)
        if state.status() == "check":
            king = "K" if turn(state) == "w" else "k"
            if king_sq := next((s for s, p in board.items() if p == king), None):
                tint(king_sq, CHECK_C)
        screen.blit(overlay, (0, 0))
        for (f, r), piece in board.items():
            if (f, r) in sliding or (drag and (f, r) == drag[1]):
                continue
            at = center(f, r)
            if mate and piece in "Kk":
                pygame.draw.circle(screen, (220, 40, 40) if piece.isupper() == (turn(state) == "w") else (40, 200, 40), at, SIZE // 2 - 4)
            draw_piece(piece, at)
        overlay.fill((0, 0, 0, 0))
        for tgt in targets:
            if tgt in board:
                pygame.draw.circle(overlay, DOT_C, center(*tgt), SIZE // 2 - 6, width=7)
            else:
                pygame.draw.circle(overlay, DOT_C, center(*tgt), SIZE // 7)
        screen.blit(overlay, (0, 0))
        if anim:
            t = min(1.0, (now - anim[0]) / ANIM_MS)
            e = 1 - (1 - t) ** 3
            for piece, frm, to in anim[1]:
                a, b = center(*frm), center(*to)
                draw_piece(piece, (round(a[0] + (b[0] - a[0]) * e), round(a[1] + (b[1] - a[1]) * e)))
        if drag:
            draw_piece(drag[0], mouse, big=True)
        moves = state.moves
        lines = [f"{i // 2 + 1}. " + " ".join(moves[i:i + 2]) for i in range(0, len(moves), 2)]
        for i, line in enumerate(lines[-(TAKEBACK.top // LINE - 1):]):
            screen.blit(small.render(line, True, "white"), (8 * SIZE + 16, 12 + i * LINE))
        enabled = bool(moves)
        pygame.draw.rect(screen, (80, 80, 80) if enabled else (55, 55, 55), TAKEBACK, border_radius=6)
        label = text.render("Take back", True, "white" if enabled else (130, 130, 130))
        screen.blit(label, label.get_rect(center=TAKEBACK.center))
        for i, choice in enumerate(("White", "Black", "Random") if not me else ()):
            pygame.draw.rect(screen, (80, 80, 80), (i * WIDTH // 3 + 8, 8 * SIZE + 6, WIDTH // 3 - 16, 38), border_radius=6)
            label = text.render(choice, True, "white")
            screen.blit(label, label.get_rect(center=((2 * i + 1) * WIDTH // 6, 8 * SIZE + 25)))
        label = text.render(message, True, "white")
        screen.blit(label, label.get_rect(center=(WIDTH // 2, 8 * SIZE + 25)))
        pygame.display.flip()
        clock.tick(60)


main()
