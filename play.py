import chess
from engine import Net, best_move


class State:
    def __init__(self, fen=None):
        self.board = chess.Board(fen) if fen else chess.Board()

    def fen(self):
        return self.board.fen()

    def get_legal_moves(self):
        return [m.uci() for m in self.board.legal_moves]

    def move_piece(self, movement):
        try:
            self.board.push_uci(movement)
            return True
        except (ValueError, chess.IllegalMoveError):
            return False

    def status(self):
        if self.board.is_checkmate():
            return "checkmate"
        if self.board.is_stalemate():
            return "stalemate"
        if self.board.is_insufficient_material():
            return "draw"
        return "check" if self.board.is_check() else "normal"

    def copy(self):
        s = State()
        s.board = self.board.copy()
        return s

    def __str__(self):
        return str(self.board)


def main():
    net = Net()
    state = State()
    human_white = input("Play as white? (y/n): ").strip().lower() != "n"
    while not state.board.is_game_over():
        print(state)
        print()
        if state.board.turn == (chess.WHITE if human_white else chess.BLACK):
            move = input("Your move (UCI, e.g. e2e4): ").strip()
            if not state.move_piece(move):
                print("Illegal move")
                continue
        else:
            m = best_move(state, net)
            print("Bot plays", m)
            state.move_piece(m)
    print(state)
    print("Result:", state.board.result())


if __name__ == "__main__":
    main()
