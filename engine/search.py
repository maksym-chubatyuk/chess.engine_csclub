WIDTHS = [5, 5, 4, 4, 3, 3, 2, 2, 1, 1]
MIN_CHANCE = 0.1


class Node:
    def __init__(self, state, move=None):
        self.state, self.move, self.children, self.score = state, move, [], None


def end_score(state, moves):
    status = state.status()
    if status == "checkmate":
        return 0.0
    if status not in ("normal", "check") or "draw" in moves:
        return 0.5
    return None


def back_up(node):
    if node.children:
        node.score = max(1 - back_up(c) for c in node.children)
    return node.score


def best_move(state, net):
    root = Node(state)
    level = [root]
    for width in WIDTHS + [0]:
        ask = []
        for node in level:
            moves = node.state.get_legal_moves()
            end = end_score(node.state, moves)
            if end is None:
                ask.append((node, moves))
            else:
                node.score = end
        level = []
        for (node, moves), (win, chances) in zip(ask, net.evaluate([n.state.fen() for n, _ in ask], [m for _, m in ask])):
            node.score = win
            if not width:
                continue
            ranked = sorted(zip(chances, moves), reverse=True)
            for chance, move in ranked[:width]:
                if chance < MIN_CHANCE and node.children:
                    break
                child = node.state.copy()
                child.move_piece(move)
                node.children.append(Node(child, move))
            level += node.children
    back_up(root)
    return min(root.children, key=lambda c: c.score).move
