## Play against it

Needs [uv](https://docs.astral.sh/uv/). From the project root:

```
uv run -m run
```

Click a piece to highlight its legal moves, then click a highlighted square to move — or lift a piece with the mouse and drop it on its destination. Drag (or click two squares) while the bot is thinking to premove. Take back a full round (your move + the bot's reply) with the Take back button or Ctrl+Z / Backspace.

So the engine builds a tree starting at the current position. At each depth it has the top moves from the model (5, 5, 4, 4, 3, 3, 2, 2, 1, 1, only moves with at least a 10% prob, so that if the model ain't confident we don't waste cumpute), scores the bottom with the model's rating and plays the best move.

todo for your thingy @ZephLevy
1) Copy a position, aka make a separate duplicate of the State, so the engine can play moves on it. you get me.
2) Give the current position back as a FEN string
3) Handle promotions (shi like 'e7e8q')
4) Report a draw by insufficient material

if you don't know, FEN is a chess position as a single string, like: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
