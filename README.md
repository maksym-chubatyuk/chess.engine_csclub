# CS Club Chess Engine
A custom-trained chess engine built for our school's computer science club
## Play against it

Needs [uv](https://docs.astral.sh/uv/). From the project root:

```
uv run -m run
```
## Play in GUI
Alr so i made the GUI better. The pieces can be lifted and placed and it shows the last and legal moves as well. Oh and you can take back moves now.

So the engine builds a tree starting at the current position. At each depth it has the top moves from the model (5, 5, 4, 4, 3, 3, 2, 2, 1, 1, only moves with at least a 10% prob, so that if the model ain't confident we don't waste cumpute), scores the bottom with the model's rating and plays the best move.

## TUI
There's also a TUI if you wanna play like that 

```
python3 play.py
```

todo for your thingy @ZephLevy
1) Copy a position, aka make a separate duplicate of the State, so the engine can play moves on it. you get me.
2) Give the current position back as a FEN string
3) Handle promotions (shi like 'e7e8q')
4) Report a draw by insufficient material

if you don't know, FEN is a chess position as a single string, like: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
