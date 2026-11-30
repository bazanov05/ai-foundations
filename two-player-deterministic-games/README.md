# Generalized N x N Tic-Tac-Toe with Minimax and Alpha-Beta Pruning

Implementation of an adversarial search agent (`MinMaxPlayer`) using the **Minimax algorithm with Alpha-Beta pruning** for generalized *N* × *N* Tic-Tac-Toe (*N* = 3 and *N* = 4).

> **Note:** The starter game engine classes (`Board`, `Player`, `HumanPlayer`, `RandomPlayer`, `Engine`, `Game`) provided by the course instructors are replaced with minimal interface stubs so that this repository contains only original implementation and evaluation code.

## Core Idea and Implementation

1. **Minimax Search with Alpha-Beta Pruning (`MinMaxPlayer`):**
   - Recursively explores the game tree up to `depth_limit`, alternating between maximizing (`MAX`) and minimizing (`MIN`) nodes.
   - Tracks *α* (best score guaranteed for `MAX`) and *β* (best score guaranteed for `MIN`), pruning remaining sibling branches whenever *β* ≤ *α* without altering the optimal move.
   - Applies depth-adjusted terminal rewards (*W*<sub>term</sub> + *d* for wins, −*W*<sub>term</sub> − *d* for losses) so the agent prefers faster victories and delays unavoidable defeats.

2. **Board-Agnostic Heuristic Function (`_evaluate`, `_get_lines`):**
   - Evaluates non-terminal states across all *L*(*n*) = 2*n* + 2 winning lines (*n* rows, *n* columns, and 2 main diagonals).
   - **Dead-Line Filtering:** Lines containing symbols from both players are skipped (0 points).
   - **Exponential Positional Weighting:** Open lines with *k* symbols of one player receive ±10<sup>*k*−1</sup>, prioritizing concentrated threats over scattered marks.
   - **Strict Score Hierarchy:** Separates regular positional scores (*S*<sub>pos_max</sub> = (2*n* + 2) · 10<sup>*n*−2</sup>), immediate next-move threats (*W*<sub>next</sub> = (2*n* + 2) · 10<sup>*n*−1</sup>), and completed terminal wins (*W*<sub>term</sub> = *W*<sub>next</sub> · (2*n* + 3)) so guaranteed wins are never traded for minor positional gains.

## Key Experimental Results

- **Alpha-Beta Speedup (25 runs per depth, first move of `x`):**
  - **3 × 3 (full tree, `depth = 9`):** Execution time dropped from 1543.16 ± 13.46 ms to 63.87 ± 0.52 ms (**24.16× speedup**).
  - **4 × 4 (`depth = 4`):** Execution time dropped from 218.24 ± 1.13 ms to 15.20 ± 0.03 ms (**14.36× speedup**), demonstrating stronger pruning gains as the branching factor increases.
- **Minimax vs. `RandomPlayer` (1,600 simulated games, 100 per configuration):**
  - Achieved a **0% loss rate** across all tested board sizes (3 × 3, 4 × 4), depths, and sides (`x` and `o`).
  - Observed a **search depth parity effect** on 4 × 4: odd depths (`depth = 1, 3`, 80–100% wins) outperformed even depths (`depth = 2, 4`, 62–84% wins) because odd depths evaluate immediately after `MAX`'s attack (horizon effect), whereas even depths assume `MIN` will optimally block newly created threats, leading to more conservative play and draws against a random opponent.
- **Minimax vs. `HumanPlayer` (6 manual test games):**
  - Achieved 2 wins and 2 draws on 3 × 3 (`depth = 9`, < 90 ms total compute time per game), 1 win on 4 × 4 (`depth = 5`, 236 ms), and 1 draw on 4 × 4 (`depth = 2`, 7.75 ms).
- **Minimax vs. Minimax Depth Matrix (81 games on 3 × 3, 25 games on 4 × 4):**
  - Every depth pair (*d*<sub>1</sub>, *d*<sub>2</sub>) resulted in a full-board draw (`D(9)` on 3 × 3 and `D(16)` on 4 × 4). Because the multi-line heuristic already blocks forks and immediate threats at `depth = 1`, increasing search depth raises computation cost without altering the game-theoretic draw outcome against an equally informed opponent.
