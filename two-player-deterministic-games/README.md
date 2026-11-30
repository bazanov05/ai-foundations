# Generalized N x N Tic-Tac-Toe with Minimax and Alpha-Beta Pruning

Implementation of an adversarial search agent (`MinMaxPlayer`) using the **Minimax algorithm with Alpha-Beta pruning** for generalized $N \times N$ Tic-Tac-Toe ($N = 3$ and $N = 4$).


## Core Idea and Implementation

1. **Minimax Search with Alpha-Beta Pruning (`MinMaxPlayer`):**
   - Recursively explores the game tree up to `depth_limit`, alternating between maximizing (`MAX`) and minimizing (`MIN`) nodes.
   - Tracks $\alpha$ (best score guaranteed for `MAX`) and $\beta$ (best score guaranteed for `MIN`), pruning remaining sibling branches whenever $\beta \le \alpha$ without altering the optimal move.
   - Applies depth-adjusted terminal rewards ($W_{\text{term}} + d$ for wins, $-W_{\text{term}} - d$ for losses) so the agent prefers faster victories and delays unavoidable defeats.

2. **Board-Agnostic Heuristic Function (`_evaluate`, `_get_lines`):**
   - Evaluates non-terminal states across all $L(n) = 2n + 2$ winning lines ($n$ rows, $n$ columns, and $2$ main diagonals).
   - **Dead-Line Filtering:** Lines containing symbols from both players are skipped ($0$ points).
   - **Exponential Positional Weighting:** Open lines with $k$ symbols of one player receive $\pm 10^{k-1}$, prioritizing concentrated threats over scattered marks.
   - **Strict Score Hierarchy:** Separates regular positional scores ($S_{\text{pos\_max}} = (2n+2) \cdot 10^{n-2}$), immediate next-move threats ($W_{\text{next}} = (2n+2) \cdot 10^{n-1}$), and completed terminal wins ($W_{\text{term}} = W_{\text{next}} \cdot (2n + 3)$) so guaranteed wins are never traded for minor positional gains.

## Key Experimental Results

- **Alpha-Beta Speedup (25 runs per depth, first move of `x`):**
  - **$3 \times 3$ (full tree, `depth = 9`):** Execution time dropped from $1543.16 \pm 13.46\text{ ms}$ to $63.87 \pm 0.52\text{ ms}$ (**$24.16\times$ speedup**).
  - **$4 \times 4$ (`depth = 4`):** Execution time dropped from $218.24 \pm 1.13\text{ ms}$ to $15.20 \pm 0.03\text{ ms}$ (**$14.36\times$ speedup**), demonstrating stronger pruning gains as the branching factor increases.
- **Minimax vs. `RandomPlayer` (1,600 simulated games, 100 per configuration):**
  - Achieved a **0% loss rate** across all tested board sizes ($3 \times 3$, $4 \times 4$), depths, and sides (`x` and `o`).
  - Observed a **search depth parity effect** on $4 \times 4$: odd depths (`depth = 1, 3`, 80–100% wins) outperformed even depths (`depth = 2, 4`, 62–84% wins) because odd depths evaluate immediately after `MAX`'s attack (horizon effect), whereas even depths assume `MIN` will optimally block newly created threats, leading to more conservative play and draws against a random opponent.
- **Minimax vs. `HumanPlayer` (6 manual test games):**
  - Achieved 2 wins and 2 draws on $3 \times 3$ (`depth = 9`, $<90\text{ ms}$ total compute time per game), 1 win on $4 \times 4$ (`depth = 5`, $236\text{ ms}$), and 1 draw on $4 \times 4$ (`depth = 2`, $7.75\text{ ms}$).
- **Minimax vs. Minimax Depth Matrix (81 games on $3 \times 3$, 25 games on $4 \times 4$):**
  - Every depth pair $(d_1, d_2)$ resulted in a full-board draw (`D(9)` on $3 \times 3$ and `D(16)` on $4 \times 4$). Because the multi-line heuristic already blocks forks and immediate threats at `depth = 1`, increasing search depth raises computation cost without altering the game-theoretic draw outcome against an equally informed opponent.