# Genetic Algorithm for the Symmetric Traveling Salesman Problem (TSP)

Implementation and empirical evaluation of a generational **Genetic Algorithm (`GeneticAlgorithm`)** built from scratch in NumPy to solve the 29-city symmetric Traveling Salesman Problem (`wi29.tsp` from TSPLIB).

## Core Idea and Implementation

1. **TSP Environment & Fitness Caching (`TSPEnvironment`, `Individual`):**
   - Loads city coordinates from TSPLIB format and precomputes a symmetric matrix of rounded Euclidean distances (`np.round`).
   - Represents candidate routes as permutations of city indices `{0, ..., 28}` and evaluates fitness as *q*(*x*) = 1 / distance(*x*), caching results on unchanged individuals to avoid redundant distance recalculations.

2. **Selection Strategies (`RouletteSelection`, `TournamentSelection`):**
   - **`RouletteSelection`:** Fitness-proportionate parent sampling with probabilities *p*<sub>*i*</sub> = *q*(*x*<sub>*i*</sub>) / ∑ *q*(*x*<sub>*j*</sub>).
   - **`TournamentSelection`:** Draws *k* candidates at random (*k* = 2) and selects the fittest individual, maintaining constant selective pressure even when population fitness values become nearly uniform.

3. **Permutation Genetic Operators (`OrderCrossover`, `InversionMutation`):**
   - **Two-Point Order Crossover (OX):** Copies a random slice between two shared cut points from the first parent and fills the remaining positions in circular order from the second parent without duplicates (applied with probability *p*<sub>*c*</sub>).
   - **Inversion Mutation:** Reverses a random segment of the tour (analogous to a 2-opt move, modifying only 2 edges) with probability *p*<sub>*m*</sub>.

4. **Generational Succession & Experiment Suite (`GeneticAlgorithm`, `run_experiment`):**
   - Replaces the full parent population each generation under a fixed evaluation budget of *FES* = *μ* · *t*<sub>max</sub> ≈ 50,000 across 25 independent runs per configuration.

## Key Experimental Results

- **Baseline Parameter Tuning (`RouletteSelection`, *p*<sub>*m*</sub> = 0.10, *FES* ≈ 50,000):**
  - **Crossover Probability (*p*<sub>*c*</sub>):** *p*<sub>*c*</sub> = 0.10 achieved the best valid mean tour distance (44,995.76 ± 3,551.62). Higher crossover rates (*p*<sub>*c*</sub> ≥ 0.30, up to 63,868.72 at *p*<sub>*c*</sub> = 0.90) degraded performance because weak selective pressure in roulette selection paired random parents and disrupted good sub-tours.
  - **Population vs. Generations (*μ* × *t*<sub>max</sub>):** Showed a U-shaped trade-off—small populations (*μ* = 26, *t*<sub>max</sub> = 1,923; mean 51,917.68) lacked diversity, while large populations (*μ* = 400, *t*<sub>max</sub> = 125; mean 49,814.88) lacked evolution time. The balanced split *μ* = 100, *t*<sub>max</sub> = 500 achieved the lowest mean distance (43,843.52 ± 4,303.41).
- **Mutation Rate Sensitivity (*p*<sub>*m*</sub> ∈ {0.00, 0.02, 0.10, 0.30, 0.50, 0.80}):**
  - **No Mutation (*p*<sub>*m*</sub> = 0.00):** Caused rapid diversity loss and premature convergence, hitting `TournamentSelection` hardest (67,694.20 ± 9,445.77 vs. 53,288.44 ± 6,310.44 for Roulette) because strong selection quickly filled the population with identical clones.
  - **Active Mutation (*p*<sub>*m*</sub> > 0):** `TournamentSelection` (*k* = 2) achieved its best mean distances at *p*<sub>*m*</sub> = 0.10 (28,428.72 ± 754.64) and *p*<sub>*m*</sub> = 0.30 (28,239.40 ± 550.38), finding the shortest overall route of **27,603.00**. Excessive mutation (*p*<sub>*m*</sub> ≥ 0.50) broke good segments faster than selection could preserve them.
- **Roulette vs. Tournament Selection:**
  - Across every configuration with *p*<sub>*m*</sub> > 0, `TournamentSelection` (*k* = 2) substantially outperformed `RouletteSelection`—even at *p*<sub>*m*</sub> = 0.80, Tournament (41,792.04) beat Roulette's best setting (44,637.68 at *p*<sub>*m*</sub> = 0.02) by preserving ordinal selection pressure regardless of absolute route length scaling.