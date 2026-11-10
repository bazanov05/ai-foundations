# Aliaksei Baranau

import numpy as np 
from dataclasses import dataclass
from abc import ABC, abstractmethod
from typing import override
import matplotlib.pyplot as plt
from math import isclose


class TSPEnvironment:
    """Symmetric TSP instance loaded from a TSPLIB file, with tour evaluation.

    Distances are Euclidean, rounded to the nearest integer.

    Args:
        file_path: Path to a .tsp file with a NODE_COORD_SECTION.
    """
    def __init__(self, file_path: str = "./data/wi29.tsp"):
        self._file_path = file_path

        _coords: np.ndarray = self._load_tsplib()
        self._distance_matrix: np.ndarray = self._compute_distance_matrix(coords=_coords)

    def _load_tsplib(self) -> np.ndarray:
        coords = []
        reading_nodes = False

        with open(self._file_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line.startswith("NODE_COORD_SECTION"):
                    reading_nodes = True
                    continue
                if line.startswith("EOF"):
                    break
                if reading_nodes:
                    parts = line.split()
                    coords.append([float(parts[1]), float(parts[2])])

        return np.array(coords)

    def _compute_distance_matrix(self, coords: np.ndarray) -> np.ndarray:
        """Compute the symmetric matrix of rounded Euclidean distances.

        Args:
            coords: Array of shape (num_cities, 2).

        Returns:
            Array of shape (num_cities, num_cities).
        """
        n = len(coords)
        matrix = np.zeros((n, n))

        for i in range(n):
            for j in range(i + 1, n):
                # round the Euclidean distance between two cities to the nearest integer
                dist = np.round(np.linalg.norm(coords[i] - coords[j]))
                matrix[i][j] = dist
                matrix[j][i] = dist  # problem is symetrical 

        return matrix

    def get_distance(self, city_a: int, city_b: int) -> float:
        return self._distance_matrix[city_a][city_b]

    def evaluate(self, individual: "Individual") -> None:
        """Set `distance` (closed tour length) and `fitness` = 1 / distance.

        Skips individuals that already have a fitness (cache), so only
        individuals changed by crossover or mutation are evaluated again.

        Args:
            individual: Individual to evaluate; modified in place.

        Returns:
            None.
        """
        # compute only if individual does not have fitness 
        if individual.fitness is not None:
            return 

        genotype = individual.genotype
        total_distance = 0.0

        for i in range(len(genotype)):
            city_a = genotype[i]
            city_b = genotype[(i + 1) % len(genotype)]  # use % len(genotype) to add distance from last city to the start one

            total_distance += self.get_distance(city_a, city_b)

        individual.distance = total_distance
        individual.fitness = 1 / total_distance

    @property
    def num_cities(self) -> int:
        return self._distance_matrix.shape[0]


@dataclass(eq=False)
class Individual:
    """One candidate solution: a permutation of cities with its evaluation.

    Attributes:
        genotype: Permutation of city indices (order of visits).
        fitness: q(x) = 1 / tour length, or None if not evaluated yet.
        distance: Total tour length, or None if not evaluated yet.
    """
    genotype: np.ndarray        # permutation on indices
    fitness: float | None = None       # result of q(x) function
    distance: float | None = None

    def copy(self) -> "Individual":
        return Individual(
            genotype=self.genotype.copy(),
            fitness=self.fitness,
            distance=self.distance
        )


class SelectionStrategy(ABC):
    """Base class for parent selection (reproduction) strategies."""
    def __init__(self):
        super().__init__()

    @abstractmethod
    def select(self, population: list[Individual], num_of_parents: int) -> list[Individual]:
        """Select parents from the population, with repetitions.

        Args:
            population: Evaluated individuals (fitness must be set).
            num_of_parents: Number of parents to return.

        Returns:
            List of copies of the selected individuals.
        """
        pass


class RouletteSelection(SelectionStrategy):
    def __init__(self):
        pass

    @override
    def select(self, population: list[Individual], num_of_parents: int) -> list[Individual]:
        """Roulette wheel selection: probability proportional to fitness."""
        population_indices = np.arange(len(population))

        fitnesses = np.array([individual.fitness for individual in population])

        # the higher the output of q(x), the higher the probability of being selected
        probabilities = fitnesses / np.sum(fitnesses)

        selected_indices = np.random.choice(
            a=population_indices,
            size=num_of_parents,
            replace=True,
            p=probabilities
        )

        # map indices to Individual objects 
        selected_parents = [population[idx].copy() for idx in selected_indices]
        return selected_parents


class TournamentSelection(SelectionStrategy):
    def __init__(self, tournament_size: int):
        self._tournament_size = tournament_size

    @override
    def select(self, population: list[Individual], num_of_parents: int) -> list[Individual]:
        """Tournament selection: the fittest of a randomly drawn group wins.

        Each tournament draws its candidates with replacement.

        Args:
            tournament_size: Number of candidates per tournament.
        """
        population_indices = np.arange(len(population))
        selected_parents = []

        for _ in range(num_of_parents):
            tournament_indices = np.random.choice(
                a=population_indices,
                size=self._tournament_size,
                replace=True
            )

            # find the winner of tournament - index with the hightest fitness 
            best_index = max(
                tournament_indices,
                key=lambda idx: population[idx].fitness
            )

            selected_parents.append(population[best_index].copy())

        return selected_parents


class OrderCrossover:
    """Two-point order crossover for permutations.

    Args:
        probability_of_crossbreeding: Probability pc that a pair of parents is crossed.
    """
    def __init__(self, probability_of_crossbreeding: float):
        self._probability_of_crossbreeding = probability_of_crossbreeding

    def _create_child(
            self, 
            parent1: Individual, 
            parent2: Individual,
            start_cut_point: int,
            end_cut_point: int,
            genotype_size: int
        ):
        """Build one child: copy a segment from parent1, fill the rest from parent2.

        The remaining cities are taken in the order they appear in parent2,
        starting right after the second cut point and wrapping around.

        Args:
            parent1: Parent providing the segment [start_cut_point, end_cut_point).
            parent2: Parent providing the order of the remaining cities.
            start_cut_point: Start index of the copied segment.
            end_cut_point: End index of the copied segment (exclusive).
            genotype_size: Number of cities.

        Returns:
            New Individual without fitness and distance.
        """
        child_genotype = [-1] * genotype_size
        child_genotype[start_cut_point:end_cut_point] = parent1.genotype[start_cut_point:end_cut_point]
        used_genes = set(child_genotype[start_cut_point:end_cut_point])

        # arrange the genes from parent2 in the correct order for reading
        # from end_cut_point to the end, and then from index 0 to end_cut_point.
        p2_genes_ordered = np.concatenate((
            parent2.genotype[end_cut_point:], 
            parent2.genotype[:end_cut_point]
        ))

        # start the insertion exactly at the second cut point
        insert_pos = end_cut_point
        
        for gene in p2_genes_ordered:
            if gene not in used_genes:
                child_genotype[insert_pos] = gene
                insert_pos += 1
                used_genes.add(gene)
                
                # if we hit the end of child's genotype, come back to the start
                if insert_pos == genotype_size:
                    insert_pos = 0

        return Individual(
            genotype=np.array(child_genotype),
            fitness=None,
            distance=None
        )

    def cross(self, parent1: Individual, parent2: Individual) -> tuple[Individual, Individual]:
        """Cross two parents with probability pc, using shared cut points.

        Args:
            parent1: First parent.
            parent2: Second parent.

        Returns:
            Two children, or copies of the parents if crossover did not occur.
        """
        random_value = np.random.random()

        # return parents if the cross was not done
        if random_value > self._probability_of_crossbreeding:
            return parent1.copy(), parent2.copy()

        # otherwise return 2 children 
        genotype_size = parent1.genotype.shape[0]
        start_cut_point, end_cut_point = sorted(
            np.random.choice(genotype_size, size=2, replace=False)
        )

        child1 = self._create_child(parent1, parent2, start_cut_point, end_cut_point, genotype_size)
        child2 = self._create_child(parent2, parent1, start_cut_point, end_cut_point, genotype_size)

        return child1, child2


class InversionMutation:
    """Inversion mutation: reverses a random segment of the tour (a 2-opt move).

    Args:
        probability_of_mutation: Probability pm that an individual is mutated
            (one inversion per mutated individual).
    """
    def __init__(self, probability_of_mutation: float):
        self._probability_of_mutation = probability_of_mutation

    def mutate(self, individual: Individual) -> None:
        """Reverse a random segment of the genotype with probability pm.

        Resets `fitness` and `distance` of a mutated individual.

        Args:
            individual: Individual to mutate; modified in place.

        Returns:
            None.
        """
        random_value = np.random.random()   # random float from [0, 1)

        if random_value < self._probability_of_mutation:
            genotype_size = individual.genotype.shape[0]

            # find 2 cut points for reverse 
            start_cut_point, end_cut_point = sorted(
                np.random.choice(genotype_size, size=2, replace=False)
            )

            # reverse segment of permutation 
            individual.genotype[start_cut_point:end_cut_point + 1] = (
                individual.genotype[start_cut_point:end_cut_point + 1][::-1]
            )

            # mutated individual have diff distance and fitness now
            # which will be computed in next generation in evaluate()
            individual.fitness = None
            individual.distance = None


class GeneticAlgorithm:
    """Generational genetic algorithm for the TSP.

    The initial random population is created in the constructor, so one
    instance corresponds to one independent run.

    Args:
        environment: TSP instance used for evaluation.
        selection: Parent selection strategy.
        crossover: Crossover operator.
        mutation: Mutation operator.
        population_size: Number of individuals (must be even).
        generations: Number of generations.
    """
    def __init__(
            self, 
            environment: TSPEnvironment,
            selection: SelectionStrategy,
            crossover: OrderCrossover,
            mutation: InversionMutation,
            population_size: int,
            generations: int
        ):
        self._environment = environment
        self._selection = selection
        self._crossover = crossover
        self._mutation = mutation
        self._population_size = population_size
        self._generations = generations

        self._init_population()

    def _init_population(self):
        self._population = []
        range_of_indices = np.arange(self._environment.num_cities)

        # create start population using random permutations
        random_genotype_permutations = np.array([
            np.random.permutation(range_of_indices)
            for _ in range(self._population_size)
        ])

        # for each random permutaion create Individual obj
        for permutation in random_genotype_permutations:
            self._population.append(
                Individual(
                    genotype=permutation,
                    distance=None,
                    fitness=None
                )
            )

        # evaluate every Individual - compute distance and fitness which is q(x)
        for individual in self._population:
            self._environment.evaluate(individual)

    def run(self) -> tuple[Individual, list[float]]:
        """Run the algorithm; each generation fully replaces the previous one.

        Returns:
            Tuple (best_individual, history). 
            `best_individual` is the best individual found in the whole run; 
            `history[t]` is the best tour
            length found up to generation t (history[0] is the initial population).
        """
        best_permutation = None
        best_distance = float("inf")

        # init best Individual and best distance from init population
        for individual in self._population:
            if individual.distance < best_distance:
                best_distance = individual.distance
                best_permutation = individual.copy()

        # track history of best distances 
        history = [best_distance]

        for _ in range(self._generations):    
            # select parents for cross over     
            parents: list[Individual] = self._selection.select(
                population=self._population,
                num_of_parents=self._population_size
            )

            # create next generation
            next_generation: list[Individual] = []
            for i in range(0, self._population_size, 2):
                descendant1, descendant2 = self._crossover.cross(
                    parent1=parents[i],
                    parent2=parents[i+1]
                )
                next_generation.append(descendant1)
                next_generation.append(descendant2)

            # mutate next generation
            for descendant in next_generation:
                self._mutation.mutate(individual=descendant)

            # compute distance and fitness for every new Individual and compare it with the best one
            for descendant in next_generation:
                self._environment.evaluate(individual=descendant)
                if descendant.distance < best_distance:
                    best_distance = descendant.distance
                    best_permutation = descendant.copy()

            history.append(best_distance)
            self._population = next_generation

        return best_permutation, history


@dataclass
class StrategyResult:
    mean_history: np.ndarray        # averaged convergence curve (Y-axis on the plot)
    std_history: np.ndarray         # standard deviation in each generation
    mean_final_distance: float      # mean final result (for the report table)
    std_final_distance: float       # standard deviation of final results
    best_final_distance: float      # best found distance across all runs
    worst_final_distance: float     # worst final result
    best_individual: Individual     # the best individual overall


@dataclass
class ExperimentComparison:
    crossover_prob: float
    mutation_prob: float
    roulette: StrategyResult
    tournament: StrategyResult


def _evaluate_strategy(
    environment: TSPEnvironment,
    selection: SelectionStrategy,
    crossover_prob: float,
    mutation_prob: float,
    population_size: int,
    generations: int,
    num_runs: int
) -> StrategyResult:
    histories = []
    final_distances = []
    best_overall_individual = None
    best_overall_distance = float("inf")

    crossover = OrderCrossover(probability_of_crossbreeding=crossover_prob)
    mutation = InversionMutation(probability_of_mutation=mutation_prob)

    for _ in range(num_runs):
        ga = GeneticAlgorithm(
            environment=environment,
            selection=selection,
            crossover=crossover,
            mutation=mutation,
            population_size=population_size,
            generations=generations
        )

        best_ind, history = ga.run()
        histories.append(history)
        final_distances.append(best_ind.distance)

        if best_ind.distance < best_overall_distance:
            best_overall_distance = best_ind.distance
            best_overall_individual = best_ind.copy()

    histories_matrix = np.array(histories)  # shape: (num_runs, generations + 1)
    final_distances_arr = np.array(final_distances)

    return StrategyResult(
        mean_history=np.mean(histories_matrix, axis=0),
        std_history=np.std(histories_matrix, axis=0),
        mean_final_distance=float(np.mean(final_distances_arr)),
        std_final_distance=float(np.std(final_distances_arr)),
        best_final_distance=float(np.min(final_distances_arr)),
        worst_final_distance=float(np.max(final_distances_arr)),
        best_individual=best_overall_individual
    )


def _print_stats(label: str, res: StrategyResult) -> None:
    # print statistics: min, mean +- std, max
    print(
        f"  {label:<18} | "
        f"Min: {res.best_final_distance:8.2f} | "
        f"Mean: {res.mean_final_distance:8.2f} ± {res.std_final_distance:7.2f} | "
        f"Max: {res.worst_final_distance:8.2f}"
    )


def tune_crossover_prob(
    environment: TSPEnvironment,
    pc_values: list[float],
    mutation_prob: float = 0.1,
    population_size: int = 100,
    generations: int = 500,
    num_runs: int = 25
) -> float:
    print("\n--- TABLE 1: Tuning pc for Roulette Selection ---")
    best_pc = pc_values[0]
    second_best_pc = pc_values[0]
    best_mean = float("inf")
    second_best_mean = float("inf")

    for pc in pc_values:
        res = _evaluate_strategy(
            environment=environment,
            selection=RouletteSelection(),
            crossover_prob=pc,
            mutation_prob=mutation_prob,
            population_size=population_size,
            generations=generations,
            num_runs=num_runs
        )
        _print_stats(f"pc = {pc:.2f}", res)

        if res.mean_final_distance < best_mean:
            second_best_mean = best_mean
            second_best_pc = best_pc

            best_mean = res.mean_final_distance
            best_pc = pc

        elif res.mean_final_distance < second_best_mean:
            second_best_mean = res.mean_final_distance
            second_best_pc = pc

    if isclose(best_pc, 0.0, abs_tol=1e-9):
        print(
            f"Best pc is {best_pc:.2f}, but to keep the algorithm generic "
            f"we select the 2nd best pc: {second_best_pc:.2f}"
        )
        return second_best_pc

    print(f"--> Selected best pc: {best_pc:.2f} (mean: {best_mean:.2f})")
    return best_pc


def tune_population_size(
    environment: TSPEnvironment,
    budget_splits: list[tuple[int, int]],
    crossover_prob: float,
    mutation_prob: float = 0.1,
    num_runs: int = 25
) -> tuple[int, int]:
    print(f"\n--- TABLE 2: Tuning (mu, tmax) for Roulette Selection (pc = {crossover_prob}) ---")
    best_split = budget_splits[0]
    best_mean = float("inf")

    for pop_size, gens in budget_splits:
        res = _evaluate_strategy(
            environment=environment,
            selection=RouletteSelection(),
            crossover_prob=crossover_prob,
            mutation_prob=mutation_prob,
            population_size=pop_size,
            generations=gens,
            num_runs=num_runs
        )
        _print_stats(f"mu={pop_size:<3}, tmax={gens:<4}", res)

        if res.mean_final_distance < best_mean:
            best_mean = res.mean_final_distance
            best_split = (pop_size, gens)

    print(f"--> Selected best (mu, tmax): {best_split[0]} x {best_split[1]} (mean: {best_mean:.2f})")
    return best_split


def run_experiment(
    environment: TSPEnvironment,
    crossover_prob: float,
    mutation_prob: float,
    population_size: int = 100,
    generations: int = 500,
    tournament_size: int = 2,
    num_runs: int = 25
) -> ExperimentComparison:
    roulette_res: StrategyResult = _evaluate_strategy(
        environment=environment,
        selection=RouletteSelection(),
        crossover_prob=crossover_prob,
        mutation_prob=mutation_prob,
        population_size=population_size,
        generations=generations,
        num_runs=num_runs
    )

    tournament_res: StrategyResult = _evaluate_strategy(
        environment=environment,
        selection=TournamentSelection(tournament_size=tournament_size),
        crossover_prob=crossover_prob,
        mutation_prob=mutation_prob,
        population_size=population_size,
        generations=generations,
        num_runs=num_runs
    )

    return ExperimentComparison(
        crossover_prob=crossover_prob,
        mutation_prob=mutation_prob,
        roulette=roulette_res,
        tournament=tournament_res
    )


def plot_comparisons_grid(
    comparisons: list[ExperimentComparison],
    filename: str = "comparison_grid_3a_3b.png"
) -> None:
    # create a 2x3 grid of subplots with shared Y-axis to compare both 3a and 3b
    _, axes = plt.subplots(nrows=2, ncols=3, figsize=(15, 8), sharey=True)
    axes_flat = axes.flatten()

    for idx, comp in enumerate(comparisons):
        ax = axes_flat[idx]
        generations_axis = np.arange(len(comp.roulette.mean_history))

        # curve and std band for Roulette Selection
        r_mean = comp.roulette.mean_history
        r_std = comp.roulette.std_history
        ax.plot(
            generations_axis,
            r_mean,
            label=f"Roulette (mean: {comp.roulette.mean_final_distance:.0f})",
            color="tab:blue"
        )
        ax.fill_between(
            generations_axis,
            r_mean - r_std,
            r_mean + r_std,
            color="tab:blue",
            alpha=0.2
        )

        # curve and std band for Tournament Selection
        t_mean = comp.tournament.mean_history
        t_std = comp.tournament.std_history
        ax.plot(
            generations_axis,
            t_mean,
            label=f"Tournament (mean: {comp.tournament.mean_final_distance:.0f})",
            color="tab:orange"
        )
        ax.fill_between(
            generations_axis,
            t_mean - t_std,
            t_mean + t_std,
            color="tab:orange",
            alpha=0.2
        )

        ax.set_title(f"p_m = {comp.mutation_prob} (p_c = {comp.crossover_prob})")
        ax.set_xlabel("Generation")
        if idx % 3 == 0:
            ax.set_ylabel("Mean Best Route Distance")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.6)

    # hide any unused subplots if len(comparisons) < 6
    for idx in range(len(comparisons), len(axes_flat)):
        axes_flat[idx].set_visible(False)

    plt.tight_layout()
    plt.savefig(fname=filename, dpi=300)
    plt.close()


if __name__ == "__main__":
    env = TSPEnvironment(file_path="./data/wi29.tsp")

    NUM_RUNS = 25
    START_PM = 0.10
    START_MU = 100
    START_TMAX = 500

    # Step 2 (Table 1): Tune crossover probability pc for Roulette Selection
    PC_CANDIDATES = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
    best_pc = tune_crossover_prob(
        environment=env,
        pc_values=PC_CANDIDATES,
        mutation_prob=START_PM,
        population_size=START_MU,
        generations=START_TMAX,
        num_runs=NUM_RUNS
    )

    # Step 2 (Table 2): Tune (mu, tmax) at constant FES budget (~50,000)
    # Note: mu must be even because crossover pairs parents with step 2
    BUDGET_SPLITS = [
        (26, 1923),
        (50, 1000),
        (100, 500),
        (200, 250),
        (400, 125)
    ]
    best_mu, best_tmax = tune_population_size(
        environment=env,
        budget_splits=BUDGET_SPLITS,
        crossover_prob=best_pc,
        mutation_prob=START_PM,
        num_runs=NUM_RUNS
    )

    # Steps 3a & 3b (Table 3 + Grid Plot): Test pm values and compare Roulette vs Tournament
    MUTATION_PROBS = [0.0, 0.02, 0.1, 0.3, 0.5, 0.8]
    all_results: list[ExperimentComparison] = []

    print(f"\n--- TABLE 3: Mutation (3a) & Selection Comparison (3b) (pc={best_pc}, mu={best_mu}, tmax={best_tmax}) ---")
    for pm in MUTATION_PROBS:
        print(f"\nRunning for p_m = {pm:.2f}...")
        comp = run_experiment(
            environment=env,
            crossover_prob=best_pc,
            mutation_prob=pm,
            population_size=best_mu,
            generations=best_tmax,
            tournament_size=2,
            num_runs=NUM_RUNS
        )
        all_results.append(comp)

        _print_stats("[Roulette]", comp.roulette)
        _print_stats("[Tournament]", comp.tournament)

    # save single 2x3 figure for all 6 pm configurations
    grid_filename = "comparison_grid_3a_3b.png"
    plot_comparisons_grid(all_results, filename=grid_filename)
    print(f"\nSaved combined convergence plot to {grid_filename}")