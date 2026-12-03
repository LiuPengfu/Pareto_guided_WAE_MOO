"""Original NSGA-II search, constraints and result calculations, without diagnostics."""
import numpy as np
import pandas as pd
import torch
from pareto_utils import (
    composition_sum_feasible, hvi_values,
    round_predictions, round_compositions,
)
TI_IDX, HF_IDX, ZR_IDX = 0, 3, 5

DEVICE = 'cpu'
DIM_ELEM = 8
DIM_PROC = 3
DIM_LATENT = 4
DIM_PROP = 2
TIHFZR_RANGE = (0.49, 0.51)
TI_RANGE = (0.2, 0.5)
HF_RANGE = (0.0, 0.25)
ZR_RANGE = (0.0, 0.1)
Z_CONSTRAINT = 'none'
Z_MAX = 3.0
ELEMENT_BOUNDS_PERCENT = {'Ti': (15.0, 55.0), 'Ni': (15.0, 55.0), 'Cu': (0.0, 25.0), 'Hf': (0.0, 25.0), 'Co': (0.0, 5.0), 'Zr': (0.0, 10.0), 'Pd': (0.0, 30.0), 'V': (0.0, 5.0)}
PERFORMANCE_BOUNDS = {'hysteresis_min': 3.0, 'enthalpy_min': -55.0, 'enthalpy_max': 0.0}
GENERATIONS = 10
POPULATION_SIZE = 30
NSGA_MUTATION_RATE = 0.1
NSGA_CROSSOVER_RATE = 0.8
NSGA_LATENT_RANGE = 0.1
NSGA_TOURNAMENT_SIZE = 2
element_cols = ['Ti', 'Ni', 'Cu', 'Hf', 'Co', 'Zr', 'Pd', 'V']
process_cols = ['CR', 'Atemp', 'Atime']
input_cols = element_cols + process_cols
target_cols = ['hysteresis', 'enthalpy']

def encode_data_to_latent(model, data, scaler_process):
    """Encode data to latent vectors"""
    element_data = data[element_cols].values
    process_data = data[process_cols].values
    input_data = np.concatenate([element_data, process_data], axis=1)
    input_data[:, :DIM_ELEM] = input_data[:, :DIM_ELEM] / 100.0
    input_data[:, DIM_ELEM:] = scaler_process.transform(input_data[:, DIM_ELEM:])
    model.eval()
    with torch.no_grad():
        input_tensor = torch.tensor(input_data, dtype=torch.float32)
        latent_vectors = model.encoder(input_tensor)
        return latent_vectors.numpy().astype(np.float32)

def fast_nondominated_sort(objectives):
    """
    Fast non-dominated sorting algorithm
    Returns a list of fronts, where each front is a list of indices
    """
    n = len(objectives)
    dominated_count = np.zeros(n, dtype=int)
    dominated_solutions = [[] for _ in range(n)]
    fronts = []
    for i in range(n):
        for j in range(n):
            if i != j:
                if objectives[i, 0] <= objectives[j, 0] and objectives[i, 1] <= objectives[j, 1] and (objectives[i, 0] < objectives[j, 0] or objectives[i, 1] < objectives[j, 1]):
                    dominated_count[j] += 1
                    dominated_solutions[i].append(j)
    current_front = []
    for i in range(n):
        if dominated_count[i] == 0:
            current_front.append(i)
    fronts.append(current_front)
    while current_front:
        next_front = []
        for i in current_front:
            for j in dominated_solutions[i]:
                dominated_count[j] -= 1
                if dominated_count[j] == 0:
                    next_front.append(j)
        if next_front:
            fronts.append(next_front)
        current_front = next_front
    return fronts

def encode_pareto_fronts_to_latent(model, data, fronts, scaler_process, num_fronts=1):
    """
    Encode specified number of Pareto fronts to latent space
    
    Args:
        model: Trained WAE model
        data: Original data DataFrame
        fronts: List of Pareto fronts (indices)
        scaler_process: Process parameter scaler
        num_fronts: Number of fronts to encode (default: 1, only first front)
    
    Returns:
        latent_vectors: Encoded latent vectors
        front_data: Data from selected fronts
    """
    selected_indices = []
    for i in range(min(num_fronts, len(fronts))):
        selected_indices.extend(fronts[i])
    front_data = data.iloc[selected_indices].copy()
    latent_vectors = encode_data_to_latent(model, front_data, scaler_process)
    return (latent_vectors, front_data)

class NSGAII:
    """
    NSGA-II algorithm for multi-objective optimization in latent space
    """

    def __init__(self, model, scaler_y, scaler_process, population_size=POPULATION_SIZE, generations=GENERATIONS, mutation_rate=0.1, crossover_rate=0.9, latent_range=NSGA_LATENT_RANGE):
        self.model = model
        self.scaler_y = scaler_y
        self.scaler_process = scaler_process
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.latent_range = latent_range
        self.latent_dim = DIM_LATENT
        self.history = {'generations': [], 'populations': [], 'objectives': [], 'fronts': []}

    def _is_feasible(self, elements_frac, process_orig):
        """
        Check feasibility of decoded elements and processes.
        Elements: per-element in [0,1], Ti/Hf/Zr ranges, (Ti+Hf+Zr) range, extra percentage bounds.
        Process: all > 0 (CR, Atemp, Atime) after inverse scaling.
        """
        if elements_frac.shape[0] != DIM_ELEM or process_orig.shape[0] != DIM_PROC:
            return False
        if np.any(elements_frac < -1e-08) or np.any(elements_frac > 1 + 1e-08):
            return False
        (ti, hf, zr) = (elements_frac[TI_IDX], elements_frac[HF_IDX], elements_frac[ZR_IDX])
        tihfzr_total = ti + hf + zr
        (total_min, total_max) = self.model.decoder.tihfzr_range
        (ti_min, ti_max) = (0.0, 1.0)
        (hf_min, hf_max) = (0.0, 1.0)
        (zr_min, zr_max) = (0.0, 1.0)
        if not total_min - 1e-06 <= float(tihfzr_total) <= total_max + 1e-06:
            return False
        if not ti_min - 1e-06 <= float(ti) <= ti_max + 1e-06:
            return False
        if not hf_min - 1e-06 <= float(hf) <= hf_max + 1e-06:
            return False
        if not zr_min - 1e-06 <= float(zr) <= zr_max + 1e-06:
            return False
        perc = elements_frac * 100.0
        for (idx, name) in enumerate(element_cols):
            (low, high) = ELEMENT_BOUNDS_PERCENT.get(name, (0.0, 100.0))
            if not low - 1e-06 <= float(perc[idx]) <= high + 1e-06:
                return False
        if np.any(process_orig < 0):
            return False
        return True

    def _is_feasible_z(self, z_vec):
        """
        Full feasibility on latent vector: element bounds, process bounds, and performance bounds.
        Performance constraints: hysteresis > 0, -60 < enthalpy < 0.
        """
        self.model.eval()
        with torch.no_grad():
            z_tensor = torch.tensor(z_vec.reshape(1, -1), dtype=torch.float32)
            x_recon = self.model.decoder(z_tensor)
            elements_frac = x_recon[0, :DIM_ELEM].numpy()
            process_norm = x_recon[0, DIM_ELEM:].numpy().reshape(1, -1)
            process_orig = self.scaler_process.inverse_transform(process_norm)[0]
            if not self._is_feasible(elements_frac, process_orig):
                return False
            y_pred = self.model.predictor(z_tensor).numpy()
            props = self.scaler_y.inverse_transform(y_pred)[0]
            hysteresis_val = float(props[0])
            enthalpy_val = float(props[1])
            if not hysteresis_val > PERFORMANCE_BOUNDS['hysteresis_min']:
                return False
            if not PERFORMANCE_BOUNDS['enthalpy_min'] < enthalpy_val < PERFORMANCE_BOUNDS['enthalpy_max']:
                return False
            return True

    def _resample_around(self, center, max_attempts=50):
        """Resample a valid latent around center within latent_range until feasible or attempts exhausted."""
        for _ in range(max_attempts):
            perturbation = np.random.uniform(-self.latent_range, self.latent_range, self.latent_dim)
            candidate = center + perturbation
            if Z_CONSTRAINT == 'clamp':
                candidate = np.clip(candidate, -Z_MAX, Z_MAX)
            elif Z_CONSTRAINT == 'sphere':
                norm = np.linalg.norm(candidate)
                if norm > Z_MAX:
                    candidate = candidate / norm * Z_MAX
            if self._is_feasible_z(candidate):
                return candidate
        return candidate

    def initialize_population(self, pareto_centers):
        """
        Initialize population around Pareto front centers
    
    Args:
            pareto_centers: numpy array of shape [n_centers, latent_dim]
    
    Returns:
            population: numpy array of shape [population_size, latent_dim]
        """
        n_centers = len(pareto_centers)
        individuals_per_center = self.population_size // n_centers
        remaining_individuals = self.population_size % n_centers
        population = []
        for (i, center) in enumerate(pareto_centers):
            n_individuals = individuals_per_center
            if i < remaining_individuals:
                n_individuals += 1
            for _ in range(n_individuals):
                individual = self._resample_around(center, max_attempts=100)
                population.append(individual)
        population = np.array(population)
        return population

    def evaluate_objectives(self, population):
        """
        Evaluate objectives for the population
        
        Args:
            population: numpy array of shape [population_size, latent_dim]
        
        Returns:
            objectives: numpy array of shape [population_size, 2] (hysteresis, enthalpy)
        """
        self.model.eval()
        objectives = []
        with torch.no_grad():
            for individual in population:
                z_tensor = torch.tensor(individual.reshape(1, -1), dtype=torch.float32)
                y_pred = self.model.predictor(z_tensor)
                properties = self.scaler_y.inverse_transform(y_pred.numpy())
                hysteresis = properties[0, 0]
                enthalpy = properties[0, 1]
                objectives.append([hysteresis, enthalpy])
        return np.array(objectives)

    def tournament_selection(self, population, objectives, tournament_size=2):
        """
        Tournament selection for parent selection
        
        Args:
            population: current population
            objectives: objective values
            tournament_size: size of tournament
        
        Returns:
            selected_indices: indices of selected parents
        """
        selected_indices = []
        for _ in range(len(population)):
            tournament_indices = np.random.choice(len(population), tournament_size, replace=False)
            tournament_objectives = objectives[tournament_indices]
            best_idx = tournament_indices[0]
            best_obj = tournament_objectives[0]
            for (i, idx) in enumerate(tournament_indices[1:], 1):
                obj = tournament_objectives[i]
                if obj[0] <= best_obj[0] and obj[1] <= best_obj[1] and (obj[0] < best_obj[0] or obj[1] < best_obj[1]):
                    best_idx = idx
                    best_obj = obj
            selected_indices.append(best_idx)
        return np.array(selected_indices)

    def crossover(self, parent1, parent2):
        """
        Simulated binary crossover (SBX)
        
        Args:
            parent1, parent2: parent solutions
        
        Returns:
            child1, child2: offspring solutions
        """
        if np.random.random() > self.crossover_rate:
            return (parent1.copy(), parent2.copy())
        eta_c = 20
        child1 = parent1.copy()
        child2 = parent2.copy()
        for i in range(len(parent1)):
            if np.random.random() < 0.5:
                if abs(parent1[i] - parent2[i]) > 1e-14:
                    if parent1[i] < parent2[i]:
                        (y1, y2) = (parent1[i], parent2[i])
                    else:
                        (y1, y2) = (parent2[i], parent1[i])
                    rand = np.random.random()
                    if rand <= 0.5:
                        beta = (2 * rand) ** (1 / (eta_c + 1))
                    else:
                        beta = (1 / (2 * (1 - rand))) ** (1 / (eta_c + 1))
                    child1[i] = 0.5 * (y1 + y2 - beta * (y2 - y1))
                    child2[i] = 0.5 * (y1 + y2 + beta * (y2 - y1))
                    child1[i] = np.clip(child1[i], -Z_MAX, Z_MAX)
                    child2[i] = np.clip(child2[i], -Z_MAX, Z_MAX)
        return (child1, child2)

    def mutate(self, individual):
        """
        Polynomial mutation
        
        Args:
            individual: solution to mutate
        
        Returns:
            mutated: mutated solution
        """
        if np.random.random() > self.mutation_rate:
            return individual.copy()
        mutated = individual.copy()
        eta_m = 20
        for i in range(len(individual)):
            if np.random.random() < 1.0 / len(individual):
                rand = np.random.random()
                if rand < 0.5:
                    delta = (2 * rand) ** (1 / (eta_m + 1)) - 1
                else:
                    delta = 1 - (2 * (1 - rand)) ** (1 / (eta_m + 1))
                mutated[i] += delta * self.latent_range
                mutated[i] = np.clip(mutated[i], -Z_MAX, Z_MAX)
        return mutated

    def calculate_crowding_distance(self, objectives, front_indices):
        """
        Calculate crowding distance for solutions in a front
        
        Args:
            objectives: objective values
            front_indices: indices of solutions in the front
        
        Returns:
            crowding_distances: crowding distances for each solution
        """
        if len(front_indices) <= 2:
            return np.full(len(front_indices), float('inf'))
        front_objectives = objectives[front_indices]
        crowding_distances = np.zeros(len(front_indices))
        for obj_idx in range(objectives.shape[1]):
            sorted_indices = np.argsort(front_objectives[:, obj_idx])
            crowding_distances[sorted_indices[0]] = float('inf')
            crowding_distances[sorted_indices[-1]] = float('inf')
            obj_range = front_objectives[sorted_indices[-1], obj_idx] - front_objectives[sorted_indices[0], obj_idx]
            if obj_range > 0:
                for i in range(1, len(front_indices) - 1):
                    distance = (front_objectives[sorted_indices[i + 1], obj_idx] - front_objectives[sorted_indices[i - 1], obj_idx]) / obj_range
                    crowding_distances[sorted_indices[i]] += distance
        return crowding_distances

    def select_survivors(self, population, objectives):
        """
        Select survivors using non-dominated sorting and crowding distance
        
        Args:
            population: current population
            objectives: objective values
        
        Returns:
            new_population: selected population
        """
        fronts = fast_nondominated_sort(objectives)
        new_population = []
        remaining_slots = self.population_size
        for front in fronts:
            if len(new_population) + len(front) <= self.population_size:
                new_population.extend(front)
                remaining_slots -= len(front)
            else:
                if remaining_slots > 0:
                    crowding_distances = self.calculate_crowding_distance(objectives, front)
                    sorted_indices = np.argsort(crowding_distances)[::-1]
                    selected_from_front = sorted_indices[:remaining_slots]
                    new_population.extend([front[i] for i in selected_from_front])
                break
        return np.array([population[i] for i in new_population])

    def optimize(self, pareto_centers):
        """
        Run NSGA-II optimization
        
        Args:
            pareto_centers: initial Pareto front centers in latent space
        
        Returns:
            final_population: final population
            final_objectives: final objective values
            history: optimization history
        """
        population = self.initialize_population(pareto_centers)
        for generation in range(self.generations):
            objectives = self.evaluate_objectives(population)
            self.history['generations'].append(generation)
            self.history['populations'].append(population.copy())
            self.history['objectives'].append(objectives.copy())
            fronts = fast_nondominated_sort(objectives)
            self.history['fronts'].append(fronts)
            if generation < self.generations - 1:
                selected_indices = self.tournament_selection(population, objectives)
                selected_population = population[selected_indices]
                offspring = []
                for i in range(0, len(selected_population), 2):
                    if i + 1 < len(selected_population):
                        parent1 = selected_population[i]
                        parent2 = selected_population[i + 1]
                        attempts = 0
                        (child1, child2) = (parent1.copy(), parent2.copy())
                        while attempts < 60:
                            (c1, c2) = self.crossover(parent1, parent2)
                            c1 = self.mutate(c1)
                            c2 = self.mutate(c2)
                            ok1 = self._is_feasible_z(c1)
                            ok2 = self._is_feasible_z(c2)
                            if ok1 and ok2:
                                (child1, child2) = (c1, c2)
                                break
                            if not ok1:
                                c1 = self._resample_around(parent1, max_attempts=30)
                                if self._is_feasible_z(c1):
                                    child1 = c1
                                    ok1 = True
                            if not ok2:
                                c2 = self._resample_around(parent2, max_attempts=30)
                                if self._is_feasible_z(c2):
                                    child2 = c2
                                    ok2 = True
                            if ok1 and ok2:
                                break
                            attempts += 1
                        offspring.extend([child1, child2])
                    else:
                        parent = selected_population[i]
                        attempts = 0
                        child = parent.copy()
                        while attempts < 60:
                            c = self.mutate(parent)
                            if self._is_feasible_z(c):
                                child = c
                                break
                            c = self._resample_around(parent, max_attempts=30)
                            if self._is_feasible_z(c):
                                child = c
                                break
                            attempts += 1
                        offspring.append(child)
                combined_population = np.vstack([population, np.array(offspring)])
                combined_objectives = self.evaluate_objectives(combined_population)
                population = self.select_survivors(combined_population, combined_objectives)
        final_objectives = self.evaluate_objectives(population)
        return (population, final_objectives, self.history)

def run_individual_nsga_optimizations(model, scaler_y, scaler_process, pareto_centers, population_size=POPULATION_SIZE, generations=GENERATIONS, latent_range=NSGA_LATENT_RANGE):
    """
    Run NSGA-II optimization for each Pareto center individually
    
    Args:
        model: Trained WAE model
        scaler_y: Property scaler
        scaler_process: Process parameter scaler
        pareto_centers: Initial Pareto front centers in latent space
        population_size: Population size (default: 20)
        generations: Number of generations (default: 20)
        latent_range: Range for sampling around centers (default: 0.1)
    
    Returns:
        all_results: Dictionary containing results for each center
    """
    n_centers = len(pareto_centers)
    all_results = {'centers': [], 'final_populations': [], 'final_objectives': [], 'histories': [], 'best_solutions': [], 'optimization_summary': []}
    for (i, center) in enumerate(pareto_centers):
        nsga_optimizer = NSGAII(model=model, scaler_y=scaler_y, scaler_process=scaler_process, population_size=population_size, generations=generations, latent_range=latent_range)
        center_array = center.reshape(1, -1)
        (final_population, final_objectives, history) = nsga_optimizer.optimize(center_array)
        best_hysteresis_idx = np.argmin(final_objectives[:, 0])
        best_enthalpy_idx = np.argmin(final_objectives[:, 1])
        best_solution = {'center_index': i, 'best_hysteresis': {'value': final_objectives[best_hysteresis_idx, 0], 'enthalpy': final_objectives[best_hysteresis_idx, 1], 'latent_vector': final_population[best_hysteresis_idx]}, 'best_enthalpy': {'value': final_objectives[best_enthalpy_idx, 1], 'hysteresis': final_objectives[best_enthalpy_idx, 0], 'latent_vector': final_population[best_enthalpy_idx]}}
        all_results['centers'].append(center)
        all_results['final_populations'].append(final_population)
        all_results['final_objectives'].append(final_objectives)
        all_results['histories'].append(history)
        all_results['best_solutions'].append(best_solution)
        optimization_summary = {'center_index': i, 'final_population_size': len(final_population), 'hysteresis_range': (final_objectives[:, 0].min(), final_objectives[:, 0].max()), 'enthalpy_range': (final_objectives[:, 1].min(), final_objectives[:, 1].max()), 'best_hysteresis': best_solution['best_hysteresis']['value'], 'best_enthalpy': best_solution['best_enthalpy']['value']}
        all_results['optimization_summary'].append(optimization_summary)
    return all_results

def decode_elements_process_from_z(model, scaler_process, z_population):
    """Decode latent vectors to elements (%) and process (original scale)."""
    if len(z_population) == 0:
        return (np.zeros((0, DIM_ELEM), dtype=np.float32), np.zeros((0, DIM_PROC), dtype=np.float32))
    model.eval()
    with torch.no_grad():
        z_tensor = torch.tensor(z_population, dtype=torch.float32)
        x_recon = model.decoder(z_tensor)
        elements_pct = (x_recon[:, :DIM_ELEM].detach().numpy() * 100.0).astype(np.float32)
        process_orig = scaler_process.inverse_transform(x_recon[:, DIM_ELEM:].detach().numpy()).astype(np.float32)
    return (elements_pct, process_orig)

def compute_generation_metrics(model, scaler_process, scaler_y, final_population, final_objectives, train_data_elements_pct, initial_objectives):
    """Compute validity, uniqueness, novelty, diversity, and hypervolume improvement for final generation.
    - validity: fraction of feasible+performance-satisfying points
    - uniqueness: unique compositions (rounded 1 decimal) / valid count
    - novelty: fraction of valid compositions whose min L2 distance to training set > 1.0 (percent units)
    - diversity: average pairwise L2 distance within valid compositions (percent units)
    - hypervolume improvement: HV(measured initial UNION valid points) - HV(measured initial)
    Returns dict of metrics.
    """
    (z_filt, obj_filt) = filter_feasible_results(model, scaler_process, scaler_y, final_population, final_objectives)
    obj_filt = round_predictions(obj_filt)
    valid_count = len(z_filt)
    total_count = len(final_population)
    validity = float(valid_count) / float(total_count) if total_count > 0 else 0.0
    (elems_pct_valid, _) = decode_elements_process_from_z(model, scaler_process, z_filt)
    elems_pct_valid = np.round(elems_pct_valid, 1)
    if valid_count > 0:
        uniq_rows = np.unique(elems_pct_valid, axis=0)
        uniqueness = float(len(uniq_rows)) / float(valid_count)
    else:
        uniqueness = 0.0
    novelty = 0.0
    avg_min_dist = 0.0
    if valid_count > 0 and len(train_data_elements_pct) > 0:
        dists = []
        for v in elems_pct_valid:
            diff = train_data_elements_pct - v
            minsq = np.min(np.sum(diff * diff, axis=1))
            dists.append(np.sqrt(minsq))
        dists = np.array(dists)
        avg_min_dist = float(np.mean(dists))
        novelty = float(np.mean(dists > 1.0))
    diversity = 0.0
    if valid_count > 1:
        sum_d = 0.0
        cnt = 0
        for i in range(valid_count):
            di = elems_pct_valid[i + 1:] - elems_pct_valid[i]
            if di.size > 0:
                dd = np.sqrt(np.sum(di * di, axis=1))
                sum_d += float(np.sum(dd))
                cnt += dd.shape[0]
        diversity = float(sum_d / cnt) if cnt > 0 else 0.0
    hv_metrics = hvi_values(initial_objectives, obj_filt)
    hv_improvement = hv_metrics['hv_improvement']
    return {'validity': validity, 'uniqueness': uniqueness, 'novelty': novelty, 'avg_min_distance_to_train': avg_min_dist, 'diversity': diversity, 'hypervolume_improvement': hv_improvement, **hv_metrics, 'valid_count': valid_count, 'total_count': total_count}

def aggregate_optimized_results(all_results):
    """
    Aggregate final populations and objectives from individual NSGA runs
    Returns concatenated arrays: all_populations [N, dim_z], all_objectives [N, 2]
    """
    final_pops = []
    final_objs = []
    for (pop, obj) in zip(all_results['final_populations'], all_results['final_objectives']):
        final_pops.append(pop)
        final_objs.append(obj)
    if len(final_pops) == 0:
        return (np.zeros((0, DIM_LATENT), dtype=np.float32), np.zeros((0, 2), dtype=np.float32))
    all_populations = np.vstack(final_pops).astype(np.float32)
    all_objectives = np.vstack(final_objs).astype(np.float32)
    return (all_populations, all_objectives)

def dominates(a, b):
    """
    Check if objective vector a dominates b (minimization for both objectives)
    """
    return (a[0] <= b[0] and a[1] <= b[1]) and (a[0] < b[0] or a[1] < b[1])

def filter_feasible_results(model, scaler_process, scaler_y, z_population, objectives):
    """
    Filter out any points that violate element bounds, process bounds, or performance bounds.
    Returns filtered (z_population_filtered, objectives_filtered) with the same order preserved.
    """
    objectives = round_predictions(objectives)
    if len(z_population) == 0:
        return (z_population, objectives)
    model.eval()
    keep_indices = []
    with torch.no_grad():
        z_tensor = torch.tensor(z_population, dtype=torch.float32)
        x_recon = model.decoder(z_tensor)
        elements_frac = round_compositions(x_recon[:, :DIM_ELEM].numpy())
        process_norm = x_recon[:, DIM_ELEM:].numpy()
        process_orig = scaler_process.inverse_transform(process_norm)
        y_pred = model.predictor(z_tensor).numpy()
        props = round_predictions(scaler_y.inverse_transform(y_pred))
        (total_min, total_max) = model.decoder.tihfzr_range
        (ti_min, ti_max) = (0.0, 1.0)
        (hf_min, hf_max) = (0.0, 1.0)
        (zr_min, zr_max) = (0.0, 1.0)
        for i in range(z_population.shape[0]):
            elems = elements_frac[i]
            if not composition_sum_feasible(elems):
                continue
            proc = process_orig[i]
            if elems.shape[0] != DIM_ELEM:
                continue
            if np.any(elems < -1e-08) or np.any(elems > 1 + 1e-08):
                continue
            (ti, hf, zr) = (elems[TI_IDX], elems[HF_IDX], elems[ZR_IDX])
            tihfzr_total = float(ti + hf + zr)
            if not total_min - 1e-06 <= tihfzr_total <= total_max + 1e-06:
                continue
            if not ti_min - 1e-06 <= float(ti) <= ti_max + 1e-06:
                continue
            if not hf_min - 1e-06 <= float(hf) <= hf_max + 1e-06:
                continue
            if not zr_min - 1e-06 <= float(zr) <= zr_max + 1e-06:
                continue
            perc = elems * 100.0
            ok_elem = True
            for (idx, name) in enumerate(element_cols):
                (low, high) = ELEMENT_BOUNDS_PERCENT.get(name, (0.0, 100.0))
                if not low - 0.1 <= float(perc[idx]) <= high + 0.1:
                    ok_elem = False
                    break
            if not ok_elem:
                continue
            if np.any(proc < 0):
                continue
            try:
                aidx = process_cols.index('Atemp')
                if not float(proc[aidx]) < 1773.0:
                    continue
            except Exception:
                pass
            hysteresis_val = float(props[i, 0])
            enthalpy_val = float(props[i, 1])
            if not hysteresis_val > PERFORMANCE_BOUNDS['hysteresis_min']:
                continue
            if not PERFORMANCE_BOUNDS['enthalpy_min'] < enthalpy_val < PERFORMANCE_BOUNDS['enthalpy_max']:
                continue
            keep_indices.append(i)
    if len(keep_indices) == 0:
        return (np.zeros((0, DIM_LATENT), dtype=np.float32), np.zeros((0, 2), dtype=np.float32))
    keep_indices = np.array(keep_indices, dtype=int)
    return (z_population[keep_indices], objectives[keep_indices])

def filter_better_than_initial(initial_pareto_obj, optimized_obj):
    """
    Return indices of optimized_obj that dominate at least one point on initial Pareto front
    and are not dominated by any initial Pareto point.
    """
    better_indices = []
    for (i, o) in enumerate(optimized_obj):
        dominates_any = any((dominates(o, p) for p in initial_pareto_obj))
        dominated_by_any = any((dominates(p, o) for p in initial_pareto_obj))
        if dominates_any and (not dominated_by_any):
            better_indices.append(i)
    return np.array(better_indices, dtype=int)
