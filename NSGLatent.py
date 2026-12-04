"""Optimize each measured Pareto center with the original latent NSGA-II search."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

import nsga_core as core
from data_utils import (
    BASE_DIR, DATA_PATH, MODEL_DIR, ELEMENT_COLUMNS, PROCESS_COLUMNS,
    INPUT_COLUMNS, TARGET_COLUMNS, load_training_data, set_seed, create_output_dir,
)
from wae_model import WVAE
from pareto_utils import HV_REFERENCE


def load_bundle(model_dir, checkpoint):
    root = Path(model_dir).resolve()
    scaler_y = joblib.load(root / "scaler_y_hierarchical.pkl")
    if scaler_y.mean_[1] <= 0:
        raise ValueError("This model uses negative enthalpy labels. Retrain with positive enthalpy data.")
    model = WVAE(input_dim=11, hidden_dim=400, latent_dim=4,
                 tihfzr_range=core.TIHFZR_RANGE)
    model.load_state_dict(torch.load(
        root / checkpoint, map_location="cpu", weights_only=True
    ))
    model.eval()
    return (
        model, scaler_y,
        joblib.load(root / "scaler_process_hierarchical.pkl"),
    )


def result_frame(model, scaler_process, latent, objectives):
    elements, processes = core.decode_elements_process_from_z(model, scaler_process, latent)
    frame = pd.DataFrame(np.round(elements, 1), columns=ELEMENT_COLUMNS)
    frame["CR"] = processes[:, 0].round(1)
    frame["Atemp"] = np.rint(processes[:, 1]).astype(np.int32)
    frame["Atime"] = processes[:, 2].round(1)
    frame[TARGET_COLUMNS] = objectives
    return frame


def optimize(args):
    if (args.population_size < 2 or args.generations < 1 or args.num_fronts < 1
            or args.latent_range < 0):
        raise ValueError("Invalid optimization parameters.")
    if args.threads is not None:
        if args.threads < 1:
            raise ValueError("threads must be positive.")
        torch.set_num_threads(args.threads)
    data = load_training_data(args.data)
    config_path = Path(args.model_dir) / "model_config.json"
    if config_path.exists():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config["data_sha256"] != hashlib.sha256(Path(args.data).read_bytes()).hexdigest():
            raise ValueError("Workbook differs from the data used to train this model.")
    set_seed(args.seed)
    model, scaler_y, scaler_process = load_bundle(args.model_dir, args.checkpoint)
    output = create_output_dir(args.output_dir)
    objectives = data[TARGET_COLUMNS].to_numpy()
    fronts = core.fast_nondominated_sort(objectives)
    centers, _ = core.encode_pareto_fronts_to_latent(
        model, data, fronts, scaler_process, num_fronts=min(args.num_fronts, len(fronts))
    )
    results = core.run_individual_nsga_optimizations(
        model, scaler_y, scaler_process, centers,
        population_size=args.population_size, generations=args.generations,
        latent_range=args.latent_range,
    )
    np.save(output / "individual_nsga_results.npy", results)
    summaries = []
    for item in results["optimization_summary"]:
        summaries.append({
            "center_index": item["center_index"],
            "final_population_size": item["final_population_size"],
            "hysteresis_min": item["hysteresis_range"][0],
            "hysteresis_max": item["hysteresis_range"][1],
            "enthalpy_min": item["enthalpy_range"][0],
            "enthalpy_max": item["enthalpy_range"][1],
            "best_hysteresis": item["best_hysteresis"],
            "best_enthalpy": item["best_enthalpy"],
        })
    pd.DataFrame(summaries).to_csv(output / "optimization_summary.csv", index=False)
    latent, predicted = core.aggregate_optimized_results(results)
    latent, predicted = core.filter_feasible_results(
        model, scaler_process, scaler_y, latent, predicted
    )
    final_fronts = core.fast_nondominated_sort(predicted) if len(predicted) else []
    pareto_indices = final_fronts[0] if final_fronts else []
    better_indices = core.filter_better_than_initial(objectives[fronts[0]], predicted)
    frame = result_frame(model, scaler_process, latent, predicted)
    frame.to_csv(output / "optimized_all_compositions.csv", index=False)
    # Preserve the source's composition-based deduplication for exported Pareto rows.
    frame.iloc[pareto_indices].drop_duplicates(subset=ELEMENT_COLUMNS).to_csv(
        output / "optimized_pareto_front.csv", index=False
    )
    frame.iloc[better_indices].to_csv(output / "optimized_better_than_initial.csv", index=False)
    np.save(output / "optimized_latent.npy", latent)
    np.save(output / "optimized_objectives.npy", predicted)
    metrics = core.compute_generation_metrics(
        model, scaler_process, scaler_y, latent, predicted,
        data[ELEMENT_COLUMNS].to_numpy(dtype=np.float32), objectives,
    )
    pd.DataFrame([metrics]).to_csv(output / "optimization_metrics.csv", index=False)
    run_config = {
        **vars(args), "data_sha256": hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256(
            (Path(args.model_dir) / args.checkpoint).read_bytes()).hexdigest(),
        "decoder_range": list(core.TIHFZR_RANGE),
        "element_bounds_percent": core.ELEMENT_BOUNDS_PERCENT,
        "performance_bounds": core.PERFORMANCE_BOUNDS,
        "objective_directions": {"hysteresis": "minimize", "enthalpy": "maximize"},
        "hv_reference": list(HV_REFERENCE),
    }
    (output / "optimization_config.json").write_text(
        json.dumps(run_config, indent=2), encoding="utf-8"
    )
    print(
        f"Optimization results: feasible={len(frame)}, Pareto={len(pareto_indices)}, "
        f"better_than_initial={len(better_indices)}, "
        f"HV_improvement={metrics['hv_improvement']:.6f}", flush=True,
    )
    print(f"Saved optimization results: {output}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DATA_PATH))
    parser.add_argument("--model-dir", default=str(MODEL_DIR))
    parser.add_argument("--checkpoint", default="wae_model_hierarchical_epoch_1400.pth")
    parser.add_argument("--output-dir", default=str(BASE_DIR / "outputs" / "optimization"))
    parser.add_argument("--num-fronts", type=int, default=1)
    parser.add_argument("--population-size", type=int, default=core.POPULATION_SIZE)
    parser.add_argument("--generations", type=int, default=core.GENERATIONS)
    parser.add_argument("--latent-range", type=float, default=core.NSGA_LATENT_RANGE)
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--run-individual-nsga", action="store_true",
                        help="Accepted for compatibility; individual mode is always used.")
    return parser.parse_args()


if __name__ == "__main__":
    optimize(parse_args())
