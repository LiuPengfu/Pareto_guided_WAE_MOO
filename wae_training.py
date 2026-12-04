"""Train the hierarchical WAE on training_data.xlsx."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from data_utils import (
    DATA_PATH, MODEL_DIR, ELEMENT_COLUMNS, PROCESS_COLUMNS, INPUT_COLUMNS,
    TARGET_COLUMNS, load_training_data, set_seed, create_output_dir,
)
from wae_model import WVAE, compute_mmd, mixed_loss


def train(args):
    if (args.epochs < 1 or args.batch_size < 1 or args.warmup_epochs < 0
            or args.checkpoint_every < 1 or args.log_every < 1 or args.lr <= 0):
        raise ValueError("Invalid training parameters.")
    if args.threads is not None:
        if args.threads < 1:
            raise ValueError("threads must be positive.")
        torch.set_num_threads(args.threads)
    data = load_training_data(args.data)
    output = create_output_dir(args.output_dir)
    set_seed(args.seed)
    elements = data[ELEMENT_COLUMNS].to_numpy(dtype=np.float32) / 100.0
    processes = data[PROCESS_COLUMNS].to_numpy(dtype=np.float32)
    targets = data[TARGET_COLUMNS].to_numpy()
    scaler_process = StandardScaler().fit(processes)
    scaler_y = StandardScaler().fit(targets)
    inputs = np.concatenate(
        [elements, scaler_process.transform(processes)], axis=1
    ).astype(np.float32)
    dataset = TensorDataset(
        torch.tensor(inputs, dtype=torch.float32),
        torch.tensor(scaler_y.transform(targets), dtype=torch.float32),
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    model = WVAE(input_dim=11, hidden_dim=400, latent_dim=4, tihfzr_range=(0.45, 0.55))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    joblib.dump(scaler_y, output / "scaler_y_hierarchical.pkl")
    joblib.dump(scaler_process, output / "scaler_process_hierarchical.pkl")
    config = {
        **vars(args), "data": str(Path(args.data).resolve()), "output_dir": str(output),
        "data_sha256": hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
        "samples": len(data), "input_columns": INPUT_COLUMNS,
        "target_columns": TARGET_COLUMNS, "decoder_range": [0.45, 0.55],
        "enthalpy_representation": "positive_magnitude",
        "loss": "1.2*BCE + 5*process_MSE + 0.1*MMD; add 1.5*property_MSE after warmup",
        "epoch_index": "zero-based; epoch_1400 means 1401 completed epochs",
    }
    (output / "model_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    fields = [
        "epoch", "epoch_index", "total_loss", "reconstruction_loss", "element_loss",
        "process_loss", "mmd_loss", "property_loss", "property_loss_weight",
    ]
    model.train()
    with (output / "training_history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for epoch in range(args.epochs):
            losses = []
            for inputs_batch, targets_batch in loader:
                reconstruction, latent, prediction = model(inputs_batch)
                prior = torch.randn_like(latent)
                element, process = mixed_loss(reconstruction, inputs_batch)
                reconstruction_loss = 1.2 * element + 5.0 * process
                mmd = compute_mmd(latent, prior)
                property_loss = F.mse_loss(prediction, targets_batch)
                total = reconstruction_loss + 0.1 * mmd
                if epoch >= args.warmup_epochs:
                    total = total + 1.5 * property_loss
                optimizer.zero_grad()
                total.backward()
                optimizer.step()
                losses.append([
                    total.item(), reconstruction_loss.item(), element.item(),
                    process.item(), mmd.item(), property_loss.item(),
                ])
            averages = np.mean(losses, axis=0)
            weight = 1.5 if epoch >= args.warmup_epochs else 0.0
            writer.writerow(dict(zip(fields, [epoch + 1, epoch, *averages, weight])))
            handle.flush()
            if epoch == 0 or (epoch + 1) % args.log_every == 0 or epoch + 1 == args.epochs:
                print(
                    f"Epoch {epoch + 1}/{args.epochs} | Total={averages[0]:.6f} | "
                    f"Recon={averages[1]:.6f} | MMD={averages[4]:.6f} | "
                    f"Property={averages[5]:.6f}", flush=True,
                )
            if epoch >= args.warmup_epochs and (
                epoch - args.warmup_epochs
            ) % args.checkpoint_every == 0:
                path = output / f"wae_model_hierarchical_epoch_{epoch}.pth"
                torch.save(model.state_dict(), path)
                print(f"Saved model: {path}", flush=True)
            torch.save(model.state_dict(), output / "wae_model_hierarchical_final.pth")
    print(f"Saved model: {output / 'wae_model_hierarchical_final.pth'}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(DATA_PATH))
    parser.add_argument("--output-dir", default=str(MODEL_DIR))
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--warmup-epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--threads", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
