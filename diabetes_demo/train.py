"""Huấn luyện và so sánh ba mô hình deep learning với hai baseline."""
from __future__ import annotations
import copy
import hashlib
import json
import random
from datetime import datetime, timezone
import importlib.metadata
from uuid import uuid4

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay, brier_score_loss, average_precision_score, balanced_accuracy_score,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import encode_features, load_dataset, make_preprocessor, split_dataset
from .config import setting
from .dataset_repository import load_dataset_from_database
from .database import EvaluationMetric, ModelVersion, TrainingRun
from .storage import DemoStore
from .model import DiabetesMLP, FTTransformer, TabularResNet
from .paths import ML, RAW
from .schema import BINARY_FEATURES, FEATURES, NUMERIC_FEATURES
from .data import DATASET_REF

BATCH_SIZE = 512
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001

def classification_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict:
    """Ngưỡng 0.5 cố định trước khi xem test; positive class = nhãn Positive."""
    predicted = (scores >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) == 2 else None,
        "brier_score": float(brier_score_loss(y_true, scores)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "confusion_matrix": confusion_matrix(y_true, predicted, labels=[0, 1]).tolist(),
    }


def fit_network(model: nn.Module, name: str, arrays: dict, targets: dict,
                seed: int, max_epochs: int, patience: int) -> tuple[list[dict], int]:
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_fn = nn.BCEWithLogitsLoss()
    train_data = TensorDataset(torch.from_numpy(arrays["train"]), torch.from_numpy(targets["train"]))
    loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, generator=torch.Generator().manual_seed(seed))
    val_x = torch.from_numpy(arrays["validation"]).split(BATCH_SIZE)
    val_y = torch.from_numpy(targets["validation"]).split(BATCH_SIZE)
    history, best_loss, best_state, best_epoch, stale = [], float("inf"), None, 0, 0
    print(f"Training {name}", flush=True)
    for epoch in range(1, max_epochs + 1):
        model.train()
        loss_sum = 0.0
        for inputs, labels in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(inputs), labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(labels)
        model.eval()
        with torch.inference_mode():
            val_sum = sum(loss_fn(model(inputs), labels).item() * len(labels)
                          for inputs, labels in zip(val_x, val_y))
        val_loss = val_sum / len(targets["validation"])
        history.append({"epoch": epoch, "train_loss": loss_sum / len(train_data), "validation_loss": val_loss})
        if epoch % 10 == 0:
            print(f"{name} epoch {epoch}: train BCE={history[-1]['train_loss']:.5f}, validation BCE={val_loss:.5f}", flush=True)
        if val_loss < best_loss - 1e-5:
            best_loss, best_state, best_epoch, stale = val_loss, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
        if stale >= patience:
            break
    if best_state is None:
        raise RuntimeError(f"{name} không tạo được checkpoint với validation loss hữu hạn.")
    model.load_state_dict(best_state)
    return history, best_epoch


@torch.inference_mode()
def predict_scores(model: nn.Module, array: np.ndarray) -> np.ndarray:
    model.eval()
    batches = torch.from_numpy(array).split(BATCH_SIZE)
    return torch.cat([torch.sigmoid(model(batch)) for batch in batches]).numpy()


def run_training(seed: int = 42, max_epochs: int = 100, patience: int = 12,
                 data_source: str | None = None) -> dict:
    """Chọn checkpoint bằng validation BCE; chỉ đánh giá test ở cuối pipeline."""
    if max_epochs < 1 or patience < 1:
        raise ValueError("max_epochs và patience phải lớn hơn 0")
    ML.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data_source = data_source or setting("TRAINING_DATA_SOURCE", "csv")
    store = None
    if data_source == "database":
        store = DemoStore(create_schema=False)
        frame, stats = load_dataset_from_database(store)
    elif data_source == "csv":
        frame, stats = load_dataset()
    else:
        raise ValueError("data_source phải là 'database' hoặc 'csv'")
    training_run_id = str(uuid4())
    if store:
        with store.sessions.begin() as session:
            session.add(TrainingRun(
                id=training_run_id, dataset_version_id=int(stats["dataset_version_id"]), status="running",
                seed=seed, config_json={"max_epochs": max_epochs, "patience": patience, "data_source": data_source},
            ))
    splits = split_dataset(frame, seed)
    features = encode_features(frame)
    preprocessor = make_preprocessor()
    # Cả imputer và scaler chỉ nhìn thấy train.
    arrays = {"train": preprocessor.fit_transform(features.iloc[splits["train"]]).astype(np.float32)}
    for name in ["validation", "test"]:
        arrays[name] = preprocessor.transform(features.iloc[splits[name]]).astype(np.float32)
    targets = {name: frame.iloc[index].target.to_numpy(dtype=np.float32) for name, index in splits.items()}
    for left, right in [("train", "test"), ("train", "validation"), ("validation", "test")]:
        if set(frame.iloc[splits[left]].group) & set(frame.iloc[splits[right]].group):
            raise RuntimeError("Phát hiện group leakage!")

    input_dim = arrays["train"].shape[1]
    numeric_count = len(NUMERIC_FEATURES) + len(BINARY_FEATURES)
    encoder = preprocessor.named_transformers_["categorical"].named_steps["onehot"]
    categorical_sizes = tuple(len(categories) for categories in encoder.categories_)
    model_specs = {
        "MLP": (DiabetesMLP, {"input_dim": input_dim}, "mlp",
                f"{input_dim} -> 16 ReLU Dropout(0.1) -> 8 ReLU -> 1 logit"),
        "Tabular ResNet": (TabularResNet, {"input_dim": input_dim}, "tabular_resnet",
                           "Projection -> two residual blocks, width 32 -> 1 logit"),
        "FT-Transformer": (FTTransformer, {"numeric_count": numeric_count, "categorical_sizes": categorical_sizes},
                           "ft_transformer", "Feature tokens and CLS -> two attention blocks, width 16 -> 1 logit"),
    }
    networks, histories, deep_learning = {}, {}, {}
    for name, (model_class, kwargs, slug, architecture) in model_specs.items():
        torch.manual_seed(seed)
        model = model_class(**kwargs)
        history, best_epoch = fit_network(model, name, arrays, targets, seed, max_epochs, patience)
        networks[name] = model
        histories[name] = history
        deep_learning[name] = {
            "architecture": architecture,
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "checkpoint": f"{slug}.pt",
            "constructor_args": kwargs,
            "epochs_run": len(history),
            "best_epoch": best_epoch,
            "best_validation_loss": history[best_epoch - 1]["validation_loss"],
        }

    baseline = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
    baseline.fit(arrays["train"], targets["train"])
    majority = DummyClassifier(strategy="most_frequent").fit(arrays["train"], targets["train"])
    scores = {name: predict_scores(model, arrays["test"]) for name, model in networks.items()}
    scores["Logistic Regression"] = baseline.predict_proba(arrays["test"])[:, 1]
    scores["Majority baseline"] = majority.predict_proba(arrays["test"])[:, 1]
    metrics = {name: classification_metrics(targets["test"], predicted) for name, predicted in scores.items()}
    for name, model in networks.items():
        torch.save(model.state_dict(), ML / deep_learning[name]["checkpoint"])
    joblib.dump(preprocessor, ML / "preprocessor.joblib")
    joblib.dump(baseline, ML / "logistic.joblib")
    pd.DataFrame([dict(row, model=name) for name, history in histories.items() for row in history]).to_csv(
        ML / "training_history.csv", index=False,
    )
    pd.concat([frame.iloc[index][["source_row", "group", "target"]].assign(split=name)
               for name, index in splits.items()]).to_csv(ML / "splits.csv", index=False)
    pd.DataFrame({"source_row": frame.iloc[splits["test"]].source_row.to_numpy(),
                  "y_true": targets["test"].astype(int), "mlp_score": scores["MLP"],
                  "logistic_score": scores["Logistic Regression"], "tabular_resnet_score": scores["Tabular ResNet"],
                  "ft_transformer_score": scores["FT-Transformer"], "majority_score": scores["Majority baseline"],
                 }).to_csv(ML / "test_predictions.csv", index=False)
    pd.DataFrame([{"model": name, **{k: v for k, v in result.items() if k != "confusion_matrix"}}
                  for name, result in metrics.items()]).to_csv(ML / "model_comparison.csv", index=False)

    model_hash = hashlib.sha256((ML / "mlp.pt").read_bytes()).hexdigest()
    model_version_id = str(uuid4())
    model_version = f"mlp-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{model_hash[:8]}"
    metadata = {
        "seed": seed, "dataset_sha256": hashlib.sha256(RAW.read_bytes()).hexdigest(),
        "generated_utc": datetime.now(timezone.utc).isoformat(), "features": FEATURES,
        "dataset_ref": DATASET_REF, "input_dim": input_dim,
        "transformed_feature_names": list(preprocessor.get_feature_names_out()),
        "inference_numeric_ranges": {name: {"min": float(features.iloc[splits["train"]][name].min()), "max": float(features.iloc[splits["train"]][name].max())} for name in ["age", "bmi", "hba1c_level", "blood_glucose_level"]},
        "architecture": deep_learning["MLP"]["architecture"],
        "optimizer": "Adam", "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE, "max_epochs": max_epochs, "epochs_run": deep_learning["MLP"]["epochs_run"],
        "patience": patience, "best_epoch": deep_learning["MLP"]["best_epoch"],
        "best_validation_loss": deep_learning["MLP"]["best_validation_loss"],
        "deep_learning_models": deep_learning,
        "threshold": 0.5, "preprocessing": "numeric/binary median+StandardScaler; gender/smoking one-hot; fit train only",
        "split_strategy": "deduplicate selected 8 X + y; StratifiedGroupKFold 5 outer / 4 inner; group = all selected X",
        "dataset": stats,
        "splits": {name: {"rows": len(index), "positive": int(targets[name].sum()),
                           "negative": int(len(index) - targets[name].sum())} for name, index in splits.items()},
        "versions": {name: importlib.metadata.version(name) for name in ["torch", "numpy", "pandas", "scikit-learn"]},
        "data_source": data_source, "dataset_version_id": stats.get("dataset_version_id"),
        "model_version": model_version, "model_artifact_sha256": model_hash,
    }
    summary = {"metadata": metadata, "metrics": metrics}
    create_plots(histories, deep_learning, targets["test"], scores, metrics)
    (ML / "evaluation.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if store:
        with store.sessions.begin() as session:
            run = session.get(TrainingRun, training_run_id)
            run.status = "completed"
            run.finished_at = datetime.now(timezone.utc)
            session.query(ModelVersion).filter(ModelVersion.active.is_(True)).update({"active": False})
            session.add(ModelVersion(
                id=model_version_id, training_run_id=training_run_id, name="DiabetesMLP",
                version=model_version, artifact_path=str(ML / "mlp.pt"), artifact_hash=model_hash,
                metadata_json=metadata, active=True,
            ))
            for model_name, model_metrics in metrics.items():
                for metric_name, metric_value in model_metrics.items():
                    session.add(EvaluationMetric(
                        model_version_id=model_version_id, split_name=f"test:{model_name}",
                        metric_name=metric_name,
                        metric_value=float(metric_value) if isinstance(metric_value, (int, float)) else None,
                        metric_json={"value": metric_value} if not isinstance(metric_value, (int, float)) else None,
                    ))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary

def create_plots(histories: dict, deep_learning: dict, y: np.ndarray, scores: dict, metrics: dict) -> None:
    fig, axes = plt.subplots(1, len(histories), figsize=(12, 3.7), sharey=True)
    for axis, (name, history) in zip(axes, histories.items()):
        curve = pd.DataFrame(history)
        axis.plot(curve["epoch"], curve["train_loss"], label="Train BCE")
        axis.plot(curve["epoch"], curve["validation_loss"], label="Validation BCE")
        axis.axvline(deep_learning[name]["best_epoch"], linestyle="--", color="gray", label="Checkpoint")
        axis.set(xlabel="Epoch", title=name)
    axes[0].set_ylabel("BCE loss")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(ML / "training_loss.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), layout="constrained")
    for axis, (name, result) in zip(axes.flat, metrics.items()):
        ConfusionMatrixDisplay(np.array(result["confusion_matrix"]), display_labels=["Negative", "Positive"]).plot(ax=axis, colorbar=False, cmap="Blues")
        axis.set_title(name)
    axes.flat[-1].set_axis_off()
    fig.savefig(ML / "confusion_matrices.png", dpi=160)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(7, 5))
    for name, predicted in scores.items():
        RocCurveDisplay.from_predictions(y, predicted, name=name, ax=axis)
    fig.tight_layout()
    fig.savefig(ML / "roc_curves.png", dpi=160)
    plt.close(fig)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["database", "csv"], default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=12)
    args = parser.parse_args()
    run_training(seed=args.seed, max_epochs=args.max_epochs, patience=args.patience, data_source=args.source)
