from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from sklearn.linear_model import LogisticRegression


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _fit_logistic_head(
    features: np.ndarray,
    targets: np.ndarray,
    random_state: int,
) -> tuple[np.ndarray, float]:
    y_int = (np.asarray(targets) > 0.5).astype(np.int64)
    unique = np.unique(y_int)
    if len(unique) < 2:
        p = float(np.clip(y_int.mean() if len(y_int) else 0.5, 1e-4, 1.0 - 1e-4))
        bias = float(np.log(p / (1.0 - p)))
        return np.zeros(features.shape[1], dtype=np.float32), bias

    clf = LogisticRegression(max_iter=500, random_state=random_state)
    clf.fit(features, y_int)
    return clf.coef_[0].astype(np.float32), float(clf.intercept_[0])


def _export_temporal_pooling_onnx(
    x_seq: np.ndarray,
    y_1d: np.ndarray,
    y_5d: np.ndarray,
    output_path: Path,
    random_state: int,
) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    _, seq_len, n_features = x_seq.shape
    mean_pool = x_seq.mean(axis=1)
    last_step = x_seq[:, -1, :]
    pooled = np.concatenate([mean_pool, last_step], axis=1).astype(np.float64)

    w1, b1 = _fit_logistic_head(pooled, y_1d, random_state)
    w5, b5 = _fit_logistic_head(pooled, y_5d, random_state)

    weight_mat = np.column_stack([w1, w5]).astype(np.float32)  # [2*C, 2]
    bias_vec = np.array([b1, b5], dtype=np.float32)  # [2]

    seq_input = helper.make_tensor_value_info(
        "sequence", TensorProto.FLOAT, ["batch", seq_len, n_features]
    )
    logits_output = helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 2])

    last_idx_init = numpy_helper.from_array(
        np.array(seq_len - 1, dtype=np.int64), name="last_step_idx"
    )
    weight_init = numpy_helper.from_array(weight_mat, name="head_weight")
    bias_init = numpy_helper.from_array(bias_vec, name="head_bias")

    reduce_node = helper.make_node(
        "ReduceMean",
        inputs=["sequence"],
        outputs=["mean_pool"],
        axes=[1],
        keepdims=0,
    )
    gather_node = helper.make_node(
        "Gather",
        inputs=["sequence", "last_step_idx"],
        outputs=["last_step"],
        axis=1,
    )
    concat_node = helper.make_node(
        "Concat",
        inputs=["mean_pool", "last_step"],
        outputs=["pooled_features"],
        axis=1,
    )
    gemm_node = helper.make_node(
        "Gemm",
        inputs=["pooled_features", "head_weight", "head_bias"],
        outputs=["logits"],
        alpha=1.0,
        beta=1.0,
        transA=0,
        transB=0,
    )

    graph = helper.make_graph(
        nodes=[reduce_node, gather_node, concat_node, gemm_node],
        name="TemporalPoolingSequenceModel",
        inputs=[seq_input],
        outputs=[logits_output],
        initializer=[last_idx_init, weight_init, bias_init],
    )
    model = helper.make_model(
        graph,
        producer_name="stockpulse",
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 8
    onnx.checker.check_model(model)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(output_path))


def _train_and_export_torch_onnx(
    x_seq: np.ndarray,
    y_1d: np.ndarray,
    y_5d: np.ndarray,
    output_path: Path,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    hidden_size: int,
    random_state: int,
) -> None:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(random_state)
    _, seq_len, n_features = x_seq.shape

    class BiGRUAttention(nn.Module):
        def __init__(self, in_dim: int, hid_dim: int) -> None:
            super().__init__()
            self.gru = nn.GRU(
                in_dim,
                hid_dim,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            self.attn = nn.Linear(hid_dim * 2, 1)
            self.head = nn.Linear(hid_dim * 2, 2)

        def forward(self, sequence: torch.Tensor) -> torch.Tensor:
            out, _ = self.gru(sequence)
            weights = torch.softmax(self.attn(out), dim=1)
            context = torch.sum(weights * out, dim=1)
            return self.head(context)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BiGRUAttention(n_features, hidden_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    x_tensor = torch.from_numpy(x_seq.astype(np.float32))
    y_tensor = torch.from_numpy(np.column_stack([y_1d, y_5d]).astype(np.float32))
    loader = DataLoader(TensorDataset(x_tensor, y_tensor), batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(max(1, epochs)):
        for bx, by in loader:
            bx = bx.to(device)
            by = by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

    import inspect

    model.eval()
    model_cpu = model.to("cpu")
    dummy = torch.zeros((1, seq_len, n_features), dtype=torch.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs: dict[str, Any] = {
        "input_names": ["sequence"],
        "output_names": ["logits"],
        "dynamic_axes": {"sequence": {0: "batch"}, "logits": {0: "batch"}},
        "opset_version": 17,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(model_cpu, (dummy,), str(output_path), **export_kwargs)


def train_and_export_sequence_onnx(
    x_seq: np.ndarray,
    y_1d: np.ndarray,
    y_5d: np.ndarray,
    output_path: Path | str,
    *,
    epochs: int = 10,
    batch_size: int = 64,
    lr: float = 1e-3,
    hidden_size: int = 32,
    random_state: int = 42,
    use_torch: bool | None = None,
) -> Path:
    """Train sequence classifier (BiGRU+Attention when torch is available, else temporal pooling)
    and export to ONNX with input ``sequence`` [batch, seq_len, C] and output ``logits`` [batch, 2].
    """
    arr = np.asarray(x_seq, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"x_seq must be 3D (N, seq_len, C), got {arr.shape}")
    if len(arr) == 0:
        raise ValueError("x_seq must be non-empty")

    out = Path(output_path)
    y1 = np.asarray(y_1d, dtype=np.float32)
    y5 = np.asarray(y_5d, dtype=np.float32)

    should_use_torch = use_torch
    if should_use_torch is None:
        try:
            import torch  # noqa: F401

            should_use_torch = True
        except ImportError:
            should_use_torch = False

    if should_use_torch:
        _train_and_export_torch_onnx(
            arr,
            y1,
            y5,
            out,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            hidden_size=hidden_size,
            random_state=random_state,
        )
    else:
        _export_temporal_pooling_onnx(arr, y1, y5, out, random_state=random_state)

    return out


def predict_sequence_onnx(
    onnx_source: Path | str | bytes,
    x_seq: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Run CPU ONNX inference and return ``(p_up_1d, p_up_5d)`` probabilities."""
    model_arg: Any = bytes(onnx_source) if isinstance(onnx_source, (bytes, bytearray)) else str(
        onnx_source
    )
    session = ort.InferenceSession(model_arg, providers=["CPUExecutionProvider"])
    arr = np.asarray(x_seq, dtype=np.float32)
    logits = session.run(["logits"], {"sequence": arr})[0]
    probs = _sigmoid(np.asarray(logits, dtype=np.float64))
    return probs[:, 0], probs[:, 1]
