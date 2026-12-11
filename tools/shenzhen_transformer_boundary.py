from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def run_citywide_boundary_transformer(
    *,
    step5_score_path: Path,
    out_dir: Path,
    boundary_distance_max_m: float,
    excluded_function_types: set[str] | None = None,
    radial_side_min_m: float = 45.0,
    seq_len: int = 64,
    angle_bins: int = 24,
    embed_dim: int = 64,
    num_heads: int = 4,
    num_layers: int = 2,
    batch_size: int = 256,
    epochs: int = 8,
    max_train_centers: int = 60000,
    max_candidates: int = 280000,
    random_seed: int = 42,
    candidate_distance_multiplier: float = 1.30,
) -> pd.DataFrame:
    """Train a masked-context Transformer and fuse signed context residuals.

    The citywide Step 5 file is large, so this function trains and infers on a
    plausible boundary candidate pool rather than every Shenzhen POI. The output
    CSV contains the candidate rows with the same columns as Step 5 plus
    transformer diagnostics and fused boundary scores. It is intended to feed
    the existing Step 6 boundary selection logic.
    """

    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    excluded_function_types = excluded_function_types or {"residential"}

    score_path = out_dir / "shenzhen_transformer_final_step5_boundary_scores_fused.csv"
    baseline_score_path = out_dir / "shenzhen_transformer_final_step5_candidate_baseline_scores.csv"
    embedding_path = out_dir / "shenzhen_transformer_final_context_embeddings.npy"
    model_path = out_dir / "shenzhen_radial_direction_transformer_final.pt"
    sample_path = out_dir / "shenzhen_transformer_final_training_sample.npz"
    config_path = out_dir / "shenzhen_transformer_final_config.json"
    scaler_path = out_dir / "shenzhen_transformer_final_feature_scaler.npz"
    training_log_path = out_dir / "shenzhen_transformer_final_training_log.csv"
    feature_schema_path = out_dir / "shenzhen_transformer_final_feature_schema.json"

    rng = np.random.default_rng(random_seed)
    torch.manual_seed(random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(random_seed)
    torch.backends.cudnn.benchmark = False

    score_all = pd.read_csv(step5_score_path, low_memory=False).reset_index(drop=True)
    score_all["_source_score_row"] = np.arange(len(score_all), dtype=np.int64)
    if "boundary_score_raw" not in score_all.columns:
        score_all["boundary_score_raw"] = score_all.get("transition_score_raw", score_all["boundary_score"])

    candidate_mask = (
        (score_all["boundary_score"].fillna(0) > 0)
        & score_all["assigned_core_id"].notna()
        & (~score_all["llm_function_type"].isin(excluded_function_types))
        & (
            score_all["distance_to_assigned_core_m"].fillna(np.inf)
            <= boundary_distance_max_m * candidate_distance_multiplier
        )
    )
    candidate = score_all[candidate_mask].copy().reset_index(drop=True)
    if candidate.empty:
        raise ValueError("No plausible boundary candidates for Transformer enhancement.")

    if len(candidate) > max_candidates:
        per_core = max(max_candidates // max(candidate["assigned_core_id"].nunique(), 1), 1)
        candidate["_score_rank"] = candidate.groupby("assigned_core_id")["boundary_score"].rank(
            method="first", ascending=False
        )
        candidate["_sector_rank"] = candidate.groupby(["assigned_core_id", "radial_sector"])["boundary_score"].rank(
            method="first", ascending=False
        )
        keep = (candidate["_score_rank"] <= per_core) | (candidate["_sector_rank"] <= 2500)
        candidate = candidate[keep].copy()
        if len(candidate) > max_candidates:
            candidate = candidate.nlargest(max_candidates, "boundary_score").copy()
        candidate = candidate.drop(columns=["_score_rank", "_sector_rank"], errors="ignore").reset_index(drop=True)

    score_t = candidate.copy().reset_index(drop=True)
    coords = score_t[["x_m", "y_m"]].to_numpy(np.float32)
    core_xy = score_t[["assigned_core_x_m", "assigned_core_y_m"]].to_numpy(np.float32)
    center_to_core = coords - core_xy
    distance_to_core = np.linalg.norm(center_to_core, axis=1)
    unit_to_core = center_to_core / np.where(distance_to_core[:, None] > 1e-6, distance_to_core[:, None], np.nan)
    unit_to_core = np.nan_to_num(unit_to_core, nan=0.0).astype(np.float32)

    function_dummies = pd.get_dummies(score_t["llm_function_type"].fillna("unknown"), prefix="func", dtype=float)
    function_cols = function_dummies.columns.tolist()

    # Exclude boundary scores from the representation input. Including the score
    # being corrected creates a circular shortcut rather than independent context.
    numeric_cols = [
        "llm_cbd_relevance",
        "poi_cbd_intensity",
        "distance_to_assigned_core_m",
        "boundary_carrier_score",
        "neighbor_mean_intensity",
        "neighbor_std_intensity",
        "neighbor_high_intensity_ratio",
        "neighbor_low_intensity_ratio",
        "neighbor_high_low_balance",
        "radial_inner_outer_contrast",
        "radial_inner_high_ratio",
        "radial_outer_low_ratio",
        "gradient_strength_300m",
    ]
    for col in numeric_cols:
        if col not in score_t.columns:
            score_t[col] = 0.0

    numeric_features = score_t[numeric_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    scaler = StandardScaler()
    numeric_scaled = scaler.fit_transform(numeric_features).astype(np.float32)
    poi_features = np.hstack([numeric_scaled, function_dummies.to_numpy(np.float32)]).astype(np.float32)

    nn_model = NearestNeighbors(
        n_neighbors=min(seq_len + 1, len(score_t)),
        metric="euclidean",
        algorithm="auto",
        n_jobs=-1,
    )
    nn_model.fit(coords)
    _, nn_indices = nn_model.kneighbors(coords, return_distance=True)
    neighbor_indices = nn_indices[:, 1:].astype(np.int64)
    if neighbor_indices.shape[1] < seq_len:
        pad = np.full((len(score_t), seq_len - neighbor_indices.shape[1]), -1, dtype=np.int64)
        neighbor_indices = np.hstack([neighbor_indices, pad])

    valid_neighbor_mask = neighbor_indices[:, :seq_len] >= 0
    safe_neighbors = neighbor_indices[:, :seq_len].copy()
    safe_neighbors[~valid_neighbor_mask] = 0

    neighbor_xy = coords[safe_neighbors]
    center_xy = coords[:, None, :]
    relative_xy = neighbor_xy - center_xy
    relative_dist = np.linalg.norm(relative_xy, axis=2)
    relative_angle = np.arctan2(relative_xy[:, :, 1], relative_xy[:, :, 0])
    neighbor_features = poi_features[safe_neighbors]
    relative_features = np.stack(
        [
            relative_xy[:, :, 0] / 500.0,
            relative_xy[:, :, 1] / 500.0,
            np.log1p(relative_dist) / np.log1p(1000.0),
            np.sin(relative_angle),
            np.cos(relative_angle),
        ],
        axis=2,
    ).astype(np.float32)
    sequence_features = np.concatenate(
        [
            neighbor_features,
            relative_features,
            np.zeros((*neighbor_features.shape[:2], 1), dtype=np.float32),
        ],
        axis=2,
    ).astype(np.float32)
    sequence_features[~valid_neighbor_mask] = 0.0
    poi_feature_dim = poi_features.shape[1]

    eligible = np.where(valid_neighbor_mask.sum(axis=1) >= 16)[0]
    train_centers = (
        rng.choice(eligible, size=max_train_centers, replace=False)
        if len(eligible) > max_train_centers
        else eligible
    )

    np.savez_compressed(
        sample_path,
        train_centers=train_centers.astype(np.int32),
        seq_len=np.array([seq_len], dtype=np.int32),
        angle_bins=np.array([angle_bins], dtype=np.int32),
        feature_dim=np.array([sequence_features.shape[2]], dtype=np.int32),
        poi_feature_dim=np.array([poi_feature_dim], dtype=np.int32),
        function_cols=np.array(function_cols, dtype="U64"),
        numeric_cols=np.array(numeric_cols, dtype="U64"),
        candidate_rows=score_t["_source_score_row"].to_numpy(np.int64),
    )
    np.savez_compressed(
        scaler_path,
        numeric_mean=scaler.mean_.astype(np.float32),
        numeric_scale=scaler.scale_.astype(np.float32),
        numeric_cols=np.array(numeric_cols, dtype="U64"),
        function_cols=np.array(function_cols, dtype="U64"),
    )

    config = {
        "model_stage": "citywide_candidate_pool",
        "self_supervised_task": "masked_neighbor_feature_reconstruction",
        "seq_len": seq_len,
        "angle_bins": angle_bins,
        "embed_dim": embed_dim,
        "num_heads": num_heads,
        "num_layers": num_layers,
        "batch_size": batch_size,
        "epochs": epochs,
        "max_train_centers": max_train_centers,
        "max_candidates": max_candidates,
        "random_seed": random_seed,
        "train_centers": int(len(train_centers)),
        "candidate_count": int(len(score_t)),
        "input_dim": int(sequence_features.shape[2]),
        "poi_feature_dim": int(poi_feature_dim),
        "mask_probability": 0.20,
        "output_dir": str(out_dir),
    }
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    feature_schema_path.write_text(
        json.dumps(
            {
                "numeric_cols": numeric_cols,
                "function_cols": function_cols,
                "relative_feature_cols": [
                    "relative_dx_500m",
                    "relative_dy_500m",
                    "log_relative_distance",
                    "sin_relative_angle",
                    "cos_relative_angle",
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    class POIContextDataset(Dataset):
        def __init__(self, centers):
            self.centers = np.asarray(centers, dtype=np.int64)

        def __len__(self):
            return len(self.centers)

        def __getitem__(self, item):
            idx = self.centers[item]
            return (
                torch.from_numpy(sequence_features[idx]),
                torch.from_numpy(neighbor_features[idx]),
                torch.from_numpy(valid_neighbor_mask[idx]),
            )

    class MaskedContextTransformer(nn.Module):
        def __init__(self, input_dim, output_dim, embed_dim, num_heads, num_layers):
            super().__init__()
            self.input_proj = nn.Linear(input_dim, embed_dim)
            self.pos_embedding = nn.Parameter(torch.randn(1, seq_len, embed_dim) * 0.02)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=embed_dim * 4,
                dropout=0.10,
                batch_first=True,
                activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
            self.reconstruction_head = nn.Linear(embed_dim, output_dim)

        def forward(self, x, valid_mask):
            h = self.input_proj(x) + self.pos_embedding[:, : x.shape[1]]
            key_padding_mask = ~valid_mask
            z = self.encoder(h, src_key_padding_mask=key_padding_mask)
            valid_float = valid_mask.unsqueeze(-1).to(z.dtype)
            pooled = (z * valid_float).sum(dim=1) / valid_float.sum(dim=1).clamp_min(1)
            return self.reconstruction_head(z), pooled

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shuffled_centers = train_centers.copy()
    rng.shuffle(shuffled_centers)
    validation_count = max(1, int(round(len(shuffled_centers) * 0.10)))
    validation_centers = shuffled_centers[:validation_count]
    fit_centers = shuffled_centers[validation_count:]
    model = MaskedContextTransformer(
        sequence_features.shape[2],
        poi_feature_dim,
        embed_dim,
        num_heads,
        num_layers,
    ).to(device)
    loader = DataLoader(POIContextDataset(fit_centers), batch_size=batch_size, shuffle=True, num_workers=0)
    validation_loader = DataLoader(
        POIContextDataset(validation_centers),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.SmoothL1Loss(reduction="none")

    def masked_batch_loss(xb, target, valid_mask, training):
        model_input = xb.clone()
        if training:
            token_mask = (torch.rand(valid_mask.shape, device=valid_mask.device) < 0.20) & valid_mask
        else:
            # Fixed validation mask makes epoch-to-epoch validation comparable.
            positions = torch.arange(valid_mask.shape[1], device=valid_mask.device)
            token_mask = (positions.unsqueeze(0) % 5 == 0) & valid_mask
        no_mask = ~token_mask.any(dim=1)
        if no_mask.any():
            first_valid = valid_mask[no_mask].float().argmax(dim=1)
            token_mask[no_mask, first_valid] = True
        model_input[token_mask, :poi_feature_dim] = 0.0
        model_input[token_mask, -1] = 1.0
        reconstructed, _ = model(model_input, valid_mask)
        per_value = criterion(reconstructed, target)
        selected = token_mask.unsqueeze(-1).expand_as(per_value)
        return per_value[selected].mean()

    model.train()
    training_history = []
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        total_batches = 0
        for xb, target, mb in loader:
            xb = xb.to(device)
            target = target.to(device)
            mb = mb.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = masked_batch_loss(xb, target, mb, training=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())
            total_batches += 1
        epoch_loss = total_loss / max(total_batches, 1)
        model.eval()
        validation_loss = 0.0
        validation_batches = 0
        with torch.no_grad():
            for xb, target, mb in validation_loader:
                xb = xb.to(device)
                target = target.to(device)
                mb = mb.to(device)
                validation_loss += float(masked_batch_loss(xb, target, mb, training=False).item())
                validation_batches += 1
        validation_loss /= max(validation_batches, 1)
        model.train()
        training_history.append(
            {"epoch": epoch, "loss": epoch_loss, "validation_loss": validation_loss}
        )
        print(f"epoch {epoch}: loss={epoch_loss:.4f}, validation_loss={validation_loss:.4f}")

    pd.DataFrame(training_history).to_csv(training_log_path, index=False, encoding="utf-8-sig")
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": int(sequence_features.shape[2]),
            "poi_feature_dim": int(poi_feature_dim),
            "embed_dim": embed_dim,
            "angle_bins": angle_bins,
            "numeric_cols": numeric_cols,
            "function_cols": function_cols,
            "config": config,
            "training_history": training_history,
        },
        model_path,
    )

    model.eval()
    all_embeddings = np.zeros((len(score_t), embed_dim), dtype=np.float32)
    infer_loader = DataLoader(
        POIContextDataset(np.arange(len(score_t))),
        batch_size=512,
        shuffle=False,
        num_workers=0,
    )
    write_pos = 0
    with torch.no_grad():
        for xb, _, mb in infer_loader:
            xb = xb.to(device)
            mb = mb.to(device)
            _, emb = model(xb, mb)
            batch_n = len(xb)
            all_embeddings[write_pos : write_pos + batch_n] = emb.cpu().numpy().astype(np.float32)
            write_pos += batch_n
    np.save(embedding_path, all_embeddings)

    emb_neighbors = all_embeddings[safe_neighbors]
    emb_center = all_embeddings[:, None, :]
    emb_diff = np.linalg.norm(emb_neighbors - emb_center, axis=2)
    emb_neighbor_std = np.nan_to_num(
        (emb_diff * valid_neighbor_mask).sum(axis=1) / np.maximum(valid_neighbor_mask.sum(axis=1), 1),
        nan=0.0,
    )
    rel_to_core_projection = relative_xy[:, :, 0] * unit_to_core[:, None, 0] + relative_xy[:, :, 1] * unit_to_core[:, None, 1]
    inner_mask = valid_neighbor_mask & (rel_to_core_projection < -radial_side_min_m)
    outer_mask = valid_neighbor_mask & (rel_to_core_projection > radial_side_min_m)
    embedding_inner_outer_gap = np.zeros(len(score_t), dtype=np.float32)
    for i in range(len(score_t)):
        if inner_mask[i].sum() < 3 or outer_mask[i].sum() < 3:
            continue
        embedding_inner_outer_gap[i] = float(
            np.linalg.norm(emb_neighbors[i, inner_mask[i]].mean(axis=0) - emb_neighbors[i, outer_mask[i]].mean(axis=0))
        )

    def group_robust_norm(values, groups, q=0.99):
        frame = pd.DataFrame({"value": values, "group": groups})
        denominator = frame.groupby("group")["value"].transform(
            lambda series: series[series > 0].quantile(q) if (series > 0).any() else 0.0
        )
        return np.clip(
            frame["value"].to_numpy(float)
            / np.maximum(denominator.to_numpy(float), 1e-8),
            0,
            1,
        ).astype(np.float32)

    score_t["transformer_embedding_inner_outer_gap"] = embedding_inner_outer_gap
    score_t["transformer_embedding_neighbor_distance"] = emb_neighbor_std.astype(np.float32)
    groups = score_t["assigned_core_id"].to_numpy()
    score_t["transformer_gap_norm"] = group_robust_norm(
        embedding_inner_outer_gap, groups
    )
    score_t["transformer_std_norm"] = group_robust_norm(
        emb_neighbor_std, groups
    )
    score_t["transformer_context_score"] = (0.70 * score_t["transformer_gap_norm"] + 0.30 * score_t["transformer_std_norm"]).clip(0, 1)
    context_group = score_t.groupby("assigned_core_id")["transformer_context_score"]
    context_median = context_group.transform("median")
    context_q25 = context_group.transform(lambda series: series.quantile(0.25))
    context_q75 = context_group.transform(lambda series: series.quantile(0.75))
    context_scale = (context_q75 - context_q25).clip(lower=0.05)
    score_t["transformer_context_residual"] = np.tanh(
        (score_t["transformer_context_score"] - context_median) / context_scale
    )
    score_t["boundary_score_original"] = score_t["boundary_score"].fillna(0)
    score_t["boundary_score_raw_original"] = score_t["boundary_score_raw"].fillna(0)

    baseline_score = score_t.copy()
    baseline_score.to_csv(baseline_score_path, index=False, encoding="utf-8-sig")

    context_gate = score_t["boundary_score_original"].fillna(0) > 0
    carrier_gate = score_t["boundary_carrier_score"].fillna(0) >= 0.65
    transition_gate = score_t["radial_transition_valid"].fillna(False).astype(bool)
    plausible_gate = context_gate & (transition_gate | carrier_gate)
    base_score = score_t["boundary_score_original"].to_numpy(float)
    context_residual = score_t["transformer_context_residual"].to_numpy(float)
    carrier_score = score_t["boundary_carrier_score"].fillna(0).clip(0, 1).to_numpy(float)
    context_correction = (
        0.08 * base_score * context_residual
        + 0.02 * carrier_score * context_residual
    )
    score_t["boundary_score_fused"] = np.where(
        plausible_gate,
        base_score + context_correction,
        base_score,
    ).clip(0, 1)
    score_t["boundary_score"] = score_t["boundary_score_fused"]
    score_t["boundary_score_raw"] = np.maximum(score_t["boundary_score_raw_original"], score_t["boundary_score_fused"])
    score_t.to_csv(score_path, index=False, encoding="utf-8-sig")

    print(f"transformer output dir: {out_dir}")
    print(f"candidate POIs: {len(score_t):,}")
    print(f"training centers: {len(train_centers):,}")
    print(f"saved fused scores: {score_path}")
    return score_t
