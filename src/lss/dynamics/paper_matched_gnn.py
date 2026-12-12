"""Three-frame autonomous direct-GNN mechanics for the frozen paper comparison."""
from __future__ import annotations

import torch

from .latent_influence_gnn import NormalizedAccelerationGNN


def load_selected(checkpoint_path):
    bundle = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert bundle["criterion"] == "validation_h200_source_mean_p_ratio_r2_full_40_each"
    model = NormalizedAccelerationGNN(node_dim=8, edge_dim=10, hidden_dim=64, steps=4)
    model.load_state_dict(bundle["model_state_dict"], strict=True)
    model.eval().requires_grad_(False)
    return model, bundle["stats"]


def periodic(vector: torch.Tensor, box: torch.Tensor) -> torch.Tensor:
    return vector - torch.round(vector / box) * box


def edge_features(record: dict, current: torch.Tensor) -> torch.Tensor:
    source, target = record["edge_index"]
    reference = record["positions"][0]
    box = record["box0"]
    ref_vector = periodic(reference[target] - reference[source], box)
    cur_vector = periodic(current[target] - current[source], box)
    ref_length = torch.linalg.vector_norm(ref_vector, dim=-1, keepdim=True)
    cur_length = torch.linalg.vector_norm(cur_vector, dim=-1, keepdim=True)
    stiffness = record["stiffness"][:, None]
    return torch.cat((ref_vector, cur_vector, ref_length, cur_length,
                      cur_length - ref_length, stiffness,
                      torch.ones_like(stiffness), torch.zeros_like(stiffness)), dim=-1)


def node_features(record: dict, penultimate: torch.Tensor,
                  previous: torch.Tensor, current: torch.Tensor) -> torch.Tensor:
    return torch.cat((record["ref_physical"], current - record["positions"][0],
                      current - previous, previous - penultimate), dim=-1)


def fit_statistics(records: list[dict]) -> dict:
    """Population moments on training IDs only; signed edge means stay zero."""
    accum = {name: [torch.zeros(size, dtype=torch.float64),
                    torch.zeros(size, dtype=torch.float64), 0]
             for name, size in (("node", 8), ("edge", 10), ("acc", 2))}

    def add(name: str, values: torch.Tensor) -> None:
        values = values.reshape(-1, values.shape[-1]).double()
        accum[name][0] += values.sum(0)
        accum[name][1] += values.square().sum(0)
        accum[name][2] += len(values)

    for record in records:
        positions = record["positions"]
        # All windows whose three-frame history and next-step target exist.
        for t in range(2, 499):
            add("node", node_features(record, positions[t-2], positions[t-1], positions[t]))
            add("edge", edge_features(record, positions[t]))
        add("acc", positions[3:500] - 2 * positions[2:499] + positions[1:498])
    result = {}
    for name, (total, squared, count) in accum.items():
        mean = total / count
        variance = (squared / count - mean.square()).clamp_min(1e-12)
        result[f"{name}_mean"] = mean.float()
        result[f"{name}_std"] = variance.sqrt().float()
        result[f"{name}_count"] = count
    # Undirected input edges are later materialized in both orientations.
    # A nonzero signed-vector mean would break antisymmetry after reversal.
    result["edge_mean"][:4] = 0
    result["edge_std"][:4] = (accum["edge"][1][:4] / accum["edge"][2]).clamp_min(1e-12).sqrt().float()
    result["edge_mean"][8:] = torch.tensor([1., 0.])
    result["edge_std"][8:] = 1
    return result


def step(model, records: list[dict], examples: list[tuple[int, int]],
         windows: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], stats: dict):
    nodes, edges, indices, sizes = [], [], [], []
    offset = 0
    for (i, _), (penultimate, previous, current) in zip(examples, windows):
        record = records[i]
        node = (node_features(record, penultimate, previous, current) - stats["node_mean"]) / stats["node_std"]
        edge = (edge_features(record, current) - stats["edge_mean"]) / stats["edge_std"]
        nodes.append(node)
        edges.append(edge)
        indices.append(record["edge_index"] + offset)
        sizes.append(len(node))
        offset += len(node)
    acceleration = model(torch.cat(nodes), torch.cat(edges), torch.cat(indices, 1))
    acceleration = acceleration * stats["acc_std"] + stats["acc_mean"]
    chunks = acceleration.split(sizes)
    return [(2 * current - previous + acceleration_part)
            for (_, previous, current), acceleration_part in zip(windows, chunks)]


def one_step_acceleration_loss(model, records: list[dict],
                               examples: list[tuple[int, int]], stats: dict) -> torch.Tensor:
    """Train-only standardized acceleration MSE, equal weight per graph-window."""
    nodes, edges, indices, targets, sizes = [], [], [], [], []
    offset = 0
    for i, t in examples:
        record = records[i]
        positions = record["positions"]
        penultimate, previous, current = positions[t-2], positions[t-1], positions[t]
        node = (node_features(record, penultimate, previous, current) - stats["node_mean"]) / stats["node_std"]
        edge = (edge_features(record, current) - stats["edge_mean"]) / stats["edge_std"]
        acceleration = positions[t+1] - 2 * current + previous
        targets.append((acceleration - stats["acc_mean"]) / stats["acc_std"])
        nodes.append(node)
        edges.append(edge)
        indices.append(record["edge_index"] + offset)
        sizes.append(len(node))
        offset += len(node)
    predicted = model(torch.cat(nodes), torch.cat(edges), torch.cat(indices, 1))
    return torch.stack([((part - truth).square().mean())
                        for part, truth in zip(predicted.split(sizes), targets)]).mean()


@torch.no_grad()
def rollout(model, record: dict, stats: dict, horizon: int = 200) -> torch.Tensor:
    seed = dict(record)
    seed["positions"] = record["positions"][:3]
    positions = seed["positions"]
    path = [positions[0], positions[1], positions[2]]
    for t in range(2, horizon):
        next_position = step(model, [seed], [(0, t)],
                             [(path[-3], path[-2], path[-1])], stats)[0]
        path.append(next_position)
    return torch.stack(path)


@torch.no_grad()
def rollout_many(model, records: list[dict], stats: dict, horizon: int = 200) -> list[torch.Tensor]:
    seeds = [{**record, "positions": record["positions"][:3]} for record in records]
    paths = [[record["positions"][j] for j in range(3)] for record in seeds]
    examples = [(i, 2) for i in range(len(seeds))]
    for t in range(2, horizon):
        windows = [(path[-3], path[-2], path[-1]) for path in paths]
        following = step(model, seeds, examples, windows, stats)
        for path, next_position in zip(paths, following):
            path.append(next_position)
    return [torch.stack(path) for path in paths]
