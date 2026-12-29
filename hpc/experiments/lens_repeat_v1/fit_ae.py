"""Paper invariant AE fit for predeclared low-temperature repeat cohorts."""
from __future__ import annotations

import random
import time
from pathlib import Path

import torch

from hpc.experiments.lens_invariant_v1 import train as T
from hpc.experiments.lens_invariant_v1.model import A, J, PARAMS, build


def fit(folder: Path, seed: int, sims, td, vd, stats, save_initial: bool):
    """Fit and freeze the original AE recipe; inputs are already on the GPU."""
    folder = Path(folder)
    if not folder.is_dir() or not (folder / "recipe.json").is_file():
        raise FileNotFoundError(folder / "recipe.json")
    if len(sims) not in (2, 20) or len(td) != len(sims) or len(vd) == 0 or len(vd) % 2:
        raise ValueError("Expected 1 or 10 training networks per family and paired validation")
    half = len(sims) // 2
    families = tuple(str(sims[k][0].source_name) for k in (0, half))
    if families[0] == families[1] or any(str(sim[0].source_name) != families[i // half]
                                           for i, sim in enumerate(sims)):
        raise ValueError("Training networks must be in two equal source-major families")
    if any(x[0].size(0) != 500 for x in (*td, *vd)):
        raise ValueError("AE training and validation require 500 frames per network")

    A.seed_everything(seed)
    model = build(stats).cuda()
    if save_initial:
        J.save(folder / "initial.pt", dict(params=PARAMS, stats=stats, seed=seed,
                                            ae_state_dict={key: value.detach().cpu().clone()
                                                           for key, value in model.state_dict().items()},
                                            selected_epoch=None))
    rows = [(i, t) for i in range(len(td)) for t in range(500)]
    validation_rows = [(i, t) for i in range(len(vd)) for t in range(500)]

    def epoch(order, optimizer, relative):
        model.train()
        total = torch.zeros((), device="cuda")
        for first in range(0, len(order), 32):
            part = order[first:first + 32]
            loss = T.forward(model, part, td, relative).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach() * len(part)
        return float(total) / len(order)

    @torch.no_grad()
    def validation():
        model.eval()
        losses = torch.cat([T.forward(model, validation_rows[k:k + 32], vd, False)
                            for k in range(0, len(validation_rows), 32)])
        if not torch.isfinite(losses).all():
            raise ValueError("Nonfinite AE validation loss")
        midpoint = len(validation_rows) // 2
        return {families[0]: float(losses[:midpoint].double().mean()),
                families[1]: float(losses[midpoint:].double().mean())}

    optimizer_args = dict(lr=1.e-4, weight_decay=1.e-5, fused=True)
    mixed = A._source_mixed_rows(sims, rows, shuffle=True)
    first_loss = epoch(mixed, torch.optim.AdamW(model.parameters(), **optimizer_args), False)
    optimizer = torch.optim.Adam(model.parameters(), **optimizer_args)
    history = []
    best = float("inf")
    selected = -1
    state = None
    for number in range(61):
        started = time.time()
        if number:
            random.shuffle(rows)
            train_loss = epoch(rows, optimizer, True)
        else:
            train_loss = first_loss
        metrics = validation()
        score = sum(metrics.values()) / 2
        if score < best - 1.e-8:
            best, selected = score, number
            state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            J.save(folder / "best.pt", state)
        history.append(dict(epoch=number, train=train_loss, validation=metrics,
                            score=score, selected=selected, seconds=time.time() - started))
        J.dump(folder / "history.json", history)
        if number - selected >= 12:
            break
    if state is None:
        raise ValueError("AE fit selected no finite checkpoint")
    J.save(folder / "ae.pt", dict(params=PARAMS, stats=stats, seed=seed,
                                  ae_state_dict=state, selected_epoch=selected))
    J.dump(folder / "selected.json", dict(seed=seed, selected_epoch=selected,
        ae_sha256=J.sha(folder / "ae.pt"), recipe_sha256=J.sha(folder / "recipe.json"),
        history=J.sha(folder / "history.json"), time=time.time()))
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)
