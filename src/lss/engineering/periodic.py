"""Positions for design in a rectangular periodic cell."""
import torch


def wrap_move(reference, move, lower, lengths):
    """Canonical displacement for the model/export, plus integer image changes.

    The optimizer keeps the continuous move for step limits and swept paths.
    Positions and image indices satisfy x_continuous = x_cell + image * lengths.
    """
    if reference.ndim != 2 or reference.shape != move.shape or lower.shape != lengths.shape or lengths.shape != reference.shape[1:]:
        raise ValueError("Inconsistent periodic position or box shape")
    if not torch.isfinite(lengths).all() or (lengths <= 0).any():
        raise ValueError("Cell lengths must be positive and finite")
    position = reference + move
    image = torch.floor((position - lower) / lengths)
    wrapped = move - image * lengths
    # Correct roundoff in subtraction next to an upper or lower face.
    actual = reference + wrapped
    correction = (actual >= lower + lengths).long() - (actual < lower).long()
    image = image.long() + correction
    return move - image * lengths, image
