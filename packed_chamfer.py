"""Evaluate the existing Chamfer formula on repeated samples using multiplicities."""

from collections import defaultdict
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint


def pack(points, device):
    buckets = defaultdict(list)
    for i, row in enumerate(points.detach().cpu().numpy()):
        _, first, count = np.unique(row, axis=0, return_index=True, return_counts=True)
        order = np.argsort(first)
        first, count = first[order], count[order]
        width = 1 << (len(first) - 1).bit_length()
        index = np.pad(first, (0, width - len(first)), mode="edge")
        weights = np.pad(count, (0, width - len(first))) / len(row)
        buckets[width].append((i, index, weights))
    groups = []
    for rows in buckets.values():
        ids, indices, weights = zip(*rows, strict=True)
        groups.append((torch.as_tensor(ids, device=device),
                       torch.as_tensor(np.stack(indices), device=device),
                       torch.as_tensor(np.stack(weights), device=device, dtype=points.dtype)))
    return groups


def block_distance(x, y, wx, wy):
    b, n, nx, _ = x.shape
    m, ny, _ = y.shape
    left = x.unsqueeze(2).expand(b, n, m, nx, 3).reshape(-1, nx, 3)
    right = y[None, None].expand(b, n, m, ny, 3).reshape(-1, ny, 3)
    dist = torch.cdist(left.contiguous(), right.contiguous(), compute_mode="use_mm_for_euclid_dist")
    dist = dist.reshape(b, n, m, nx, ny)
    left_min = dist.masked_fill(wy[None, None, :, None, :] == 0, float("inf")).min(-1).values
    right_min = dist.masked_fill(wx[None, :, None, :, None] == 0, float("inf")).min(-2).values
    return (left_min * wx[None, :, None]).sum(-1) + (right_min * wy[None, None]).sum(-1)


def install(gpu):
    original = gpu.gpu_align
    symbols = original.__globals__
    dense = symbols["_batched_chamfer"]

    def alignment(*args, **kwargs):
        x = kwargs.get("cluster_pts_1")
        y = kwargs.get("cluster_pts_2")
        if x is None or y is None or max(len(x), len(y)) <= 64:
            return original(*args, **kwargs)
        device = "cuda"
        left = pack(x, device)
        right = pack(y, device)
        right_order = torch.argsort(torch.cat([i for i, _, _ in right]))
        left_order = torch.argsort(torch.cat([i for i, _, _ in left]))
        right_points = [(y.to(device)[ids[:, None], index], weight) for ids, index, weight in right]
        use_checkpoint = len(x) * len(y) > 30000

        def packed(transformed, unused_target, sigma):
            row_blocks = []
            for ids, index, wx in left:
                source = transformed[:, ids[:, None], index]
                column_blocks = []
                for target, wy in right_points:
                    if use_checkpoint and torch.is_grad_enabled():
                        block = checkpoint(block_distance, source, target, wx, wy, use_reentrant=False)
                    else:
                        block = block_distance(source, target, wx, wy)
                    column_blocks.append(block)
                row_blocks.append(torch.cat(column_blocks, dim=2))
            chamfer = torch.cat(row_blocks, dim=1)[:, left_order][:, :, right_order]
            return torch.exp(-chamfer / (2 * sigma ** 2))

        symbols["_batched_chamfer"] = packed
        try:
            return original(*args, **kwargs)
        finally:
            symbols["_batched_chamfer"] = dense

    gpu.anch.joint_optimization = alignment
