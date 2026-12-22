"""Small correctness checks. The default mode runs PyTorch references only."""
import argparse
import importlib

import torch

from . import reference as ref


def check_topk(device):
    kernel = None
    if device == "musa":
        kernel = importlib.import_module("kernels.indexer_topk_v77").run_kernel
    for case in (1, 5, 6, 7, 8, 12):
        for pattern in ("random", "ties", "bits"):
            args = ref.top_inputs(ref.TOP[case - 1], pattern)
            if kernel is None:
                ref.top_ref(*args)
            else:
                scores = args[0]
                # Keep row padding when crossing devices.
                dst = torch.empty_strided(scores.shape, scores.stride(), device=device)
                tensors = [dst.copy_(scores)] + [x.to(device) for x in args[1:6]]
                out = kernel(*tensors, *args[6:])
                assert out.data_ptr() == tensors[5].data_ptr()
                args[5].copy_(out.cpu())
            ref.check_top(*args)
    print("TopK: 18 checks passed")


def check_moe(device):
    kernel = None
    if device == "musa":
        kernel = importlib.import_module("kernels.fused_moe_v114").run_kernel
    for case in range(1, 7):
        args = ref.moe_inputs(case, "cpu")
        expected = ref.moe_ref(*args)
        assert torch.isfinite(expected).all()
        if kernel is None:
            ids, weights = ref.routing(*args[3:5], *args[6:])
            assert ids.shape == weights.shape == (len(expected), args[6])
            torch.testing.assert_close(weights.sum(1), torch.ones(len(expected)))
            for row in ids:
                assert len(row.unique()) == args[6]
            continue
        tensors = [x.to(device) for x in args[:5]]
        tensors.append(torch.full_like(tensors[0], float("nan")))
        out = kernel(*tensors, *args[6:])
        assert out.data_ptr() == tensors[5].data_ptr()
        bf = out.dtype == torch.bfloat16
        torch.testing.assert_close(out.cpu(), expected, atol=.03 if bf else .02,
                                   rtol=.02 if bf else .01)
    print("MoE: 6 checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "musa"], default="cpu")
    args = parser.parse_args()
    if args.device == "musa":
        import torch_musa  # noqa: F401
    torch.manual_seed(428)
    torch.set_num_threads(2)
    print("PyTorch references only" if args.device == "cpu" else "S5000 kernel checks")
    check_topk(args.device)
    check_moe(args.device)
