import torch
try:
    from ._ext import IALUT_cforward, IALUT_cbackward
except ImportError:
    IALUT_cforward = None
    IALUT_cbackward = None


class _IALUTTransformFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, video: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:

        video = video.contiguous()
        lut = lut.contiguous()

        assert video.ndimension() == 5, \
            "only support 2D image with batch and channel dimensions (5D tensor)"
        assert lut.ndimension() in [6], \
            "only support 4D lookup table with batch dimension (6D tensor)"

        output = video.new_zeros((video.size(0), lut.size(1), video.size(2), video.size(3), video.size(4)))
        IALUT_cforward(video, lut, output)

        ctx.save_for_backward(video, lut)

        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):

        grad_output = grad_output.contiguous()

        video, lut = ctx.saved_tensors

        grad_video = torch.zeros_like(video)
        grad_lut = torch.zeros_like(lut)

        IALUT_cbackward(grad_output, video, lut, grad_video, grad_lut)

        return grad_video, grad_lut


def _pytorch_ialut_transform(
        video: torch.Tensor,
        lut: torch.Tensor) -> torch.Tensor:
    if video.ndim != 5 or video.size(1) != 4:
        raise ValueError(
            f"video must have shape (batch, 4, frames, height, width), got {tuple(video.shape)}")
    if lut.ndim != 6 or lut.size(0) != video.size(0):
        raise ValueError(
            f"lut must have shape (batch, colors, d, d, d, d), got {tuple(lut.shape)}")
    if len(set(lut.shape[2:])) != 1:
        raise ValueError(f"all LUT dimensions must have equal size, got {tuple(lut.shape[2:])}")

    batch_size, _, frames, height, width = video.shape
    colors = lut.size(1)
    vertices = lut.size(2)
    pixel_count = frames * height * width

    values = video.reshape(batch_size, 4, pixel_count)
    scaled = values * (vertices - 1)
    lower = torch.floor(scaled).to(torch.long).clamp(0, vertices - 2)
    fractions = scaled - lower.to(scaled.dtype)

    strides = (1, vertices, vertices ** 2, vertices ** 3)
    lut_flat = lut.reshape(batch_size, colors, -1)
    output = video.new_zeros((batch_size, colors, pixel_count))

    # Match the native kernel's quadrilinear interpolation and flattened
    # vertex order: R is the fastest-changing LUT dimension.
    for corner in range(16):
        index = torch.zeros_like(lower[:, 0])
        weight = torch.ones_like(values[:, 0])
        for dimension, stride in enumerate(strides):
            upper = (corner >> dimension) & 1
            index = index + (lower[:, dimension] + upper) * stride
            fraction = fractions[:, dimension]
            weight = weight * (fraction if upper else 1 - fraction)

        gathered = torch.gather(
            lut_flat, 2, index.unsqueeze(1).expand(-1, colors, -1))
        output = output + gathered * weight.unsqueeze(1)

    return output.reshape(batch_size, colors, frames, height, width)


def IALUT_transform(
    video: torch.Tensor,
    lut: torch.Tensor) -> torch.Tensor:
    r"""Spatil and Temporal 4D Lookup Table Transform (IALUT-Transform).

    Args:
        video (torch.Tensor): input image of shape (b, 4, t, h, w).
        lut (torch.Tensor): output values of the 4D LUT, shape (b, 3, d, d, d, d).
    Returns:
        torch.Tensor: transformed image of shape (b, 3, t, h, w).
    """
    if IALUT_cforward is not None:
        return _IALUTTransformFunction.apply(video, lut)
    return _pytorch_ialut_transform(video, lut)
