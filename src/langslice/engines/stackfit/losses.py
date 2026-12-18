"""The loss terms a stack fit is built from; each returns one value per section.

A script adds them with its own weights and steps with its own optimizer.
:func:`outline` leaves unobserved pixels (a crop edge, a cut medial edge) in
neither tissue nor background; :func:`unexplained` scores any stain whose
regions differ in brightness, without a model of how the stain looks;
:func:`intensity_matched` and :func:`mean_squares` are LDDMM's matching term;
:func:`anchors` is for "this point is in the hippocampus" rather than "this
point is that point". All take ``(n, 1, H, W)`` images and masks
(``StackImages``) except :func:`anchors` and :func:`folds`,
:func:`unexplained`'s classes ``(n, H, W, K)``, and :func:`intensity_matched`
and :func:`mean_squares`, whose images may hold several channels.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class _CorrelationLimits:
    """Numerical floor for correlation denominator, run-loop limit, and minimum rows for ``mm``."""

    denom_floor: float = 1e-8
    max_section_runs: int = 32
    min_mm_rows: int = 64


CORRELATION = _CorrelationLimits()


def _box_counts(
    height: int, width: int, kernel: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """``(1, 1, height, width)``: number of in-bounds pixels in a ``kernel x kernel`` box."""
    pad = kernel // 2
    rows = torch.arange(height, device=device, dtype=dtype)
    cols = torch.arange(width, device=device, dtype=dtype)
    cy = (rows + pad + 1).clamp_max(height) - (rows - pad).clamp_min(0)
    cx = (cols + pad + 1).clamp_max(width) - (cols - pad).clamp_min(0)
    return (cy[:, None] * cx[None, :])[None, None]


class _BoxMean(torch.autograd.Function):
    """The mean over a square; its box sum is self-adjoint, so backward reruns the forward."""

    @staticmethod
    def forward(ctx: Any, image: torch.Tensor, width: int) -> torch.Tensor:
        pad = width // 2
        counts = _box_counts(
            int(image.shape[-2]), int(image.shape[-1]), width, image.device, image.dtype
        )
        ctx.save_for_backward(counts)
        ctx.width = width
        return F.avg_pool2d(image, width, 1, pad, count_include_pad=False)

    @staticmethod
    def backward(ctx: Any, *grads: torch.Tensor) -> tuple[torch.Tensor, None]:
        (counts,) = ctx.saved_tensors
        width = int(ctx.width)
        pad = width // 2
        scaled = grads[0] * (float(width * width) / counts)
        return F.avg_pool2d(scaled, width, 1, pad, count_include_pad=True), None


def blur(image: torch.Tensor, width: int) -> torch.Tensor:
    """*image* ``(n, c, H, W)`` averaged over a *width* square (odd), the edge not counted."""
    if width <= 1:
        return image
    return cast(torch.Tensor, _BoxMean.apply(image, width))


def outline(inside: torch.Tensor, tissue: torch.Tensor, background: torch.Tensor) -> torch.Tensor:
    """``(n,)``: tissue on atlas background plus background on atlas brain,
    each squared, over the section's tissue. *inside* is the sampler's
    ``inside`` at the section's pixels.
    """
    off = (tissue * (1.0 - inside).square()).sum(dim=(-1, -2, -3))
    over = (background * inside.square()).sum(dim=(-1, -2, -3))
    return (off + over) / tissue.sum(dim=(-1, -2, -3)).clamp_min(1.0)


class _CorrelateBand(torch.autograd.Function):
    """Weighted Pearson correlation of one band without saving intermediate products."""

    @staticmethod
    def forward(
        ctx: Any,
        image: torch.Tensor,
        weight: torch.Tensor,
        effective: torch.Tensor,
        spread: torch.Tensor,
        total: torch.Tensor,
        weight_sum: torch.Tensor,
    ) -> torch.Tensor:
        axes = (-1, -2, -3)
        first = (weight * image).sum(dim=axes)
        second = (weight * image.square()).sum(dim=axes)
        cross = (effective * image).sum(dim=axes)
        mean = first / total
        own = second - 2.0 * mean * first + mean.square() * weight_sum
        denom = (spread * own).clamp_min(CORRELATION.denom_floor)
        inv_sqrt = torch.rsqrt(denom)
        score = cross * inv_sqrt
        ctx.save_for_backward(
            image, weight, effective, spread, total, weight_sum, score, mean, own, denom, inv_sqrt
        )
        return score

    @staticmethod
    def backward(ctx: Any, *grads: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        (
            image,
            weight,
            effective,
            spread,
            total,
            weight_sum,
            score,
            mean,
            own,
            denom,
            inv_sqrt,
        ) = ctx.saved_tensors
        grad_out = grads[0]
        alpha, beta, gamma = _band_grad_coeffs(
            spread, total, weight_sum, score, mean, own, denom, inv_sqrt, grad_out
        )
        grad_image = torch.addcmul(beta, gamma, image)
        grad_image.mul_(weight)
        grad_image.addcmul_(alpha, effective)
        return grad_image, None, None, None, None, None


def _band_grad_coeffs(
    spread: torch.Tensor,
    total: torch.Tensor,
    weight_sum: torch.Tensor,
    score: torch.Tensor,
    mean: torch.Tensor,
    own: torch.Tensor,
    denom: torch.Tensor,
    inv_sqrt: torch.Tensor,
    grad_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-pair scalar coefficients ``(alpha, beta, gamma)`` of ``dL/dx`` for one band."""
    alpha = (grad_out * inv_sqrt)[:, None, None, None]
    active = (spread * own) > CORRELATION.denom_floor
    d_own = torch.where(active, -0.5 * grad_out * score * spread / denom, torch.zeros_like(score))
    gamma = (2.0 * d_own)[:, None, None, None]
    beta = (2.0 * d_own * mean * (weight_sum / total - 2.0))[:, None, None, None]
    return alpha, beta, gamma


class CorrelationReference:
    """One side of :func:`correlation` made once: the *section* image's
    centred, high-passed and blurred bands inside *weight*, so a loss that
    compares one section with many atlas readings (every step of a descent)
    computes the section's side a single time.
    """

    def __init__(
        self,
        section: torch.Tensor,
        weight: torch.Tensor,
        *,
        blurs: Sequence[int] = (1, 5, 11),
        high_pass: int = 0,
    ) -> None:
        axes = (-1, -2, -3)
        self.weight = weight
        self.blurs = tuple(blurs)
        self.high_pass = high_pass
        self.weight_sum = weight.sum(dim=axes)
        self.total = self.weight_sum.clamp_min(1.0)
        self.kept_weight = (
            blur(weight, high_pass).clamp_min(0.1) if high_pass else torch.ones_like(weight)
        )
        self.inv_kept = 1.0 / self.kept_weight if high_pass else None
        band = self._band(section)
        self.weighted: list[torch.Tensor] = []
        self.weighted_sum: list[torch.Tensor] = []
        self.effective: list[torch.Tensor] = []
        self.spread: list[torch.Tensor] = []
        for width in self.blurs:
            image = blur(band, width)
            mean = (image * weight).sum(dim=axes, keepdim=True) / self.total[:, None, None, None]
            centred = weight * (image - mean)
            centred_sum = centred.sum(dim=axes)
            self.weighted.append(centred)
            self.weighted_sum.append(centred_sum)
            self.effective.append(
                (centred - (centred_sum / self.total)[:, None, None, None] * weight).contiguous()
            )
            self.spread.append((centred * (image - mean)).sum(dim=axes))

    def _band(self, image: torch.Tensor) -> torch.Tensor:
        if not self.high_pass:
            return image
        assert self.inv_kept is not None
        return torch.addcmul(
            image, blur(image * self.weight, self.high_pass), self.inv_kept, value=-1.0
        )

    def correlation(self, atlas: torch.Tensor) -> torch.Tensor:
        band = self._band(atlas)
        scores = [
            cast(
                torch.Tensor,
                _CorrelateBand.apply(
                    blur(band, width), self.weight, eff, spread, self.total, self.weight_sum
                ),
            )
            for width, eff, spread in zip(self.blurs, self.effective, self.spread, strict=True)
        ]
        return torch.stack(scores).mean(dim=0)


@dataclass(frozen=True)
class _SectionBand:
    """One section's zero-copy correlation views for one blur band."""

    effective: torch.Tensor
    effective_pad3: torch.Tensor | None
    spread: torch.Tensor
    total: torch.Tensor
    weight_sum: torch.Tensor


@dataclass(frozen=True)
class _SectionPlan:
    """One section's binary weight rectangle (if any) and its bands."""

    box: tuple[int, int, int, int] | None
    symmetric_pad: int | None
    bands: tuple[_SectionBand, ...]


def _binary_box(mask: torch.Tensor) -> tuple[int, int, int, int] | None:
    """``(y0, y1, x0, x1)`` when *mask* ``(H, W)`` is 1 on that rectangle and 0 outside."""
    nonzero = torch.nonzero(mask > 0, as_tuple=False)
    if nonzero.numel() == 0:
        return None
    y0 = int(nonzero[:, 0].min().item())
    y1 = int(nonzero[:, 0].max().item()) + 1
    x0 = int(nonzero[:, 1].min().item())
    x1 = int(nonzero[:, 1].max().item()) + 1
    patch = mask[y0:y1, x0:x1]
    area = (y1 - y0) * (x1 - x0)
    if int((patch == 1.0).sum().item()) == area and int((mask == 0.0).sum().item()) == (
        int(mask.numel()) - area
    ):
        return (y0, y1, x0, x1)
    return None


def _zero_outside(buf: torch.Tensor, box: tuple[int, int, int, int]) -> None:
    """Zero *buf* ``(m, 1, H, W)`` outside *box* ``(y0, y1, x0, x1)``."""
    height, width = int(buf.shape[-2]), int(buf.shape[-1])
    y0, y1, x0, x1 = box
    if y0 > 0:
        buf[:, :, :y0, :] = 0.0
    if y1 < height:
        buf[:, :, y1:, :] = 0.0
    if x0 > 0:
        buf[:, :, y0:y1, :x0] = 0.0
    if x1 < width:
        buf[:, :, y0:y1, x1:] = 0.0


def _score_run_band(
    x: torch.Tensor,
    band: _SectionBand,
    box: tuple[int, int, int, int] | None,
    weight: torch.Tensor,
    pad_shift: int = 0,
    wc: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Forward statistics ``(score, mean, own, denom, inv_sqrt)`` for one contiguous section run."""
    m = int(x.shape[0])
    if wc is not None:
        fc = x.reshape(m, -1) @ wc
        first, cross = fc[:, 0], fc[:, 1]
    elif pad_shift and band.effective_pad3 is not None:
        cross = torch.linalg.vecdot(x.reshape(m, -1), band.effective_pad3.reshape(1, -1))
        if box is not None:
            y0, y1, x0, x1 = box
            first = x[:, 0, y0 + pad_shift : y1 + pad_shift, x0 + pad_shift : x1 + pad_shift].sum(
                dim=(1, 2)
            )
        else:
            x_view = x[:, :, pad_shift:-pad_shift, pad_shift:-pad_shift]
            first = (weight * x_view).sum(dim=(-1, -2, -3))
    else:
        x_view = x[:, :, pad_shift:-pad_shift, pad_shift:-pad_shift] if pad_shift else x
        cross = torch.linalg.vecdot(x_view.reshape(m, -1), band.effective.reshape(1, -1))
        if box is not None:
            y0, y1, x0, x1 = box
            first = x_view[:, 0, y0:y1, x0:x1].sum(dim=(1, 2))
        else:
            first = (weight * x_view).sum(dim=(-1, -2, -3))
    if box is not None:
        y0, y1, x0, x1 = box
        s = pad_shift
        second = torch.linalg.vector_norm(
            x[:, 0, y0 + s : y1 + s, x0 + s : x1 + s], dim=(1, 2)
        ).square()
    else:
        x_view = x[:, :, pad_shift:-pad_shift, pad_shift:-pad_shift] if pad_shift else x
        second = (weight * x_view.square()).sum(dim=(-1, -2, -3))
    mean = first / band.total
    own = second - 2.0 * mean * first + mean.square() * band.weight_sum
    denom = (band.spread * own).clamp_min(CORRELATION.denom_floor)
    inv_sqrt = torch.rsqrt(denom)
    return cross * inv_sqrt, mean, own, denom, inv_sqrt


def _score_gathered_band(
    x: torch.Tensor,
    weight: torch.Tensor,
    effective: torch.Tensor,
    spread: torch.Tensor,
    total: torch.Tensor,
    weight_sum: torch.Tensor,
    shared_box: tuple[int, int, int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Forward statistics for a gathered batch spanning many sections."""
    m = int(x.shape[0])
    if shared_box is not None:
        y0, y1, x0, x1 = shared_box
        x_in = x[:, 0, y0:y1, x0:x1]
        first = x_in.sum(dim=(1, 2))
        second = torch.linalg.vector_norm(x_in, dim=(1, 2)).square()
        cross = torch.linalg.vecdot(x.reshape(m, -1), effective.reshape(m, -1))
    else:
        axes = (-1, -2, -3)
        first = (weight * x).sum(dim=axes)
        second = (weight * x.square()).sum(dim=axes)
        cross = torch.linalg.vecdot(x.reshape(m, -1), effective.reshape(m, -1))
    mean = first / total
    own = second - 2.0 * mean * first + mean.square() * weight_sum
    denom = (spread * own).clamp_min(CORRELATION.denom_floor)
    inv_sqrt = torch.rsqrt(denom)
    return cross * inv_sqrt, mean, own, denom, inv_sqrt


def _score_uniform_band(
    x: torch.Tensor,
    sec_count: int,
    per_sec: int,
    weight_secs: torch.Tensor,
    eff_secs: torch.Tensor,
    spread: torch.Tensor,
    total: torch.Tensor,
    weight_sum: torch.Tensor,
    shared_box: tuple[int, int, int, int] | None,
    pad_shift: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Forward statistics for ``sec_count`` sections each repeated ``per_sec`` times."""
    m = sec_count * per_sec
    x_view = x[:, :, pad_shift:-pad_shift, pad_shift:-pad_shift] if pad_shift else x
    if pad_shift:
        cross = torch.linalg.vecdot(
            x.reshape(sec_count, per_sec, -1), eff_secs.reshape(sec_count, 1, -1)
        ).reshape(m)
    else:
        cross = torch.linalg.vecdot(
            x_view.reshape(sec_count, per_sec, -1), eff_secs.reshape(sec_count, 1, -1)
        ).reshape(m)
    if shared_box is not None:
        y0, y1, x0, x1 = shared_box
        x_in = x_view[:, 0, y0:y1, x0:x1]
        first = x_in.sum(dim=(1, 2))
        second = torch.linalg.vector_norm(x_in, dim=(1, 2)).square()
    else:
        x_sk = x_view.reshape(sec_count, per_sec, 1, int(x_view.shape[-2]), int(x_view.shape[-1]))
        first = (x_sk * weight_secs).sum(dim=(-1, -2, -3)).reshape(m)
        second = (x_sk.square() * weight_secs).sum(dim=(-1, -2, -3)).reshape(m)
    mean = first / total
    own = second - 2.0 * mean * first + mean.square() * weight_sum
    denom = (spread * own).clamp_min(CORRELATION.denom_floor)
    inv_sqrt = torch.rsqrt(denom)
    return cross * inv_sqrt, mean, own, denom, inv_sqrt


def _write_run_grad(
    out: torch.Tensor,
    x: torch.Tensor,
    band: _SectionBand,
    box: tuple[int, int, int, int] | None,
    weight: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    *,
    accumulate: bool = False,
    pad_shift: int = 0,
) -> None:
    """Write or accumulate one band's gradient into *out* ``(r, 1, H, W)``."""
    r = int(out.shape[0])
    if pad_shift == 0:
        o = out.reshape(r, -1)
        xv = x.reshape(r, -1)
        ev = band.effective.reshape(1, -1)
        a1, b1, g1 = alpha.reshape(r, 1), beta.reshape(r, 1), gamma.reshape(r, 1)
        if not accumulate and box is not None:
            torch.addcmul(b1, a1, ev, out=o)
            o.addcmul_(g1, xv)
            _zero_outside(out, box)
            return
        wv = weight.reshape(1, -1)
        if accumulate:
            part = torch.addcmul(b1, g1, xv)
            o.addcmul_(part, wv)
            o.addcmul_(a1, ev)
        else:
            torch.addcmul(b1, g1, xv, out=o)
            o.mul_(wv)
            o.addcmul_(a1, ev)
        return
    if box is not None:
        y0, y1, x0, x1 = box
        s = pad_shift
        x_in = x[:, :, y0 + s : y1 + s, x0 + s : x1 + s]
        eff_in = band.effective[:, :, y0:y1, x0:x1]
        target = out[:, :, y0:y1, x0:x1]
        if accumulate:
            target.addcmul_(alpha, eff_in)
            target.add_(beta)
            target.addcmul_(gamma, x_in)
        else:
            _zero_outside(out, box)
            torch.addcmul(beta, alpha, eff_in, out=target)
            target.addcmul_(gamma, x_in)
        return
    x = x[:, :, pad_shift:-pad_shift, pad_shift:-pad_shift]
    if accumulate:
        part = torch.addcmul(beta, gamma, x)
        part.mul_(weight)
        out.add_(part)
        out.addcmul_(alpha, band.effective)
    else:
        torch.addcmul(beta, gamma, x, out=out)
        out.mul_(weight)
        out.addcmul_(alpha, band.effective)


@dataclass(frozen=True)
class BatchDefaultView:
    """One batch's view into a :class:`DefaultReference`, built once before the descent loop."""

    ref: DefaultReference
    rows: torch.Tensor
    runs: tuple[tuple[int, int, int], ...]
    mode: str
    sec_count: int
    per_sec: int
    weight: torch.Tensor
    inv_kept_c9: torch.Tensor
    effs: tuple[torch.Tensor, ...]
    eff_t3_pad: torch.Tensor | None
    spreads: tuple[torch.Tensor, ...]
    totals: tuple[torch.Tensor, ...]
    wsums: tuple[torch.Tensor, ...]
    run_wcs: tuple[tuple[torch.Tensor | None, ...], ...] = ()


class DefaultReference:
    """Precomputed per-section references for ``default_metric``, built once per stack so every
    batch of a search reuses them without duplicating images."""

    def __init__(
        self,
        stain: torch.Tensor,
        tissue: torch.Tensor,
        background: torch.Tensor,
        valid: torch.Tensor,
        *,
        masked: bool,
        whole_weight: float = 1.0,
        whole_blurs: tuple[int, ...] = (1, 3, 9),
        contrast_blurs: tuple[int, ...] = (1, 3),
        high_pass: int = 9,
    ) -> None:
        self.masked = masked
        self.whole_weight = float(whole_weight)
        self.whole_blurs = whole_blurs
        self.contrast_blurs = contrast_blurs
        self.high_pass = high_pass
        self.height = int(stain.shape[-2])
        self.width = int(stain.shape[-1])
        self.device = stain.device
        self.dtype = stain.dtype
        self.tissue = tissue.contiguous()
        self.background = background.contiguous()
        self.tissue_sum = self.tissue.sum(dim=(-1, -2, -3)).clamp_min(1.0)
        self.weight = (tissue * valid).contiguous()
        self.contrast = CorrelationReference(
            stain, self.weight, blurs=contrast_blurs, high_pass=high_pass
        )
        self.whole = None if masked else CorrelationReference(stain, self.weight, blurs=whole_blurs)
        self.k3 = torch.ones((1, 1, 3, 3), device=self.device, dtype=self.dtype)
        self.k3_avg = self.k3 / 9.0
        self.inv_c3 = 1.0 / _box_counts(self.height, self.width, 3, self.device, self.dtype)
        self.inv_c9 = 1.0 / _box_counts(self.height, self.width, 9, self.device, self.dtype)
        self.inv_c9_times_9 = self.inv_c9 * 9.0
        self.inv_c3_times_9 = self.inv_c3 * 9.0
        self.inv_kept_c9 = (self.inv_c9 / self.contrast.kept_weight).contiguous()
        self.fast_unmasked = (
            not masked and whole_blurs == (1, 3, 9) and contrast_blurs == (1, 3) and high_pass == 9
        )
        self.plans: list[_SectionPlan] = []
        self.interior_3 = True
        n = int(stain.shape[0])
        self.shared_weight = n == 1 or bool((self.weight == self.weight[:1]).all())
        if self.fast_unmasked:
            assert self.whole is not None
            refs = [
                (self.whole, 0, False),
                (self.whole, 1, True),
                (self.whole, 2, False),
                (self.contrast, 0, False),
                (self.contrast, 1, False),
            ]
            self.stacked_eff = tuple(ref.effective[idx] for ref, idx, _ in refs)
            self.stacked_spread = tuple(ref.spread[idx] for ref, idx, _ in refs)
            self.stacked_total = tuple(ref.total for ref, _, _ in refs)
            self.stacked_wsum = tuple(ref.weight_sum for ref, _, _ in refs)
            for s in range(n):
                box = _binary_box(self.weight[s, 0])
                if box is None or not (
                    box[0] >= 1
                    and box[1] <= self.height - 1
                    and box[2] >= 1
                    and box[3] <= self.width - 1
                ):
                    self.interior_3 = False
                sym_pad: int | None = None
                if (
                    box is not None
                    and box[0] == self.height - box[1]
                    and box[0] == box[2]
                    and box[0] == self.width - box[3]
                ):
                    sym_pad = box[0]
                self.plans.append(_SectionPlan(box, sym_pad, ()))
            self.stacked_eff_t3_pad = (
                F.pad(self.stacked_eff[1], (3, 3, 3, 3)).contiguous() if self.interior_3 else None
            )
            self.plans = [
                _SectionPlan(
                    plan.box,
                    plan.symmetric_pad,
                    tuple(
                        self._make_band(ref, idx, s, pad3=pad3 and self.interior_3)
                        for ref, idx, pad3 in refs
                    ),
                )
                for s, plan in enumerate(self.plans)
            ]
        else:
            self.stacked_eff = tuple(self.contrast.effective)
            self.stacked_spread = tuple(self.contrast.spread)
            self.stacked_total = (self.contrast.total,) * len(self.contrast.blurs)
            self.stacked_wsum = (self.contrast.weight_sum,) * len(self.contrast.blurs)
            self.stacked_eff_t3_pad = None
            for s in range(n):
                box = _binary_box(self.weight[s, 0])
                if box is None or not (
                    box[0] >= 1
                    and box[1] <= self.height - 1
                    and box[2] >= 1
                    and box[3] <= self.width - 1
                ):
                    self.interior_3 = False
                bands = tuple(
                    self._make_band(self.contrast, idx, s, pad3=False)
                    for idx in range(len(self.contrast.blurs))
                )
                self.plans.append(_SectionPlan(box, None, bands))
        first_box = self.plans[0].box if self.plans else None
        self.shared_box = first_box if (self.shared_weight and first_box is not None) else None
        self.shared_sym_pad = (
            self.plans[0].symmetric_pad if (self.shared_box is not None and self.plans) else None
        )

    def _make_band(
        self,
        ref: CorrelationReference,
        idx: int,
        section: int,
        *,
        pad3: bool,
    ) -> _SectionBand:
        eff = ref.effective[idx][section : section + 1]
        eff_pad3 = (
            self.stacked_eff_t3_pad[section : section + 1]
            if (pad3 and self.stacked_eff_t3_pad is not None)
            else None
        )
        return _SectionBand(
            effective=eff,
            effective_pad3=eff_pad3,
            spread=ref.spread[idx][section],
            total=ref.total[section],
            weight_sum=ref.weight_sum[section],
        )

    def _wc_matrix(self, section: int, band_idx: int, pad3: bool) -> torch.Tensor:
        w_sec = self.weight[section : section + 1]
        band = self.plans[section].bands[band_idx]
        if pad3 and band.effective_pad3 is not None:
            w_p = F.pad(w_sec, (3, 3, 3, 3))
            return torch.stack(
                [w_p.reshape(-1), band.effective_pad3.reshape(-1)], dim=1
            ).contiguous()
        return torch.stack([w_sec.reshape(-1), band.effective.reshape(-1)], dim=1).contiguous()

    def for_batch(
        self, rows: torch.Tensor, runs: tuple[tuple[int, int, int], ...]
    ) -> BatchDefaultView:
        """Build the batch's reusable view once before its descent steps."""
        lengths = [high - low for _, low, high in runs]
        if (
            lengths
            and len(runs) > 1
            and len(set(lengths)) == 1
            and min(lengths) < CORRELATION.min_mm_rows
        ):
            mode = "uniform"
            sec_count = len(runs)
            per_sec = lengths[0]
            sec_ids = torch.tensor(
                [sec for sec, _, _ in runs], dtype=torch.long, device=self.device
            )
            weight = self.weight[:1] if self.shared_weight else self.weight[sec_ids][:, None]
            inv_kept = (
                self.inv_kept_c9[:1] if self.shared_weight else self.inv_kept_c9[sec_ids][:, None]
            )
            effs = tuple(eff[sec_ids][:, None].contiguous() for eff in self.stacked_eff)
            eff_t3_pad = (
                self.stacked_eff_t3_pad[sec_ids][:, None].contiguous()
                if self.stacked_eff_t3_pad is not None
                else None
            )
            spreads = tuple(sp[rows] for sp in self.stacked_spread)
            totals = tuple(tot[rows] for tot in self.stacked_total)
            wsums = tuple(ws[rows] for ws in self.stacked_wsum)
            return BatchDefaultView(
                ref=self,
                rows=rows,
                runs=runs,
                mode=mode,
                sec_count=sec_count,
                per_sec=per_sec,
                weight=weight,
                inv_kept_c9=inv_kept,
                effs=effs,
                eff_t3_pad=eff_t3_pad,
                spreads=spreads,
                totals=totals,
                wsums=wsums,
            )
        if len(runs) <= CORRELATION.max_section_runs:
            num_bands = len(self.stacked_eff)
            run_wcs = tuple(
                tuple(
                    self._wc_matrix(
                        sec, b_idx, b_idx == 1 and self.fast_unmasked and self.interior_3
                    )
                    if (high - low) >= CORRELATION.min_mm_rows
                    else None
                    for b_idx in range(num_bands)
                )
                for sec, low, high in runs
            )
            weight = self.weight[:1] if self.shared_weight else self.weight
            inv_kept = self.inv_kept_c9[:1] if self.shared_weight else self.inv_kept_c9
            return BatchDefaultView(
                ref=self,
                rows=rows,
                runs=runs,
                mode="runs",
                sec_count=len(runs),
                per_sec=lengths[0] if lengths else 0,
                weight=weight,
                inv_kept_c9=inv_kept,
                effs=(),
                eff_t3_pad=None,
                spreads=(),
                totals=(),
                wsums=(),
                run_wcs=run_wcs,
            )
        weight = self.weight[:1] if self.shared_weight else self.weight[rows].contiguous()
        inv_kept = (
            self.inv_kept_c9[:1] if self.shared_weight else self.inv_kept_c9[rows].contiguous()
        )
        effs = tuple(eff[rows].contiguous() for eff in self.stacked_eff)
        eff_t3_pad = (
            self.stacked_eff_t3_pad[rows].contiguous()
            if self.stacked_eff_t3_pad is not None
            else None
        )
        spreads = tuple(sp[rows] for sp in self.stacked_spread)
        totals = tuple(tot[rows] for tot in self.stacked_total)
        wsums = tuple(ws[rows] for ws in self.stacked_wsum)
        return BatchDefaultView(
            ref=self,
            rows=rows,
            runs=runs,
            mode="gathered",
            sec_count=0,
            per_sec=0,
            weight=weight,
            inv_kept_c9=inv_kept,
            effs=effs,
            eff_t3_pad=eff_t3_pad,
            spreads=spreads,
            totals=totals,
            wsums=wsums,
        )

    def unmasked_loss(
        self, template: torch.Tensor, view: BatchDefaultView, template_weight: float
    ) -> torch.Tensor:
        """``(m,)``: unmasked :func:`default_metric` loss for *template* ``(m, 1, H, W)``."""
        return cast(
            torch.Tensor,
            _UnmaskedDefaultLoss.apply(template, view, float(template_weight)),
        )

    def masked_loss(
        self,
        inside: torch.Tensor,
        template: torch.Tensor,
        view: BatchDefaultView,
        template_weight: float,
    ) -> torch.Tensor:
        """``(m,)``: masked ``default_metric`` loss for *inside* and *template* ``(m, 1, H, W)``."""
        if view.mode == "runs":
            out_parts: list[torch.Tensor] = []
            for sec, low, high in view.runs:
                ins = inside[low:high]
                t_sec = self.tissue[sec : sec + 1]
                b_sec = self.background[sec : sec + 1]
                off = (t_sec * (1.0 - ins).square()).sum(dim=(-1, -2, -3))
                over = (b_sec * ins.square()).sum(dim=(-1, -2, -3))
                out_parts.append((off + over) / self.tissue_sum[sec])
            outline_term = torch.cat(out_parts) if len(out_parts) > 1 else out_parts[0]
        else:
            off = (self.tissue[view.rows] * (1.0 - inside).square()).sum(dim=(-1, -2, -3))
            over = (self.background[view.rows] * inside.square()).sum(dim=(-1, -2, -3))
            outline_term = (off + over) / self.tissue_sum[view.rows]
        contrast_term = cast(
            torch.Tensor,
            _ContrastOnlyLoss.apply(template, view, float(template_weight)),
        )
        return outline_term + contrast_term


def _box9(x: torch.Tensor, k3: torch.Tensor) -> torch.Tensor:
    """Exact 9x9 box sum factored as 3x3 (dilation 1) then 3x3 (dilation 3)."""
    return F.conv2d(F.conv2d(x, k3, padding=4), k3, padding=0, dilation=3)


def _box3_and_9_adjoint(g3: torch.Tensor, g9: torch.Tensor, k3: torch.Tensor) -> torch.Tensor:
    """Exact ``box3(g3) + box9(g9)`` in two 3x3 convolutions."""
    dy1 = F.conv2d(g9, k3, padding=4, dilation=3)
    dy1[:, :, 1:-1, 1:-1].add_(g3)
    return F.conv2d(dy1, k3, padding=0)


class _UnmaskedDefaultLoss(torch.autograd.Function):
    """Exact unmasked ``default_metric`` with factored 3+9 box filters and zero-copy scoring."""

    @staticmethod
    def forward(
        ctx: Any,
        template: torch.Tensor,
        view: BatchDefaultView,
        template_weight: float,
    ) -> torch.Tensor:
        ref = view.ref
        runs = view.runs
        k3, k3_avg = ref.k3, ref.k3_avg
        interior_3 = ref.interior_3
        y1 = F.conv2d(template, k3_avg, padding=4)
        t3 = y1 if interior_3 else y1[:, :, 3:-3, 3:-3].contiguous() * ref.inv_c3_times_9
        t9 = F.conv2d(y1, k3, padding=0, dilation=3) * ref.inv_c9_times_9
        sym_pad = (
            ref.shared_sym_pad
            if ref.shared_sym_pad is not None
            else (ref.plans[runs[0][0]].symmetric_pad if len(runs) == 1 else None)
        )
        if sym_pad is not None:
            inner = (
                template[:, :, sym_pad : ref.height - sym_pad, sym_pad : ref.width - sym_pad]
                if sym_pad
                else template
            )
            hp = F.conv2d(F.conv2d(inner, k3, padding=4 + sym_pad), k3, padding=0, dilation=3)
        elif view.mode == "runs":
            t_w = torch.empty_like(template)
            for sec, low, high in runs:
                torch.mul(template[low:high], ref.weight[sec : sec + 1], out=t_w[low:high])
            hp = _box9(t_w, k3)
        elif view.mode == "uniform":
            t_sk = template.reshape(view.sec_count, view.per_sec, 1, ref.height, ref.width)
            hp = _box9((t_sk * view.weight).reshape_as(template), k3)
        else:
            hp = _box9(template * view.weight, k3)
        if ref.shared_weight:
            band = torch.addcmul(template, hp, view.inv_kept_c9, value=-1.0)
        elif view.mode == "runs":
            band = torch.empty_like(template)
            for sec, low, high in runs:
                torch.addcmul(
                    template[low:high],
                    hp[low:high],
                    ref.inv_kept_c9[sec : sec + 1],
                    value=-1.0,
                    out=band[low:high],
                )
        elif view.mode == "uniform":
            hp_sk = hp.reshape(view.sec_count, view.per_sec, 1, ref.height, ref.width)
            t_sk = template.reshape(view.sec_count, view.per_sec, 1, ref.height, ref.width)
            band = torch.addcmul(t_sk, hp_sk, view.inv_kept_c9, value=-1.0).reshape_as(template)
        else:
            band = torch.addcmul(template, hp, view.inv_kept_c9, value=-1.0)
        b3 = F.conv2d(band, k3_avg, padding=1)
        if not interior_3:
            b3 = b3 * ref.inv_c3_times_9
        del hp
        xs = (template, t3, t9, band, b3)
        all_stats: list[tuple[torch.Tensor, ...]] = []
        if view.mode == "runs":
            for band_idx, x in enumerate(xs):
                pad_shift = 3 if (band_idx == 1 and interior_3) else 0
                if len(runs) == 1:
                    sec = runs[0][0]
                    plan = ref.plans[sec]
                    all_stats.append(
                        _score_run_band(
                            x,
                            plan.bands[band_idx],
                            plan.box,
                            ref.weight[sec : sec + 1],
                            pad_shift,
                            view.run_wcs[0][band_idx],
                        )
                    )
                else:
                    parts = [
                        _score_run_band(
                            x[low:high],
                            ref.plans[sec].bands[band_idx],
                            ref.plans[sec].box,
                            ref.weight[sec : sec + 1],
                            pad_shift,
                            view.run_wcs[r_idx][band_idx],
                        )
                        for r_idx, (sec, low, high) in enumerate(runs)
                    ]
                    all_stats.append(tuple(torch.cat([p[k] for p in parts]) for k in range(5)))
        elif view.mode == "uniform":
            for band_idx, x in enumerate(xs):
                pad_shift = 3 if (band_idx == 1 and interior_3) else 0
                eff_sec = (
                    view.eff_t3_pad
                    if (pad_shift and view.eff_t3_pad is not None)
                    else view.effs[band_idx]
                )
                all_stats.append(
                    _score_uniform_band(
                        x,
                        view.sec_count,
                        view.per_sec,
                        view.weight,
                        eff_sec,
                        view.spreads[band_idx],
                        view.totals[band_idx],
                        view.wsums[band_idx],
                        ref.shared_box,
                        pad_shift,
                    )
                )
        else:
            for band_idx, x in enumerate(xs):
                x_view = x[:, :, 3:-3, 3:-3] if (band_idx == 1 and interior_3) else x
                all_stats.append(
                    _score_gathered_band(
                        x_view,
                        view.weight,
                        view.effs[band_idx],
                        view.spreads[band_idx],
                        view.totals[band_idx],
                        view.wsums[band_idx],
                        ref.shared_box,
                    )
                )
        whole_score = (all_stats[0][0] + all_stats[1][0] + all_stats[2][0]) / 3.0
        contrast_score = (all_stats[3][0] + all_stats[4][0]) / 2.0
        loss = ref.whole_weight * (1.0 - whole_score) + template_weight * (1.0 - contrast_score)
        ctx.view = view
        ctx.template_weight = template_weight
        ctx.save_for_backward(template, t3, t9, band, b3, *[t for s in all_stats for t in s])
        return loss

    @staticmethod
    def backward(ctx: Any, *grads: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        view: BatchDefaultView = ctx.view
        ref = view.ref
        runs = view.runs
        interior_3 = ref.interior_3
        k3, k3_avg = ref.k3, ref.k3_avg
        saved = ctx.saved_tensors
        template, t3, t9, band, b3 = saved[:5]
        grad_out = grads[0]
        w_scale = -ref.whole_weight / 3.0
        c_scale = -ctx.template_weight / 2.0
        scales = (w_scale, w_scale, w_scale, c_scale, c_scale)

        def band_coeffs(
            idx: int, extra: float = 1.0
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            score, mean, own, denom, inv_sqrt = saved[5 + idx * 5 : 5 + (idx + 1) * 5]
            g_val = grad_out * (scales[idx] * extra)
            if view.mode == "runs":
                if len(runs) == 1:
                    b = ref.plans[runs[0][0]].bands[idx]
                    return _band_grad_coeffs(
                        b.spread, b.total, b.weight_sum, score, mean, own, denom, inv_sqrt, g_val
                    )
                return _band_grad_coeffs(
                    ref.stacked_spread[idx][view.rows],
                    ref.stacked_total[idx][view.rows],
                    ref.stacked_wsum[idx][view.rows],
                    score,
                    mean,
                    own,
                    denom,
                    inv_sqrt,
                    g_val,
                )
            return _band_grad_coeffs(
                view.spreads[idx],
                view.totals[idx],
                view.wsums[idx],
                score,
                mean,
                own,
                denom,
                inv_sqrt,
                g_val,
            )

        def fill_grad(
            out: torch.Tensor,
            x: torch.Tensor,
            idx: int,
            coeffs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
            *,
            accumulate: bool = False,
            pad_shift: int = 0,
        ) -> None:
            alpha, beta, gamma = coeffs
            if view.mode == "runs":
                for sec, low, high in runs:
                    plan = ref.plans[sec]
                    _write_run_grad(
                        out[low:high],
                        x[low:high],
                        plan.bands[idx],
                        plan.box,
                        ref.weight[sec : sec + 1],
                        alpha[low:high],
                        beta[low:high],
                        gamma[low:high],
                        accumulate=accumulate,
                        pad_shift=pad_shift,
                    )
                return
            if view.mode == "uniform":
                sc, ps = view.sec_count, view.per_sec
                if pad_shift == 0:
                    o_1d = out.reshape(sc, ps, -1)
                    x_1d = x.reshape(sc, ps, -1)
                    e_1d = view.effs[idx].reshape(sc, 1, -1)
                    a1, b1, g1 = (
                        alpha.reshape(sc, ps, 1),
                        beta.reshape(sc, ps, 1),
                        gamma.reshape(sc, ps, 1),
                    )
                    if not accumulate and ref.shared_box is not None:
                        torch.addcmul(b1, a1, e_1d, out=o_1d)
                        o_1d.addcmul_(g1, x_1d)
                        _zero_outside(out, ref.shared_box)
                        return
                    w_1d = view.weight.reshape(1 if ref.shared_weight else sc, 1, -1)
                    if accumulate:
                        part = torch.addcmul(b1, g1, x_1d)
                        o_1d.addcmul_(part, w_1d)
                        o_1d.addcmul_(a1, e_1d)
                    else:
                        torch.addcmul(b1, g1, x_1d, out=o_1d)
                        o_1d.mul_(w_1d)
                        o_1d.addcmul_(a1, e_1d)
                    return
                a_sk = alpha.reshape(sc, ps, 1, 1, 1)
                b_sk = beta.reshape(sc, ps, 1, 1, 1)
                g_sk = gamma.reshape(sc, ps, 1, 1, 1)
                box = ref.shared_box
                if box is not None:
                    y0, y1, x0, x1 = box
                    s = pad_shift
                    o_sk = out.reshape(sc, ps, 1, ref.height, ref.width)
                    x_sk = x.reshape(sc, ps, 1, int(x.shape[-2]), int(x.shape[-1]))
                    x_in = x_sk[:, :, :, y0 + s : y1 + s, x0 + s : x1 + s]
                    eff_in = view.effs[idx][:, :, :, y0:y1, x0:x1]
                    target = o_sk[:, :, :, y0:y1, x0:x1]
                    if accumulate:
                        target.addcmul_(a_sk, eff_in)
                        target.add_(b_sk)
                        target.addcmul_(g_sk, x_in)
                    else:
                        _zero_outside(out, box)
                        torch.addcmul(b_sk, a_sk, eff_in, out=target)
                        target.addcmul_(g_sk, x_in)
                    return
                x_view = x[:, :, pad_shift:-pad_shift, pad_shift:-pad_shift]
                o_sk = out.reshape(sc, ps, 1, ref.height, ref.width)
                x_sk = x_view.reshape(sc, ps, 1, ref.height, ref.width)
                if accumulate:
                    part = torch.addcmul(b_sk, g_sk, x_sk)
                    part.mul_(view.weight)
                    o_sk.add_(part)
                    o_sk.addcmul_(a_sk, view.effs[idx])
                else:
                    torch.addcmul(b_sk, g_sk, x_sk, out=o_sk)
                    o_sk.mul_(view.weight)
                    o_sk.addcmul_(a_sk, view.effs[idx])
                return
            box = ref.shared_box
            if pad_shift == 0:
                m = int(out.shape[0])
                o_1d = out.reshape(m, -1)
                x_1d = x.reshape(m, -1)
                e_1d = view.effs[idx].reshape(m, -1)
                a1, b1, g1 = alpha.reshape(m, 1), beta.reshape(m, 1), gamma.reshape(m, 1)
                if not accumulate and box is not None:
                    torch.addcmul(b1, a1, e_1d, out=o_1d)
                    o_1d.addcmul_(g1, x_1d)
                    _zero_outside(out, box)
                    return
                w_1d = view.weight.reshape(1 if ref.shared_weight else m, -1)
                if accumulate:
                    part = torch.addcmul(b1, g1, x_1d)
                    o_1d.addcmul_(part, w_1d)
                    o_1d.addcmul_(a1, e_1d)
                else:
                    torch.addcmul(b1, g1, x_1d, out=o_1d)
                    o_1d.mul_(w_1d)
                    o_1d.addcmul_(a1, e_1d)
                return
            if box is not None:
                y0, y1, x0, x1 = box
                s = pad_shift
                x_in = x[:, :, y0 + s : y1 + s, x0 + s : x1 + s]
                eff_in = view.effs[idx][:, :, y0:y1, x0:x1]
                target = out[:, :, y0:y1, x0:x1]
                if accumulate:
                    target.addcmul_(alpha, eff_in)
                    target.add_(beta)
                    target.addcmul_(gamma, x_in)
                else:
                    _zero_outside(out, box)
                    torch.addcmul(beta, alpha, eff_in, out=target)
                    target.addcmul_(gamma, x_in)
                return
            x_view = x[:, :, pad_shift:-pad_shift, pad_shift:-pad_shift]
            if accumulate:
                part = torch.addcmul(beta, gamma, x_view)
                part.mul_(view.weight)
                out.add_(part)
                out.addcmul_(alpha, view.effs[idx])
            else:
                torch.addcmul(beta, gamma, x_view, out=out)
                out.mul_(view.weight)
                out.addcmul_(alpha, view.effs[idx])

        g_b3 = torch.empty_like(template)
        fill_grad(g_b3, b3, 4, band_coeffs(4))
        if interior_3:
            g_band = F.conv2d(g_b3, k3_avg, padding=1)
        else:
            g_b3.mul_(ref.inv_c3)
            g_band = F.conv2d(g_b3, k3, padding=1)
        del g_b3
        fill_grad(g_band, band, 3, band_coeffs(3), accumulate=True)

        g_t3 = torch.empty_like(template)
        t3_extra = (1.0 / 9.0) if interior_3 else 1.0
        fill_grad(g_t3, t3, 1, band_coeffs(1, t3_extra), pad_shift=3 if interior_3 else 0)
        if not interior_3:
            g_t3.mul_(ref.inv_c3)
        g_t9 = torch.empty_like(template)
        fill_grad(g_t9, t9, 2, band_coeffs(2))
        g_t9.mul_(ref.inv_c9)
        g_template = _box3_and_9_adjoint(g_t3, g_t9, k3)
        del g_t3, g_t9
        g_template.add_(g_band)

        if ref.shared_weight:
            g_hp = _box9(g_band * view.inv_kept_c9, k3)
            box = ref.shared_box
            if box is not None:
                y0, y1, x0, x1 = box
                g_template[:, :, y0:y1, x0:x1].sub_(g_hp[:, :, y0:y1, x0:x1])
            else:
                g_template.addcmul_(g_hp, view.weight, value=-1.0)
        elif view.mode == "runs":
            hp_in = torch.empty_like(g_band)
            for sec, low, high in runs:
                torch.mul(g_band[low:high], ref.inv_kept_c9[sec : sec + 1], out=hp_in[low:high])
            g_hp = _box9(hp_in, k3)
            for sec, low, high in runs:
                box = ref.plans[sec].box
                if box is not None:
                    y0, y1, x0, x1 = box
                    g_template[low:high, :, y0:y1, x0:x1].sub_(g_hp[low:high, :, y0:y1, x0:x1])
                else:
                    g_template[low:high].addcmul_(
                        g_hp[low:high], ref.weight[sec : sec + 1], value=-1.0
                    )
        elif view.mode == "uniform":
            gb_sk = g_band.reshape(view.sec_count, view.per_sec, 1, ref.height, ref.width)
            g_hp = _box9((gb_sk * view.inv_kept_c9).reshape_as(g_band), k3)
            gt_sk = g_template.reshape(view.sec_count, view.per_sec, 1, ref.height, ref.width)
            ghp_sk = g_hp.reshape(view.sec_count, view.per_sec, 1, ref.height, ref.width)
            gt_sk.addcmul_(ghp_sk, view.weight, value=-1.0)
        else:
            g_hp = _box9(g_band * view.inv_kept_c9, k3)
            g_template.addcmul_(g_hp, view.weight, value=-1.0)

        fill_grad(g_template, template, 0, band_coeffs(0), accumulate=True)
        return g_template, None, None


class _ContrastOnlyLoss(torch.autograd.Function):
    """High-passed inner contrast loss for masked :func:`default_metric`."""

    @staticmethod
    def forward(
        ctx: Any,
        template: torch.Tensor,
        view: BatchDefaultView,
        template_weight: float,
    ) -> torch.Tensor:
        ref = view.ref
        runs = view.runs
        k3, k3_avg = ref.k3, ref.k3_avg
        interior_3 = ref.interior_3
        if view.mode == "runs":
            t_w = torch.empty_like(template)
            for sec, low, high in runs:
                torch.mul(template[low:high], ref.weight[sec : sec + 1], out=t_w[low:high])
            hp = _box9(t_w, k3)
            band = torch.empty_like(template)
            for sec, low, high in runs:
                torch.addcmul(
                    template[low:high],
                    hp[low:high],
                    ref.inv_kept_c9[sec : sec + 1],
                    value=-1.0,
                    out=band[low:high],
                )
        elif view.mode == "uniform":
            t_sk = template.reshape(view.sec_count, view.per_sec, 1, ref.height, ref.width)
            hp = _box9((t_sk * view.weight).reshape_as(template), k3)
            hp_sk = hp.reshape(view.sec_count, view.per_sec, 1, ref.height, ref.width)
            band = torch.addcmul(t_sk, hp_sk, view.inv_kept_c9, value=-1.0).reshape_as(template)
        else:
            hp = _box9(template * view.weight, k3)
            band = torch.addcmul(template, hp, view.inv_kept_c9, value=-1.0)
        b3 = F.conv2d(band, k3_avg, padding=1)
        if not interior_3:
            b3 = b3 * ref.inv_c3_times_9
        xs = (band, b3)
        all_stats: list[tuple[torch.Tensor, ...]] = []
        if view.mode == "runs":
            for band_idx, x in enumerate(xs):
                if len(runs) == 1:
                    sec = runs[0][0]
                    plan = ref.plans[sec]
                    all_stats.append(
                        _score_run_band(
                            x,
                            plan.bands[band_idx],
                            plan.box,
                            ref.weight[sec : sec + 1],
                            wc=view.run_wcs[0][band_idx],
                        )
                    )
                else:
                    parts = [
                        _score_run_band(
                            x[low:high],
                            ref.plans[sec].bands[band_idx],
                            ref.plans[sec].box,
                            ref.weight[sec : sec + 1],
                            wc=view.run_wcs[r_idx][band_idx],
                        )
                        for r_idx, (sec, low, high) in enumerate(runs)
                    ]
                    all_stats.append(tuple(torch.cat([p[k] for p in parts]) for k in range(5)))
        elif view.mode == "uniform":
            for band_idx, x in enumerate(xs):
                all_stats.append(
                    _score_uniform_band(
                        x,
                        view.sec_count,
                        view.per_sec,
                        view.weight,
                        view.effs[band_idx],
                        view.spreads[band_idx],
                        view.totals[band_idx],
                        view.wsums[band_idx],
                        ref.shared_box,
                    )
                )
        else:
            for band_idx, x in enumerate(xs):
                all_stats.append(
                    _score_gathered_band(
                        x,
                        view.weight,
                        view.effs[band_idx],
                        view.spreads[band_idx],
                        view.totals[band_idx],
                        view.wsums[band_idx],
                        ref.shared_box,
                    )
                )
        contrast_score = (all_stats[0][0] + all_stats[1][0]) / 2.0
        loss = template_weight * (1.0 - contrast_score)
        ctx.view = view
        ctx.template_weight = template_weight
        ctx.save_for_backward(band, b3, *[t for s in all_stats for t in s])
        return loss

    @staticmethod
    def backward(ctx: Any, *grads: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        view: BatchDefaultView = ctx.view
        ref = view.ref
        runs = view.runs
        interior_3 = ref.interior_3
        k3, k3_avg = ref.k3, ref.k3_avg
        saved = ctx.saved_tensors
        band, b3 = saved[0], saved[1]
        grad_out = grads[0]
        c_scale = -ctx.template_weight / 2.0

        def band_coeffs(idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            score, mean, own, denom, inv_sqrt = saved[2 + idx * 5 : 2 + (idx + 1) * 5]
            g_val = grad_out * c_scale
            if view.mode == "runs":
                if len(runs) == 1:
                    b = ref.plans[runs[0][0]].bands[idx]
                    return _band_grad_coeffs(
                        b.spread, b.total, b.weight_sum, score, mean, own, denom, inv_sqrt, g_val
                    )
                return _band_grad_coeffs(
                    ref.contrast.spread[idx][view.rows],
                    ref.contrast.total[view.rows],
                    ref.contrast.weight_sum[view.rows],
                    score,
                    mean,
                    own,
                    denom,
                    inv_sqrt,
                    g_val,
                )
            return _band_grad_coeffs(
                view.spreads[idx],
                view.totals[idx],
                view.wsums[idx],
                score,
                mean,
                own,
                denom,
                inv_sqrt,
                g_val,
            )

        def fill_grad(
            out: torch.Tensor,
            x: torch.Tensor,
            idx: int,
            coeffs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
            *,
            accumulate: bool = False,
        ) -> None:
            alpha, beta, gamma = coeffs
            if view.mode == "runs":
                for sec, low, high in runs:
                    plan = ref.plans[sec]
                    _write_run_grad(
                        out[low:high],
                        x[low:high],
                        plan.bands[idx],
                        plan.box,
                        ref.weight[sec : sec + 1],
                        alpha[low:high],
                        beta[low:high],
                        gamma[low:high],
                        accumulate=accumulate,
                    )
                return
            if view.mode == "uniform":
                sc, ps = view.sec_count, view.per_sec
                a_sk = alpha.reshape(sc, ps, 1, 1, 1)
                b_sk = beta.reshape(sc, ps, 1, 1, 1)
                g_sk = gamma.reshape(sc, ps, 1, 1, 1)
                o_sk = out.reshape(sc, ps, 1, ref.height, ref.width)
                x_sk = x.reshape(sc, ps, 1, ref.height, ref.width)
                if accumulate:
                    part = torch.addcmul(b_sk, g_sk, x_sk)
                    part.mul_(view.weight)
                    o_sk.add_(part)
                    o_sk.addcmul_(a_sk, view.effs[idx])
                else:
                    torch.addcmul(b_sk, g_sk, x_sk, out=o_sk)
                    o_sk.mul_(view.weight)
                    o_sk.addcmul_(a_sk, view.effs[idx])
                return
            if accumulate:
                part = torch.addcmul(beta, gamma, x)
                part.mul_(view.weight)
                out.add_(part)
                out.addcmul_(alpha, view.effs[idx])
            else:
                torch.addcmul(beta, gamma, x, out=out)
                out.mul_(view.weight)
                out.addcmul_(alpha, view.effs[idx])

        g_b3 = torch.empty_like(band)
        fill_grad(g_b3, b3, 1, band_coeffs(1))
        if interior_3:
            g_band = F.conv2d(g_b3, k3_avg, padding=1)
        else:
            g_b3.mul_(ref.inv_c3)
            g_band = F.conv2d(g_b3, k3, padding=1)
        fill_grad(g_band, band, 0, band_coeffs(0), accumulate=True)
        if view.mode == "runs":
            hp_in = torch.empty_like(g_band)
            for sec, low, high in runs:
                torch.mul(g_band[low:high], ref.inv_kept_c9[sec : sec + 1], out=hp_in[low:high])
            g_hp = _box9(hp_in, k3)
            g_template = g_band.clone()
            for sec, low, high in runs:
                g_template[low:high].addcmul_(g_hp[low:high], ref.weight[sec : sec + 1], value=-1.0)
        elif view.mode == "uniform":
            gb_sk = g_band.reshape(view.sec_count, view.per_sec, 1, ref.height, ref.width)
            g_hp = _box9((gb_sk * view.inv_kept_c9).reshape_as(g_band), k3)
            ghp_sk = g_hp.reshape(view.sec_count, view.per_sec, 1, ref.height, ref.width)
            g_template = torch.addcmul(gb_sk, ghp_sk, view.weight, value=-1.0).reshape_as(g_band)
        else:
            g_hp = _box9(g_band * view.inv_kept_c9, k3)
            g_template = torch.addcmul(g_band, g_hp, view.weight, value=-1.0)
        return g_template, None, None


def correlation(
    section: torch.Tensor,
    atlas: torch.Tensor,
    weight: torch.Tensor,
    *,
    blurs: Sequence[int] = (1, 5, 11),
    high_pass: int = 0,
) -> torch.Tensor:
    """``(n,)``: the mean, over *blurs*, of the masked normalized
    cross-correlation of *section* and *atlas* (``-1`` to ``1``; higher is
    better). With *high_pass* (a width), each image first loses its blur of
    that width, inside *weight*: the inner contrast is compared without the
    outline's. A loss that reads one section against many atlas images makes
    a :class:`CorrelationReference` once instead.
    """
    reference = CorrelationReference(section, weight, blurs=blurs, high_pass=high_pass)
    return reference.correlation(atlas)


@dataclass(frozen=True)
class _Explained:
    """``ridge`` keeps the least-squares system solvable when a class is absent."""

    ridge: float = 1e-3


EXPLAINED = _Explained()


def unexplained(
    stain: torch.Tensor,
    classes: torch.Tensor,
    weight: torch.Tensor,
    *,
    extra: Sequence[torch.Tensor] = (),
) -> torch.Tensor:
    """``(n,)``: the share of *stain*'s weighted variance (``0`` to ``1``;
    lower is better) left after fitting it, per section, as a weighted sum of
    the class shares *classes* ``(n, H, W, K)`` (``sample.classes`` at the
    section's pixels), the rest of the brain (one minus their sum) and *extra*
    images ``(n, 1, H, W)`` (an atlas template, say). The fit is closed form,
    so the score follows the placement's gradient.
    """
    n = stain.shape[0]
    shares = classes.reshape(n, -1, classes.shape[-1])
    rest = (1.0 - shares.sum(dim=-1, keepdim=True)).clamp_min(0.0)
    columns = [shares, rest] + [image.reshape(n, -1, 1) for image in extra]
    design = torch.cat(columns, dim=-1)
    root = weight.reshape(n, -1, 1).clamp_min(0.0).sqrt()
    target = stain.reshape(n, -1, 1) * root
    weighted = design * root
    gram = weighted.transpose(1, 2) @ weighted
    eye = torch.eye(gram.shape[-1], dtype=gram.dtype, device=gram.device)
    solved = torch.linalg.solve(gram + EXPLAINED.ridge * eye, weighted.transpose(1, 2) @ target)
    residual = target - weighted @ solved
    flat = weight.reshape(n, -1)
    total = flat.sum(dim=-1).clamp_min(1e-6)
    values = stain.reshape(n, -1)
    mean = (values * flat).sum(dim=-1, keepdim=True) / total[:, None]
    spread = ((values - mean).square() * flat).sum(dim=-1).clamp_min(1e-12)
    return residual.square().sum(dim=(-1, -2)) / spread


@dataclass(frozen=True)
class _Matched:
    """``ridge`` keeps the least-squares system solvable where a moving image is flat.

    The system's sums run over every pixel, a few columns wide. On a GPU, as one matrix product
    that shape runs as cuBLAS's slow split-K kernel at every step of a fit, about 25 times slower
    than summing products of columns, *chunk_values* values at a time. On the CPU it is the
    other way round: the products of columns fill an array of every pixel's ``k x j`` values
    before they are summed, and the matrix product is 6 to 20 times faster than that, more the
    fewer the threads.
    """

    ridge: float = 1e-6
    chunk_values: int = 1 << 24


MATCHED = _Matched()


def _summed_products(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """``(n, k, j)``: ``left.mT @ right`` for *left* ``(n, P, k)`` and *right* ``(n, P, j)``:
    that matrix product on the CPU, products of columns summed on a GPU (:class:`_Matched`)."""
    if left.device.type == "cpu":
        return left.mT @ right
    n, rows = int(left.shape[0]), int(left.shape[1])
    each = max(1, n * int(left.shape[2]) * int(right.shape[2]))
    step = max(1, MATCHED.chunk_values // each)
    total = (left[:, :step, :, None] * right[:, :step, None, :]).sum(1)
    for low in range(step, rows, step):
        total = total + (
            left[:, low : low + step, :, None] * right[:, low : low + step, None, :]
        ).sum(1)
    return total


def intensity_matched(
    moving: torch.Tensor,
    fixed: torch.Tensor,
    weight: torch.Tensor,
    *,
    order: int = 1,
    ridge: float | Callable[[torch.Tensor], torch.Tensor] | None = None,
    hold_map: bool = False,
) -> torch.Tensor:
    """``(n, C, H, W)``: the *moving* images ``(n, K, H, W)`` (the atlas,
    resampled onto the sections) in the intensities of *fixed*
    ``(n, C, H, W)`` (the sections): per section and channel, the weighted
    least-squares sum of a constant and the moving images' powers up to
    *order* (LDDMM's contrast map; 1 is a gain and an offset). The fit is
    closed form, so the result follows the transform's gradient. *ridge* is
    added to the least-squares system as it is (STalign's 0.1), or a callable
    of the systems ``(n, k, k)`` gives each its own (``(n, 1, 1)``, or
    ``(n, k, k)`` whose diagonal is added); None adds a millionth of its mean
    diagonal. *hold_map* takes no gradient through the map's coefficients
    (STalign's), only through the moving images.
    """
    n = moving.shape[0]
    flat = moving.reshape(n, moving.shape[1], -1).transpose(1, 2)
    columns = [torch.ones_like(flat[..., :1])] + [flat**power for power in range(1, order + 1)]
    design = torch.cat(columns, dim=-1)
    with torch.set_grad_enabled(torch.is_grad_enabled() and not hold_map):
        root = weight.reshape(n, -1, 1).clamp_min(0.0).sqrt()
        target = fixed.reshape(n, fixed.shape[1], -1).transpose(1, 2) * root
        weighted = design * root
        gram = _summed_products(weighted, weighted)
        eye = torch.eye(gram.shape[-1], dtype=gram.dtype, device=gram.device)
        if ridge is None:
            added = MATCHED.ridge * gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1).clamp_min(1e-12)
            system = gram + added[:, None, None] * eye
        elif callable(ridge):
            system = gram + ridge(gram) * eye
        else:
            system = gram + float(ridge) * eye
        solved = torch.linalg.solve_ex(system, _summed_products(weighted, target)).result
    return (design @ solved).transpose(1, 2).reshape(fixed.shape)


def mean_squares(moving: torch.Tensor, fixed: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``(n,)``: the weighted mean squared difference of *moving* and
    *fixed* ``(n, C, H, W)``, summed over the channels (lower is better):
    LDDMM's matching term with ``intensity_matched`` as *moving* and, for the
    EM variant, ``mixture_weights(...).matching`` in *weight*.
    """
    held = weight.clamp_min(0.0)
    squared = (moving - fixed).square().sum(dim=1, keepdim=True)
    return (squared * held).sum(dim=(1, 2, 3)) / held.sum(dim=(1, 2, 3)).clamp_min(1e-6)


def anchors(distance_mm: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """``(n,)``: the mean distance of each section's anchor points to the
    region each should lie in. *distance_mm* ``(n, k)`` is
    ``sampler(points).distance(region)`` at the points; *weight* ``(n, k)``
    leaves out a section's unused slots (0).
    """
    held = torch.ones_like(distance_mm) if weight is None else weight
    return (distance_mm * held).sum(dim=-1) / held.sum(dim=-1).clamp_min(1.0)


def _determinant(xy: torch.Tensor) -> torch.Tensor:
    across = xy[:, :-1, 1:] - xy[:, :-1, :-1]
    down = xy[:, 1:, :-1] - xy[:, :-1, :-1]
    return across[..., 0] * down[..., 1] - across[..., 1] * down[..., 0]


def folds(
    xy: torch.Tensor,
    start: torch.Tensor,
    *,
    shrink: float = 0.45,
    grow: float = 2.1,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """``(n,)``: how far the map *xy* ``(n, H, W, 2)`` folds or tears against
    *start* (the linear map it bends): the squared amount the area ratio of
    each pixel falls below *shrink* or rises above *grow*. 0 for a map that
    neither folds nor tears; a folded pixel (ratio below 0) costs most.
    *start* may be mirrored (a negative area); with *weight* ``(n, 1, H, W)``
    a pixel counts only where it and its right and lower neighbours are
    held, so a stack's padding is left out.
    """
    linear = _determinant(start).detach()
    mirrored = torch.where(linear < 0, -torch.ones_like(linear), torch.ones_like(linear))
    ratio = _determinant(xy) / (mirrored * linear.abs().clamp_min(1e-6))
    cost = F.relu(shrink - ratio).square() + F.relu(ratio - grow).square()
    if weight is None:
        return cost.mean(dim=(-1, -2))
    held = weight[:, 0, :-1, :-1] * weight[:, 0, :-1, 1:] * weight[:, 0, 1:, :-1]
    return (cost * held).sum(dim=(-1, -2)) / held.sum(dim=(-1, -2)).clamp_min(1.0)
