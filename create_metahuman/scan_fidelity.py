"""Deterministic, geometry-only checks for visible scan detail."""
import numpy as np


def freeze_witness(center, horizontal, vertical, directions, sample_depth, native_regions, *, reach=.26):
    """Freeze ray origins, scan depths, and native anatomical labels for review."""
    center = np.asarray(center, dtype=float)
    h, v = np.meshgrid(horizontal, vertical)
    views = []
    for yaw in directions:
        radians = np.radians(yaw)
        direction = np.array((np.sin(radians), -np.cos(radians), 0.))
        right = np.array((np.cos(radians), np.sin(radians), 0.))
        origins = center + h.ravel()[:, None] * right + v.ravel()[:, None] * [0, 0, 1] + reach * direction
        reference, structure = sample_depth(origins, direction)
        valid = np.isfinite(reference.ravel()) & np.isfinite(structure.ravel())
        ids = np.flatnonzero(valid)
        positions = origins[ids] + (structure.ravel()[ids] - reach)[:, None] * direction
        labels = np.zeros(len(origins), dtype=np.uint8)
        labels[ids] = native_regions(positions)
        views.append(dict(horizontal=right, direction=direction, origins=origins, masks=labels.reshape(h.shape),
                          source_depth=reference, valid=labels > 0))
    return views


def measure(witnesses, candidates):
    """Measure depth and local relief on the same labeled rays in every round."""
    if len(witnesses) != len(candidates):
        raise ValueError('Each scan witness needs one candidate depth image')
    samples, relief, excess, expected = {}, {}, {}, {}
    for (reference, labels), candidate in zip(witnesses, candidates):
        if reference.shape != labels.shape or reference.shape != candidate.shape or reference.ndim != 2:
            raise ValueError('Use matching reference depths, candidate depths and region labels')
        valid = np.isfinite(reference) & np.isfinite(candidate)
        difference = (candidate - reference) * 1000.
        for label in np.unique(labels[labels > 0]):
            mark = labels == label
            expected[label] = expected.get(label, 0) + int(np.count_nonzero(mark & np.isfinite(reference)))
            samples.setdefault(label, []).append(difference[mark & valid])
            changes = relief.setdefault(label, [])
            false_steps = excess.setdefault(label, [])
            for axis in (0, 1):
                values, mask = np.swapaxes(difference, axis, 0), np.swapaxes(mark & valid, axis, 0)
                same = mask[:-1] & mask[1:]
                changes.append((values[1:] - values[:-1])[same])
                source = np.swapaxes(reference, axis, 0)
                fitted = np.swapaxes(candidate, axis, 0)
                source_step = abs(source[1:] - source[:-1])[same] * 1000.
                fitted_step = abs(fitted[1:] - fitted[:-1])[same] * 1000.
                false_steps.append(np.maximum(fitted_step - source_step - 1., 0.))
    report = {}
    for label in sorted(expected):
        error, detail = np.concatenate(samples[label]), np.concatenate(relief[label])
        coverage = len(error) / max(expected[label], 1)
        available = len(error) > 12 and len(detail) > 12
        rmse = float(np.sqrt(np.mean(error**2))) if available else None
        relief_rmse = float(np.sqrt(np.mean(detail**2))) if available else None
        false_steps = np.concatenate(excess[label])
        report[int(label)] = {
            'rays': len(error), 'coverage': coverage, 'depth_rms_mm': rmse,
            'depth_p95_mm': float(np.quantile(np.abs(error), .95)) if available else None,
            'relief_rms_mm': relief_rmse, 'score': .70 * rmse + .30 * relief_rmse if available else None,
            'excess_depth_step_rms_mm': float(np.sqrt(np.mean(false_steps**2))) if available else None,
            'depth_over_3mm_fraction': float(np.mean(abs(error) > 3.)) if available else None,
        }
    return report


def surface_residual(points, normals, views, images, horizontal, vertical, region):
    """Recover a bounded motion from the same visible surface in multiple views."""
    offset = np.zeros_like(points)
    confidence_sum = np.zeros(len(points))
    distant = np.zeros(len(points), dtype=bool)
    step = horizontal[1] - horizontal[0]
    for view, image in zip(views, images):
        direction = view['direction']
        right = np.array((-direction[1], direction[0], 0.))
        columns = np.rint((points @ right - horizontal[0]) / step).astype(int)
        rows = np.rint((points[:, 2] - vertical[0]) / step).astype(int)
        inside = (columns >= 0) & (columns < len(horizontal)) & (rows >= 0) & (rows < len(vertical))
        ids = np.flatnonzero(inside)
        pixels = rows[ids], columns[ids]
        reference, current = view['source_depth'][pixels], image[pixels]
        facing = normals[ids] @ direction
        separation = reference - current
        visible = ((view['masks'][pixels] == region) & np.isfinite(separation) & (facing > .39)
                   & (abs(points[ids] @ direction - current) < .7 * step))
        nearby = abs(separation) <= 3 * step
        distant[ids[visible & ~nearby]] = True
        supported = visible & nearby
        ids = ids[supported]
        delta = np.clip(separation[supported], -1.2 * step, 1.2 * step)
        weight = facing[supported] ** 3
        offset[ids] += (delta * weight)[:, None] * direction
        confidence_sum[ids] += weight
    return offset / np.maximum(confidence_sum, 1e-12)[:, None], confidence_sum > 0, distant


def gate_failures(previous, candidate, focus, *, minimum_gain=.015, neighbor_margin=.12):
    """Report which measured features block a proposed local correction."""
    if previous.keys() != candidate.keys() or focus not in previous:
        return {'witness': 'Anatomical regions changed'}
    if any(previous[key]['score'] is None or candidate[key]['score'] is None for key in previous):
        return {'witness': 'A measured region has insufficient coverage'}
    failures = {}
    for label, old in previous.items():
        new = candidate[label]
        if new['coverage'] < old['coverage'] - .005:
            failures[label] = 'lost scan ray coverage'
        elif label != focus and (new['score'] > old['score'] + neighbor_margin
                                 or new['depth_p95_mm'] > old['depth_p95_mm'] + .30):
            failures[label] = 'adjacent detail regressed'
    if focus not in failures and candidate[focus]['score'] > previous[focus]['score'] - minimum_gain:
        failures[focus] = 'no measurable improvement'
    return failures


def accept(previous, candidate, focus, *, minimum_gain=.015, neighbor_margin=.12):
    """Require a measured regional gain, stable neighbors, and retained ray coverage."""
    return not gate_failures(previous, candidate, focus, minimum_gain=minimum_gain,
                             neighbor_margin=neighbor_margin)


def regional_priority(measurements, excluded=()):
    """Visit the least faithful supported relief first, with stable tie breaks."""
    return sorted((label for label, region in measurements.items()
                   if label not in excluded and region['score'] is not None),
                  key=lambda label: (-measurements[label]['relief_rms_mm'],
                                     -measurements[label]['depth_p95_mm'], label))
