"""Fit a small wrist- or ankle-anchored pose model to a complete body scan."""
import numpy as np

from .collar_fit_core import ramp
from .surface_contacts import ContactStepGuard


def _sample(points, spacing):
    _, indices = np.unique(np.floor(points / spacing).astype(int), axis=0, return_index=True)
    return points[indices]


def solve(data, *, part='hand', progress=None):
    import igl
    from scipy.optimize import minimize
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation

    reference = data['points']
    points = reference.copy()
    split = int(data['split'])
    triangles, weld = data['triangles'], data['weld']
    outer = triangles[data['exterior'][triangles].all(1)]
    source, source_faces = data['source'], data['source_faces']
    centroids = source[source_faces].mean(1)
    is_hand = part == 'hand'
    report = {}
    for column, side in enumerate(('left', 'right')):
        distal, attachment, limb = data['extremity_weights'][column].T
        joint = (attachment > .12) & (limb > .12)
        if joint.sum() < 12 or np.count_nonzero(limb > .65) < 12:
            report[side] = {'accepted': False, 'reason': 'Missing native attachment groups'}
            continue
        body = points[split:]
        pivot = body[joint].mean(0)
        axis = pivot - body[limb > .65].mean(0)
        axis /= max(np.linalg.norm(axis), 1e-10)
        local = body - pivot
        t = local @ axis
        source_local = centroids - pivot
        axial = source_local @ axis
        radial = np.linalg.norm(source_local - axial[:, None] * axis, axis=1)
        if is_hand:
            region = ((axial > .014) & (axial < .230) & (radial < .134)
                      & (centroids[:, 0] * np.sign(pivot[0]) > max(.18, abs(pivot[0]) - .074)))
        else:
            region = ((abs(source_local[:, 0]) < .100) & (source_local[:, 2] < -.012)
                      & (centroids[:, 0] * np.sign(pivot[0]) > .025)
                      & (np.linalg.norm(source_local, axis=1) < .265))
        scan_faces = source_faces[region]
        palm_points = _sample(centroids[region], .004)
        if len(palm_points) < 100:
            report[side] = {'accepted': False, 'reason': 'Missing isolated source surface'}
            continue
        scan = igl.AABB()
        scan.init(source, scan_faces)
        reverse_sample = _sample(palm_points, .005)
        strength = ramp(distal, .40, .91) * ramp(t, .009, .042)
        weighted = np.r_[np.zeros(split), strength]
        family = np.ones(int(weld.max()) + 1)
        np.minimum.at(family, weld, weighted)
        weighted = family[weld]
        strong = (distal > .67) & (t > .021)
        ids = np.flatnonzero(strong) + split
        _, selected = np.unique(np.floor(points[ids] / .004).astype(int), axis=0, return_index=True)
        samples = ids[selected]
        visible_faces = triangles[(triangles >= split).all(1) &
                                  np.r_[np.zeros(split, dtype=bool), strong][triangles].all(1)]
        if len(samples) < 30 or len(visible_faces) < 32:
            report[side] = {'accepted': False, 'reason': 'The native extremity has insufficient movable skin'}
            continue

        def moved(parameters, subset):
            change = Rotation.from_rotvec(parameters[:3]).apply(points[subset] - pivot) * np.exp(parameters[3])
            displacement = change + pivot - points[subset]
            return points[subset] + displacement * weighted[subset, None]

        def loss(parameters):
            fit = moved(parameters, samples)
            forward = scan.squared_distance(source, scan_faces, fit)[0]
            reverse = cKDTree(fit).query(reverse_sample)[0] ** 2
            return np.mean(np.sqrt(forward + 1e-6)) + np.mean(np.sqrt(reverse + 1e-6))

        source_direction = reverse_sample.mean(0) - pivot
        fit_direction = points[samples].mean(0) - pivot
        guess = Rotation.align_vectors(source_direction[None], fit_direction[None])[0].as_rotvec()
        angle_limit = .86 if is_hand else .40
        bounds = [(-angle_limit, angle_limit)] * 3 + [(-.13, .13)]
        starts = [np.zeros(4), np.r_[np.clip(guess, -.99 * angle_limit, .99 * angle_limit), 0.]]
        fits = [minimize(loss, start, method='Powell', bounds=bounds,
                         options={'maxfev': 135, 'xtol': .003, 'ftol': .002}) for start in starts]
        parameters = min(fits, key=lambda item: item.fun).x
        proposed = moved(parameters, np.arange(len(points)))
        mobility = weighted > 1e-6
        guard = ContactStepGuard(points, outer, weld=weld, movable=mobility)

        def measure(q):
            tree = igl.AABB()
            tree.init(q, visible_faces)
            forward = np.sqrt(scan.squared_distance(source, scan_faces, q[ids])[0])
            reverse = np.sqrt(tree.squared_distance(q, visible_faces, reverse_sample)[0])
            factor = float(data['scale']) * 1000
            return {'fit_to_scan_rms_mm': float(np.sqrt(np.mean(forward**2)) * factor),
                    'scan_to_fit_rms_mm': float(np.sqrt(np.mean(reverse**2)) * factor),
                    'fit_to_scan_p95_mm': float(np.quantile(forward, .95) * factor)}

        before = measure(points)
        base = before['fit_to_scan_rms_mm'] + before['scan_to_fit_rms_mm']
        options = []
        for gain in (1., .72, .48):
            q = guard(points, points + (proposed - points) * gain)
            if not is_hand:
                supported_floor = source[scan_faces, 2].min()
                if q[ids, 2].min() < min(points[ids, 2].min(), supported_floor - .005):
                    continue
            after = measure(q)
            score = after['fit_to_scan_rms_mm'] + after['scan_to_fit_rms_mm']
            if score < base * .965 and all(after[name] <= before[name] + .05 for name in before):
                options.append((score, gain, q, after))
        best = min(options, key=lambda item: item[0]) if options else (base, 0., points, before)
        score, gain, candidate, after = best
        surface_after_pose = False
        if not is_hand:
            from .head_volume_fit import fit_surface_patch

            q, _ = fit_surface_patch(candidate, triangles, source, scan_faces, data['exterior'],
                                     weighted, weld, radii=(.014, .009), smoothness=1.85, guard=guard)
            fitted = measure(q)
            fitted_score = fitted['fit_to_scan_rms_mm'] + fitted['scan_to_fit_rms_mm']
            if (fitted_score < score * .985 and all(fitted[name] <= after[name] + .05 for name in after)
                    and q[ids, 2].min() >= min(points[ids, 2].min(), source[scan_faces, 2].min() - .005)):
                candidate, after, surface_after_pose = q, fitted, True
        if gain == 0. and not surface_after_pose:
            report[side] = {'accepted': False, 'before': before}
            continue
        points = candidate
        report[side] = {'accepted': True, 'before': before, 'after': after, 'gain': gain,
                        'rotation_degrees': float(np.linalg.norm(parameters[:3]) * gain * 180 / np.pi),
                        'surface_refinement': surface_after_pose,
                        'proximal_vertices_held': int(np.count_nonzero((limb > .75) & ~mobility[split:]))}
        if progress:
            progress({side: report[side]})
    return points, {'accepted': any(r['accepted'] for r in report.values()), part + '_pose': report}
