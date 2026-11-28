"""Source-driven radial collar registration and regional surface measurements."""
import numpy as np

from .head_volume_fit import fit_surface_patch
from .surface_contacts import ContactStepGuard


def attach_head(points, triangles, head_boundary, body_boundary, split, families):
    """Bridge a small native ring mismatch without changing head placement."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.csgraph import dijkstra
    from scipy.sparse.linalg import spsolve

    displacement = points[body_boundary + split] - points[head_boundary]
    gap = float(np.linalg.norm(displacement, axis=1).max())
    if gap < 1e-8:
        return points.copy(), gap
    if gap > .025:
        raise ValueError('The head and body boundaries are more than 25 mm apart in the face frame. Align both scans first')
    _, local, counts = np.unique(families[:split], return_inverse=True, return_counts=True)
    head = points[:split]
    positions = np.column_stack([np.bincount(local, weights=axis) / counts for axis in head.T])
    seam, first = np.unique(local[head_boundary], return_index=True)
    faces = local[triangles[np.all(triangles < split, axis=1)]]
    edges = np.unique(np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]],
                                              faces[:, [2, 0]])), axis=1), axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    left, right = edges.T
    rows, columns = np.r_[left, right], np.r_[right, left]
    lengths = np.maximum(np.linalg.norm(positions[left] - positions[right], axis=1), 1e-6)
    graph = coo_matrix((np.tile(lengths, 2), (rows, columns)), shape=(len(positions),) * 2).tocsr()
    distance = dijkstra(graph, indices=seam, min_only=True, limit=.077, directed=False)
    free = (distance < .073) & (positions[:, 2] < -.123)
    free[seam] = False
    adjacency = coo_matrix((1. / np.tile(lengths, 2), (rows, columns)), shape=graph.shape).tocsr()
    laplacian = diags(np.asarray(adjacency.sum(1)).ravel()) - adjacency
    delta = np.zeros_like(positions)
    delta[seam] = displacement[first]
    if free.any():
        delta[free] = spsolve(laplacian[free][:, free], -(laplacian[free][:, ~free] @ delta[~free]))
    q = points.copy()
    q[:split] = head + delta[local]
    for identifier, index in zip(seam, first):
        q[np.flatnonzero(local == identifier)] = points[body_boundary[index] + split]
    return q, gap


def ramp(x, low, high):
    t = np.clip((x - low) / (high - low), 0., 1.)
    return t * t * (3. - 2. * t)


def section_radii(points, triangles, center, heights, directions):
    """Return the first outward intersection of each horizontal section ray."""
    corners = points[triangles]
    low, high = corners[:, :, 2].min(1), corners[:, :, 2].max(1)
    centers = np.broadcast_to(center, (len(directions), 2))
    result = np.full((len(heights), len(directions)), np.nan)
    for row, height in enumerate(heights):
        sides = corners[(low <= height) & (high > height)]
        a, b = sides, np.roll(sides, -1, axis=1)
        crosses = (a[:, :, 2] <= height) != (b[:, :, 2] <= height)
        ids = np.flatnonzero(crosses.sum(1) == 2)
        if not len(ids):
            continue
        start, stop = a[ids][crosses[ids]], b[ids][crosses[ids]]
        amount = (height - start[:, 2]) / (stop[:, 2] - start[:, 2])
        cuts = (start[:, :2] + amount[:, None] * (stop[:, :2] - start[:, :2])).reshape(-1, 2, 2)
        origin = cuts[None, :, 0] - centers[:, None, :]
        segment = cuts[:, 1] - cuts[:, 0]
        cross = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
        divisor = cross(directions[:, None], segment[None])
        good = abs(divisor) > 1e-11
        divisor = np.where(good, divisor, 1.)
        rays = cross(origin, segment[None]) / divisor
        edges = cross(origin, directions[:, None]) / divisor
        distance = np.min(np.where(good & (rays > 1e-5) & (edges >= 0.) & (edges <= 1.),
                                   rays, np.inf), axis=1)
        result[row] = np.where(np.isfinite(distance), distance, np.nan)
    return result


def radial_neck_target(points, skin, scan, scan_faces, weld, *, progress=None):
    """Recover the neck profile below the source jaw without matching the chin."""
    from scipy.ndimage import map_coordinates, gaussian_filter

    angles = np.arange(96) * (2 * np.pi / 96)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    heights = np.linspace(-.210, -.103, 55)
    slab = scan[(abs(scan[:, 0]) < .095) & (abs(scan[:, 2] + .147) < .008)]
    if len(slab) < 20:
        raise ValueError('The aligned full-body scan has no measurable upper neck section')
    center = np.quantile(slab[:, :2], (.12, .88), axis=0).mean(0)
    source = section_radii(scan, scan_faces, center, heights, directions)
    native = section_radii(points, skin, center, heights, directions)
    anterior = directions[:, 1] > .68  # local depth increases towards the front
    usable_rows = (np.isfinite(source).mean(1) >= .97) & (np.isfinite(native).mean(1) >= .97)
    rows_with_front = np.isfinite(source[:, anterior]).all(1)
    jumps = np.zeros(len(heights) - 1)
    front_rows = rows_with_front[:-1] & rows_with_front[1:]
    jumps[front_rows] = np.median(np.diff(source[:, anterior], axis=0)[front_rows], axis=1)
    changes = np.flatnonzero((jumps > .007) & (heights[1:] > -.155) & usable_rows[:-1])
    top = min(float(heights[changes[0] if len(changes) else -1]), -.115)
    safe_rows = usable_rows & (heights < top)
    if np.count_nonzero(safe_rows) < 10:
        raise ValueError('The scan and native mesh do not share enough closed collar sections')
    valid = safe_rows[:, None] & np.isfinite(source) & np.isfinite(native)
    planned_delta = np.where(valid, np.clip(source - native, -.022, .022), 0.)
    mass = gaussian_filter(valid.astype(float), (1.3, 1.6), mode=('nearest', 'wrap'))
    delta = gaussian_filter(planned_delta, (1.3, 1.6), mode=('nearest', 'wrap')) / np.maximum(mass, 1e-8)
    delta = np.column_stack((delta, delta[:, :1]))
    xy = points[:, :2] - center
    distance = np.linalg.norm(xy, axis=1)
    phase = np.mod(np.arctan2(xy[:, 1], xy[:, 0]), 2 * np.pi) * (96. / (2 * np.pi))
    row = (points[:, 2] - heights[0]) / (heights[1] - heights[0])
    uv = np.vstack((row, phase))
    witnessed = np.column_stack((np.nan_to_num(native), np.nan_to_num(native[:, :1])))
    baseline = map_coordinates(witnessed, uv, order=1, mode='nearest')
    visible = 1. - ramp(abs(distance - baseline), .002, .011)
    authority = ramp(points[:, 2], -.200, -.173) * (1. - ramp(points[:, 2], top - .015, top - .003))
    authority *= visible * (1. - ramp(abs(points[:, 0]), .071, .107))
    families = np.ones(int(weld.max()) + 1)
    np.minimum.at(families, weld, authority)
    authority = families[weld]
    change = map_coordinates(delta, uv, order=1, mode='nearest')
    motion = np.column_stack((xy / np.maximum(distance[:, None], 1e-8) * (authority * change)[:, None],
                              np.zeros(len(points))))
    count = np.bincount(weld)
    motion = np.column_stack([np.bincount(weld, weights=axis) / count for axis in motion.T])[weld]
    if progress:
        progress({'collar_rows': int(safe_rows.sum()), 'cut_below_eyes_mm': -1000 * top})
    return motion, authority


def _frontal_sections(points, faces, lateral, heights):
    origins = np.column_stack((lateral, np.full(len(lateral), -.125)))
    directions = np.broadcast_to((0., 1.), origins.shape)
    return section_radii(points, faces, origins, heights, directions).T - .125


def submental_profiles(points, skin, scan, scan_faces):
    """Measure the under-chin turn independently at each lateral position."""
    from scipy.ndimage import median_filter

    lateral = np.arange(-.060, .0601, .002)
    heights = np.arange(-.181, -.076, .001)
    native = _frontal_sections(points, skin, lateral, heights)
    source = _frontal_sections(scan, scan_faces, lateral, heights)
    limits = (heights[:-1] > -.151) & (heights[:-1] < -.079)

    def turn(depth):
        changes = np.diff(depth, axis=1)
        valid = limits[None] & np.isfinite(changes) & (depth[:, 1:] > -.035)
        changes = np.where(valid, changes, -np.inf)
        rows = np.argmax(changes, axis=1)
        supported = changes[np.arange(len(lateral)), rows] > .014
        return rows, supported

    native_turn, native_ok = turn(native)
    scan_turn, scan_ok = turn(source)
    support = native_ok & scan_ok & (abs(native_turn - scan_turn) <= 13)
    if support.sum() < 14:
        raise ValueError('The body scan cannot resolve a shared neck-to-jaw profile')
    for rows in (native_turn, scan_turn):
        rows[:] = median_filter(np.rint(np.interp(lateral, lateral[support], rows[support])).astype(int), size=5)
    return lateral, heights, native, source, native_turn, scan_turn, support


def submental_profile_target(points, skin, scan, scan_faces, weld, *, witness=None):
    """Transport the anterior neck along the observed neck and jaw branches."""
    lateral, heights, actual, observed, native_turn, scan_turn, support = (
        submental_profiles(points, skin, scan, scan_faces) if witness is None else witness)
    changed = np.zeros_like(points)
    influence = np.zeros(len(points))
    x, y, z = points.T
    selected = np.flatnonzero((abs(x) < .060) & (z > -.166) & (z < -.081) & (y > -.105))
    if not len(selected):
        raise ValueError('The fitted native head has no anterior neck to refine')
    phase = np.interp(x[selected], lateral, np.arange(len(lateral)))
    lower = np.minimum(phase.astype(int), len(lateral) - 2)
    part = phase - lower
    output, authority = np.zeros((len(selected), 2)), np.zeros(len(selected))
    for columns, share in ((lower, 1. - part), (lower + 1, part)):
        for column in np.unique(columns):
            ids = np.flatnonzero(columns == column)
            if not support[column]:
                continue
            near, target = int(native_turn[column]), int(scan_turn[column])
            first = np.searchsorted(heights, -.164)
            last = min(near + 9, len(heights) - 1)
            rows = np.arange(first, last + 1)
            measured = actual[column, rows]
            if not np.isfinite(measured).all() or not np.isfinite(observed[column, first:target + 1]).all():
                continue
            old = np.column_stack((measured, heights[rows]))
            new = old.copy()
            neck = rows <= near
            ratio = ramp(heights[rows[neck]], -.160, heights[near])
            target_heights = heights[rows[neck]] + (heights[target] - heights[near]) * ratio
            new[neck, 0] = np.interp(target_heights, heights[first:target + 1], observed[column, first:target + 1])
            new[neck, 1] = target_heights
            # Keep the detailed jaw positions. The connecting segment fills the
            # under-chin sweep without snapping a neck row onto the jaw surface.
            candidates = points[selected[ids], 1:3]
            direction = np.diff(old, axis=0)
            offsets = candidates[:, None] - old[:-1]
            parameter = np.clip(np.einsum('nsi,si->ns', offsets, direction) /
                                np.maximum(np.sum(direction**2, axis=1), 1e-10), 0., 1.)
            projected = old[:-1] + parameter[..., None] * direction
            distance = np.linalg.norm(candidates[:, None] - projected, axis=2)
            first_hit = distance.argmin(1)
            norm = distance[np.arange(len(ids)), first_hit]
            t = parameter[np.arange(len(ids)), first_hit]
            offset = (new - old)
            shift = offset[first_hit] * (1. - t[:, None]) + offset[first_hit + 1] * t[:, None]
            weight = (1. - ramp(norm, .002, .013)) * share[ids]
            output[ids] += shift * weight[:, None]
            authority[ids] += weight
    feather = (1. - ramp(abs(x[selected]), .043, .060)) * ramp(z[selected], -.162, -.147)
    changed[selected, 1:] = output * feather[:, None]
    influence[selected] = authority * feather
    count = np.bincount(weld)
    changed = np.column_stack([np.bincount(weld, weights=axis) / count for axis in changed.T])[weld]
    return changed, influence, int(support.sum())


def measure_submental_profile(points, skin, scan, scan_faces, *, witness=None):
    """Score sagittal throat samples below the scan's detected chin turn."""
    lateral, heights, actual, observed, _, turns, support = (
        submental_profiles(points, skin, scan, scan_faces) if witness is None else witness)
    if witness is not None:
        actual = _frontal_sections(points, skin, lateral, heights)
    distance = heights[turns, None] - heights[None]
    relevant = (support[:, None] & (abs(lateral[:, None]) < .046)
                & (distance >= .003) & (distance <= .029))
    finite = relevant & np.isfinite(actual) & np.isfinite(observed)
    residual = np.abs(actual[finite] - observed[finite])
    if not len(residual):
        raise ValueError('No comparable under-chin surface in the measured profile')
    return dict(rms_mm=float(np.sqrt(np.mean(residual ** 2)) * 1000),
                p95_mm=float(np.quantile(residual, .95) * 1000),
                maximum_mm=float(residual.max() * 1000), coverage=float(finite.sum() / relevant.sum()))


def refine_submental_profile(points, triangles, scan, scan_faces, weld, exterior, *,
                             split, head_seam, tolerance, progress=None):
    """Correct the throat profile and reject endpoints that introduce ridges."""
    from .head_volume_fit import fair_transition, surface_normals
    from .surface_contacts import crossings
    from .surface_fairing import fair

    skin = triangles[exterior[triangles].all(1)]
    witness = submental_profiles(points, skin, scan, scan_faces)
    motion, _, columns = submental_profile_target(points, skin, scan, scan_faces, weld, witness=witness)
    before = measure_submental_profile(points, skin, scan, scan_faces, witness=witness)
    report = dict(before=before, source_profiles=columns, trials=[], accepted=False)
    if before['p95_mm'] < 1.5:
        return points, report
    x, y, z = points.T
    frozen = ((z > -.088) | (z < -.154) | (abs(x) > .078) | ~exterior
              | ((z > -.108) & (y > .011)))
    frozen[split:] = True
    frozen[head_seam] = True
    frozen = np.isin(weld, np.unique(weld[frozen]))
    strength = (ramp(z, -.153, -.137) * (1. - ramp(z, -.102, -.086))
                * (1. - ramp(abs(x), .049, .075)) * (1. - ramp(y, -.010, .016)))
    strength[frozen] = 0.
    wide = ((z > -.162) & (z < -.089) & (abs(x) < .091) & (y > -.111)
            & exterior & ~((z > -.107) & (y > .014)))
    wide[split:] = False
    wide[head_seam] = False
    wide = ~np.isin(weld, np.unique(weld[~wide]))
    confidence = .40 + 1.8 * (1. - ramp(abs(x), .027, .053)) * (1. - ramp(z, -.120, -.107))
    region = ((abs(x) < .080) & (z > -.157) & (z < -.101)
              & (y > -.112) & (y < .014) & exterior)
    rings = np.unique(np.sort(np.concatenate((skin[:, [0, 1]], skin[:, [1, 2]], skin[:, [2, 0]])), axis=1),
                      axis=0)
    stations = rings[region[rings].all(1)]
    if not len(stations):
        return points, report

    def angular_roughness(q):
        _, normals = surface_normals(q, skin)
        change = np.linalg.norm(normals[stations[:, 0]] - normals[stations[:, 1]], axis=1)
        return float(np.quantile(change, .95))

    report['edge_normal_p95_before'] = angular_roughness(points)
    movable = (np.linalg.norm(motion, axis=1) > 1e-9) & exterior
    guard = ContactStepGuard(points, skin, weld=weld, movable=movable, tolerance=tolerance)
    active = np.any((wide | ((movable | (strength > 0.)) & ~frozen))[skin], axis=1)
    allowed = crossings(points, skin, weld, pairs=True, tolerance=tolerance, active_faces=active)
    best = None
    for gain in (1., .75):
        proposed = points.copy()
        for step in range(1, 5):
            proposed = guard(proposed, points + motion * (gain * step / 4.))
        proposed[frozen] = points[frozen]
        smoothed = proposed.copy()
        for _ in range(4):
            smoothed = fair_transition(smoothed, triangles, weld, strength, maximum=.0037, iterations=30)
        smoothed[frozen] = points[frozen]
        for amount in (28., 65.):
            seed = np.where(wide[:, None], smoothed, points)
            q, _ = fair(points, triangles, seed, confidence, ~wide, amount, edge_length_weighted=True)
            q[~wide] = points[~wide]
            motion_from_input = q - points
            retention = np.ones(int(weld.max()) + 1)
            for step in range(10):
                q = points + motion_from_input * retention[weld, None]
                introduced = crossings(q, skin, weld, pairs=True, tolerance=tolerance, active_faces=active) - allowed
                if not introduced:
                    break
                blocked = np.unique(weld[skin[np.asarray(sorted(introduced), dtype=int)]])
                if step >= 5:
                    neighborhood = skin[np.any(np.isin(weld[skin], blocked), axis=1)]
                    blocked = np.union1d(blocked, weld[neighborhood])
                retention[blocked] *= .32 if step < 5 else 0.
            stats = measure_submental_profile(q, skin, scan, scan_faces, witness=witness)
            roughness = angular_roughness(q)
            report['trials'].append(dict(gain=gain, smoothing=amount, edge_normal_p95=roughness,
                                         new_crossings=len(introduced), **stats))
            if (introduced or stats['coverage'] < before['coverage'] - .002
                    or stats['rms_mm'] > before['rms_mm'] * .85 or stats['p95_mm'] >= before['p95_mm']
                    or roughness > report['edge_normal_p95_before']):
                continue
            rank = stats['rms_mm'] + roughness * 24
            if best is None or rank < best[0]:
                best = rank, q, stats, gain, roughness
    if best is None:
        return points, report
    _, proposed, stats, gain, roughness = best
    report.update(accepted=True, after=stats, gain=gain, edge_normal_p95_after=roughness)
    if progress:
        progress({'under_chin_before_mm': before['rms_mm'], 'under_chin_after_mm': stats['rms_mm']})
    return proposed, report


def measure_regions(points, skin, source, source_faces, regions, samples, *, scale):
    import igl

    scan = igl.AABB()
    scan.init(source, source_faces)
    candidate = igl.AABB()
    candidate.init(points, skin)
    result = {}

    def stats(distance):
        if not len(distance):
            return None
        mm = np.sqrt(distance) * scale * 1000
        return {'rms_mm': float(np.sqrt(np.mean(mm**2))), 'p95_mm': float(np.quantile(mm, .95)),
                'samples': len(mm)}

    for name, mask in regions.items():
        if not mask.any():
            continue
        reverse = stats(candidate.squared_distance(points, skin, samples[name])[0]) if len(samples[name]) else None
        result[name] = dict(fit_to_scan=stats(scan.squared_distance(source, source_faces, points[mask])[0]),
                            scan_to_fit=reverse)
    return result


def audit_body(data, points):
    """Report fit-to-scan residuals by native skinning region."""
    import igl

    body = points[int(data['split']):]
    source, triangles = data['source'], data['source_faces']
    scan = igl.AABB()
    scan.init(source, triangles)
    d2 = scan.squared_distance(source, triangles, body)[0]
    mm = np.sqrt(d2) * float(data['scale']) * 1000
    report = {}
    for name in np.unique(data['body_labels']):
        errors = mm[data['body_labels'] == name]
        if len(errors) >= 20:
            report[name] = dict(samples=len(errors), median_mm=float(np.median(errors)),
                                p95_mm=float(np.quantile(errors, .95)),
                                over_3mm_fraction=float(np.mean(errors > 3.)))
    return dict(sorted(report.items(), key=lambda item: (-item[1]['p95_mm'], item[0])))


def solve(data, *, progress=None):
    """Fit across the welded collar and evaluate fixed regions before choosing an endpoint."""
    original = data['points']
    tri, weld, exterior = data['triangles'], data['weld'], data['exterior']
    source, source_tri = data['source'], data['source_faces']
    skin = tri[exterior[tri].all(1)]
    split = int(data['split'])
    p, initial_gap = attach_head(original, tri, data['head_seam'], data['body_seam'], split, weld)
    x, y, z = p.T
    body = np.arange(len(p)) >= split
    frame_scale = float(data['scale'])
    radial_issue = ''
    try:
        motion, radial = radial_neck_target(p, skin, source, source_tri, weld, progress=progress)
    except ValueError as exc:
        motion, radial = np.zeros_like(p), np.zeros(len(p))
        radial_issue = str(exc)
    upper = ramp(z, -.382 + .078 * ramp(y, -.110, -.012), -.284 + .057 * ramp(y, -.110, -.012))
    shoulder = upper * (1. - ramp(abs(x), .218, .330)) * (1. - ramp(z, -.143, -.121))
    shoulder *= exterior
    shoulder[~body] *= 1. - ramp(y[~body], .077, .113) * ramp(z[~body], -.160, -.130)
    families = np.ones(int(weld.max()) + 1)
    np.minimum.at(families, weld, shoulder)
    mobility = families[weld]
    selected_scan = source[source_tri].mean(1)
    a, b, c = selected_scan.T
    crop = (abs(a) < .351) & (c > -.411) & (c < -.106)
    if int(crop.sum()) < 100:
        raise ValueError('The full-body reference does not cover the neck and shoulders')
    fit = source_tri[crop]

    def region_masks(a, b, c):
        return {
            'neck': (abs(a) < .084) & (c > -.195) & (c < -.122),
            'traps': (abs(a) > .048) & (abs(a) < .187) & (b < -.103) & (c > -.290) & (c < -.158),
            'upper shoulders': (abs(a) > .150) & (abs(a) < .296) & (c > -.348) & (c < -.184),
        }

    regions = {k: mask & exterior for k, mask in region_masks(x, y, z).items()}
    masks = region_masks(a, b, c)
    samples = {}
    for k, mask in masks.items():
        selection = selected_scan[mask]
        _, indices = np.unique(np.floor(selection / .003).astype(int), axis=0, return_index=True)
        samples[k] = selection[indices]

    def measure(q):
        return measure_regions(q, skin, source, source_tri, regions, samples, scale=frame_scale)

    before = measure(original)
    movable = (np.maximum(radial, mobility) > .001) & exterior
    tolerance = float(np.linalg.norm(np.ptp(p[:split], axis=0)) * 1e-6)
    guard = ContactStepGuard(p, skin, weld=weld, movable=movable, tolerance=tolerance)
    candidate, history = fit_surface_patch(p, tri, source, fit, exterior, mobility, weld,
                                           radii=(.024, .016, .011), smoothness=1.8,
                                           guard=guard, progress=progress)
    options = [('surface', candidate)]
    if initial_gap > 1e-8:
        options.append(('attachment', p))
    if radial.any():
        for gain in (.75, .38):
            options.append(('radial %.2f' % gain, guard(p, p + motion * gain)))
            options.append(('combined %.2f' % gain, guard(candidate, candidate + motion * gain)))
    accepted = None
    trials = []
    for label, q in options:
        metrics = measure(q)
        trials.append({'method': label, 'regions': metrics})
        differences = [metrics[k][direction]['rms_mm'] - before[k][direction]['rms_mm']
                       for k in before for direction in before[k]
                       if metrics[k][direction] is not None and before[k][direction] is not None]
        allowance = .35 if initial_gap > 1e-8 else .12
        if not differences or max(differences) > allowance or sum(differences) >= (-.045 if initial_gap < 1e-8 else .15):
            continue
        rank = sum(differences)
        if accepted is None or rank < accepted[0]:
            accepted = rank, label, q, metrics
    result = {'before': before, 'trials': trials, 'solver': history, 'accepted': accepted is not None,
              'initial_seam_gap_mm': initial_gap * frame_scale * 1000}
    if radial_issue:
        result['section_fit_unavailable'] = radial_issue
    if accepted is None:
        return original.copy(), result
    _, label, q, metrics = accepted
    result.update(method=label, after=metrics,
                  maximum_shift_mm=float(np.linalg.norm(q-original, axis=1).max()*frame_scale*1000))
    return q, result

def refine_collar_surface(data, *, progress=None):
    """Fit the joined collar to scan positions and smooth its cross-seam curvature."""
    import igl
    from scipy.ndimage import gaussian_filter, map_coordinates
    from .head_volume_fit import surface_normals
    from .surface_contacts import crossings
    from .surface_fairing import fair

    p, faces, weld, exterior = (data[k] for k in ('points', 'triangles', 'weld', 'exterior'))
    source, sf = data['source'], data['source_faces']
    hi, bi, split = data['head_seam'], data['body_seam'], int(data['split'])
    skin = faces[exterior[faces].all(1)]
    head_skin = skin[(skin < split).all(1)]
    body_skin = skin[(skin >= split).all(1)]
    seam = (hi, bi + split)
    x, y, z = p.T
    # Front chin, ears and face are held by the higher-detail head reference.
    # Posterior neck and clavicles remain under the full-body scan's authority.
    posterior = (1 - ramp(y, -.115, -.067)) * (1 - ramp(z, -.096, .090))
    underjaw = (ramp(y, -.141, -.081) * (1 - ramp(y, .010, .036))
                * (1 - ramp(z, -.096, -.079)) * (1 - ramp(abs(x), .059, .087)))
    rear = ramp(z, -.393, -.249) * (1 - ramp(abs(x), .190, .297)) * posterior
    front = ramp(z, -.233, -.162) * underjaw
    mobility = np.maximum(rear, front) * exterior
    authority = np.ones(int(weld.max()) + 1)
    np.minimum.at(authority, weld, mobility)
    mobility = authority[weld]
    active = mobility > .005
    if active.sum() < 50:
        raise ValueError('The native collar lacks enough supported neck and jaw vertices')

    crop = source[sf].mean(1)
    sf = sf[(abs(crop[:, 0]) < .32) & (crop[:, 2] > -.44) & (crop[:, 2] < .105)]
    if len(sf) < 100:
        raise ValueError('The full-body scan lacks an observed collar')
    scan = igl.AABB()
    scan.init(source, sf)
    normals_scan, _ = surface_normals(source, sf)
    indices = np.flatnonzero(active)
    rear_watch = (rear > .60) & (y < -.115) & (z < -.065)
    jaw_watch = (front > .62) & (z > -.146) & (y > -.077)
    rear_seam = p[hi, 1] < -.101
    if rear_watch.sum() < 20 or jaw_watch.sum() < 20 or not rear_seam.any():
        raise ValueError('The aligned references do not resolve the traps and under-jaw transition')

    # Cross sections provide a single posterior sheet through the neck and
    # traps. An unconstrained nearest point can change height and move a ridge.
    sections = np.linspace(-.162, .162, 109)
    heights = np.linspace(-.330, .095, 171)
    origins = np.column_stack((sections, np.full(len(sections), -.45)))
    rays = np.broadcast_to((0., 1.), origins.shape)
    actual = section_radii(p, skin, origins, heights, rays)
    observed = section_radii(source, sf, origins, heights, rays)
    support = np.isfinite(actual) & np.isfinite(observed)
    mass = gaussian_filter(support.astype(float), (2.2, 1.7))
    depth = gaussian_filter(np.where(support, observed, 0.), (2.2, 1.7)) / np.maximum(mass, 1e-9)
    u = (z[indices] - heights[0]) / (heights[1] - heights[0])
    v = (x[indices] - sections[0]) / (sections[1] - sections[0])
    sample = lambda image: map_coordinates(image, (u, v), order=1, mode='nearest')
    surface_gap = abs(sample(np.where(support, actual, 0.)) - (y[indices] + .45))
    observed_rear = ((1 - ramp(surface_gap, .006, .034)) * ramp(sample(mass), .6, .96)
                     * (1 - ramp(abs(x[indices]), .116, .158))
                     * (1 - ramp(y[indices], -.126, -.080)) * ramp(z[indices], -.324, -.280))
    rear_goal = p[indices].copy()
    rear_goal[:, 1] += np.clip(sample(depth) - (y[indices] + .45), -.036, .036)

    # The sagittal sweep above resolves depth at the spine. Transverse rays
    # measure the sides of the neck, where a closest point can jump to the jaw.
    slab = source[(abs(source[:, 0]) < .11) & (abs(source[:, 2] + .150) < .009)]
    if len(slab) < 20:
        raise ValueError('The body scan lacks a transverse neck section')
    axis = np.quantile(slab[:, :2], (.12, .88), axis=0).mean(0)
    theta = np.linspace(-np.pi, np.pi, 129)
    direction = np.column_stack((np.cos(theta), np.sin(theta)))
    rows = np.linspace(-.255, -.027, 108)
    old_radius = section_radii(p, skin, axis, rows, direction)
    new_radius = section_radii(source, sf, axis, rows, direction)
    witnessed = np.isfinite(old_radius) & np.isfinite(new_radius)
    density = gaussian_filter(witnessed.astype(float), (1.45, 1.2), mode=('nearest', 'wrap'))
    radii = gaussian_filter(np.where(witnessed, new_radius, 0.), (1.45, 1.2), mode=('nearest', 'wrap'))
    radii /= np.maximum(density, 1e-9)
    xy = p[indices, :2] - axis
    radius = np.linalg.norm(xy, axis=1)
    heading = np.arctan2(xy[:, 1], xy[:, 0])
    position = ((z[indices] - rows[0]) / (rows[1] - rows[0]),
                (heading - theta[0]) / (theta[1] - theta[0]))
    read = lambda grid: map_coordinates(grid, position, order=1, mode='nearest')
    agreement = abs(read(np.where(witnessed, old_radius, 0.)) - radius)
    side_support = (ramp(read(density), .6, .95) * (1 - ramp(agreement, .003, .016))
                    * ramp(abs(np.cos(heading)), .34, .81)
                    * (1 - ramp(y[indices], -.091, -.060))
                    * ramp(z[indices], -.247, -.202) * (1 - ramp(z[indices], -.086, -.043)))
    side_goal = p[indices].copy()
    side_goal[:, :2] += (xy / np.maximum(radius[:, None], 1e-9)
                         * np.clip(read(radii) - radius, -.025, .025)[:, None])

    watched = rear_watch | jaw_watch
    mm = float(data['scale']) * 1000

    def measure(q):
        squared = scan.squared_distance(source, sf, q[watched])[0]
        a, b = [surface_normals(q, f)[1][i] for f, i in zip((head_skin, body_skin), seam)]
        angle = np.rad2deg(np.arccos(np.clip(np.sum(a*b, axis=1), -1, 1)))
        return dict(traps_rms_mm=float(np.sqrt(squared[rear_watch[watched]].mean()) * mm),
                    underjaw_rms_mm=float(np.sqrt(squared[jaw_watch[watched]].mean()) * mm),
                    seam_p95_deg=float(np.quantile(angle[rear_seam], .95)),
                    seam_median_deg=float(np.median(angle[rear_seam])))

    tolerance = float(np.linalg.norm(np.ptp(p[:split], axis=0)) * 1e-6)
    active_faces = active[skin].any(1)
    allowed = crossings(p, skin, weld, pairs=True, tolerance=tolerance, active_faces=active_faces)
    before = measure(p)
    result = dict(accepted=False, before=before, trials=[])
    weights = .32 + mobility * 1.8
    _, native_normal = surface_normals(p, skin)
    count = np.bincount(weld)
    best = None
    for smoothing in (6., 18., 45.):
        q = p.copy()
        for _ in range(4):
            distance, ids, nearest = scan.squared_distance(source, sf, q[indices])
            cosine = np.sum(native_normal[indices] * normals_scan[ids], axis=1)
            # Reject the far/opposite sheet. Keep partially matched stations
            # mobile so nearby scan evidence can regularize the entire collar.
            confidence = ramp(cosine, -.20, .62) * (1 - ramp(np.sqrt(distance), .022, .055))
            step = (nearest - q[indices]) * confidence[:, None]
            goal = p.copy()
            fallback = q[indices] + step * .86
            fallback += (side_goal - fallback) * side_support[:, None]
            goal[indices] = fallback + (rear_goal - fallback) * observed_rear[:, None]
            target, _ = fair(p, skin, goal, weights, ~active, smoothing,
                             reference=p, retention=.065, edge_length_weighted=True)
            q = p + (target - p) * mobility[:, None]
            q[indices, 1] += ((rear_goal[:, 1] - q[indices, 1])
                              * observed_rear * mobility[indices] * .85)
            # Apply the depth correction to all copies of a physical vertex.
            joined_depth = np.bincount(weld, weights=q[:, 1] - p[:, 1]) / count
            q[:, 1] = p[:, 1] + joined_depth[weld]
        delta = q - p
        retention = np.ones(len(authority))
        for attempt in range(10):
            q = p + delta * retention[weld, None]
            added = crossings(q, skin, weld, pairs=True, tolerance=tolerance, active_faces=active_faces) - allowed
            if not added:
                break
            blocked = np.unique(weld[skin[np.array(sorted(added), dtype=int)]])
            if attempt >= 5:
                neighborhood = skin[np.isin(weld[skin], blocked).any(1)]
                blocked = np.union1d(blocked, weld[neighborhood])
            retention[blocked] *= .4 if attempt < 5 else 0.
        row = dict(smoothing=smoothing, new_crossings=len(added), **measure(q))
        result['trials'].append(row)
        if progress:
            progress(row)
        if (added or row['traps_rms_mm'] > .90 * before['traps_rms_mm']
                or row['underjaw_rms_mm'] > .95 * before['underjaw_rms_mm']
                or row['seam_p95_deg'] > before['seam_p95_deg'] + .5):
            continue
        rank = row['traps_rms_mm'] + row['underjaw_rms_mm'] + .22 * row['seam_p95_deg']
        if best is None or rank < best[0]:
            best = rank, q, row
    if best is not None:
        _, q, row = best
        result.update(accepted=True, after=row)
        return q, result
    return p.copy(), result
