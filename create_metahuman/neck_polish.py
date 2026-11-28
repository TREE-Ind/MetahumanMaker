"""Local scan and expression refinements at the native jaw-to-neck transition."""
import numpy as np
from .collar_fit_core import ramp, section_radii
from .head_volume_fit import surface_normals
from .surface_fairing import fair
from .surface_contacts import crossings


def _verified_step(start, goal, faces, weld, active, tolerance):
    active_faces = active[faces].any(1)
    baseline = crossings(start, faces, weld, pairs=True, tolerance=tolerance, active_faces=active_faces)
    ids = faces[active_faces]
    base = start[ids]
    normals = np.cross(base[:, 1] - base[:, 0], base[:, 2] - base[:, 0])
    confidence = np.ones(int(weld.max()) + 1)
    difference = goal - start
    for attempt in range(11):
        fitted = start + difference * confidence[weld, None]
        geometry = fitted[ids]
        actual = np.cross(geometry[:, 1] - geometry[:, 0], geometry[:, 2] - geometry[:, 0])
        reference_area = np.linalg.norm(normals, axis=1)
        flipped = ((np.sum(normals * actual, axis=1) < 0)
                   | (np.linalg.norm(actual, axis=1) < .18 * reference_area))
        new = crossings(fitted, faces, weld, pairs=True, tolerance=tolerance, active_faces=active_faces) - baseline
        if not flipped.any() and not new:
            return fitted
        blocked = np.union1d(weld[ids[flipped]], weld[faces[np.asarray(sorted(new), dtype=int)]])
        if attempt >= 6:
            blocked = np.union1d(blocked, weld[faces[np.isin(weld[faces], blocked).any(1)]])
        confidence[blocked] *= .43 if attempt < 6 else 0.
    return start.copy()


def _edges(faces, mask):
    edges = np.unique(np.sort(np.concatenate((faces[:, :2], faces[:, 1:], faces[:, ::2])), axis=1), axis=0)
    return edges[mask[edges].all(1)]


def _curvature(points, faces, edges):
    vertex = surface_normals(points, faces)[1]
    return np.rad2deg(np.arccos(np.clip((vertex[edges[:, 0]] * vertex[edges[:, 1]]).sum(1), -1, 1)))


def polish_lateral_neck(data):
    """Use lateral scan sections to smooth the infra-auricular neck."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    p, source, tri, sf, weld = (data[k] for k in ('points', 'source', 'triangles', 'source_faces', 'weld'))
    skin = tri[data['exterior'][tri].all(1)]
    x, y, z = p.T
    taper = (ramp(abs(x), .020, .038) * (1 - ramp(abs(x), .084, .106))
             * ramp(y, -.200, -.169) * (1 - ramp(y, -.090, -.065))
             * ramp(z, -.175, -.135) * (1 - ramp(z, -.084, -.058)))
    behind_ear = (ramp(y, -.181, -.158) * (1 - ramp(y, -.111, -.097))
                  * ramp(z, -.148, -.123) * (1 - ramp(z, -.066, -.043))
                  * ramp(abs(x), .019, .040) * (1 - ramp(abs(x), .080, .097)))
    taper = np.maximum(taper, behind_ear)
    taper[int(data['split']):] = 0.
    taper[data['head_seam']] = 0.
    family = np.ones(int(weld.max()) + 1)
    np.minimum.at(family, weld, taper * data['exterior'])
    taper = family[weld]
    ids = np.flatnonzero(taper > .003)
    witness = _edges(skin, taper > .52)
    if len(ids) < 32 or len(witness) < 24:
        return p.copy(), {'accepted': False}
    depth = np.linspace(-.210, -.063, 88)
    height = np.linspace(-.185, -.037, 96)
    origins = np.column_stack((depth, np.full(len(depth), -.22)))
    rays = np.broadcast_to((0., 1.), origins.shape)
    goal = p.copy()
    valid = np.zeros(len(p), dtype=bool)
    for direction in (-1., 1.):
        native = p[:, (1, 0, 2)].copy()
        reference = source[:, (1, 0, 2)].copy()
        native[:, 1] *= direction
        reference[:, 1] *= direction
        actual = section_radii(native, skin, origins, height, rays)
        observed = section_radii(reference, sf, origins, height, rays)
        shared = np.isfinite(actual) & np.isfinite(observed)
        selected = ids[direction * x[ids] < 0.]
        st = ((z[selected] - height[0])/(height[1] - height[0]), (y[selected] - depth[0])/(depth[1] - depth[0]))
        sample = lambda grid: map_coordinates(grid, st, order=1, mode='nearest')
        density = gaussian_filter(shared.astype(float), (1.65, 1.65))
        mean = gaussian_filter(np.where(shared, observed, 0.), (1.65, 1.65)) / np.maximum(density, 1e-8)
        current = native[selected, 1] + .22
        gap = abs(sample(np.where(shared, actual, 0.)) - current)
        authority = ramp(sample(density), .65, .98) * (1 - ramp(gap, .0025, .012))
        goal[selected, 0] += direction * np.clip(sample(mean) - current, -.013, .013) * authority
        valid[selected] = authority > .8
    count = np.bincount(weld)
    goal[:, 0] = p[:, 0] + (np.bincount(weld, weights=goal[:, 0] - p[:, 0]) / count)[weld]
    observed_slots = valid & (taper > .5)
    if observed_slots.sum() < 24:
        return p.copy(), {'accepted': False}
    def measure(q):
        err = np.sqrt(np.mean((q[observed_slots, 0] - goal[observed_slots, 0])**2))
        return dict(section_rms_mm=float(err * data['scale'] * 1000),
                    turn_p95_deg=float(np.quantile(_curvature(q, skin, witness), .95)))
    before = measure(p)
    report = {'accepted': False, 'before': before, 'trials': []}
    best = p
    score = float('inf')
    tolerance = float(np.linalg.norm(np.ptp(p[:int(data['split'])], axis=0)) * 1e-6)
    for smoothing in (0., 8., 24., 55.):
        if smoothing:
            proposed, _ = fair(p, skin, goal, .35 + valid * (2.5 + 3 * behind_ear), taper <= .003, smoothing,
                               reference=p, retention=.07, edge_length_weighted=True)
        else:
            proposed = goal
        proposed = p + (proposed - p) * taper[:, None]
        q = _verified_step(p, proposed, skin, weld, taper > .003, tolerance)
        row = measure(q)
        report['trials'].append(dict(smoothing=smoothing, **row))
        rank = row['section_rms_mm'] + .22 * row['turn_p95_deg']
        if (row['section_rms_mm'] < before['section_rms_mm']*.92
                and row['turn_p95_deg'] < before['turn_p95_deg']*.98 and rank < score):
            score, best = rank, q
            report.update(accepted=True, after=row)
    return best.copy(), report


def polish_jaw_pose(data, neutral, posed):
    """Spread locally compressed jaw-open motion while preserving lips and chin travel."""
    split = int(data['split'])
    skin = data['triangles']
    skin = skin[(skin < split).all(1) & data['exterior'][skin].all(1)]
    weld = data['weld'][:split]
    x, y, z = neutral.T
    taper = (ramp(y, -.149, -.099) * (1 - ramp(y, -.016, .019))
             * ramp(z, -.173, -.147) * (1 - ramp(z, -.104, -.088))
             * (1 - ramp(abs(x), .053, .083))) * data['exterior'][:split]
    family = np.ones(int(weld.max()) + 1)
    np.minimum.at(family, weld, taper)
    taper = family[weld]
    witness = _edges(skin, taper > .55)
    lengths = np.linalg.norm(neutral[witness[:, 1]] - neutral[witness[:, 0]], axis=1)
    witness, lengths = witness[lengths > .0004], lengths[lengths > .0004]
    if len(witness) < 30:
        return posed.copy(), {'accepted': False}
    def measure(q):
        deformation = np.linalg.norm(q[witness[:, 1]] - q[witness[:, 0]], axis=1) / lengths
        return dict(edge_stretch_p95=float(np.quantile(abs(np.log(np.maximum(deformation, 1e-8))), .95)),
                    turn_p95_deg=float(np.quantile(_curvature(q, skin, witness), .95)))
    before = measure(posed)
    report = {'accepted': False, 'before': before, 'trials': []}
    best = posed
    score = float('inf')
    tolerance = float(np.linalg.norm(np.ptp(neutral, axis=0)) * 1e-6)
    for smoothing in (8., 28., 68.):
        proposed, _ = fair(neutral, skin, posed, .45 + (1 - taper), taper <= .003, smoothing,
                           reference=neutral, retention=.015, preserve_reference_differentials=True,
                           edge_length_weighted=True)
        q = _verified_step(posed, posed+(proposed-posed)*taper[:, None], skin, weld, taper > .003, tolerance)
        row = measure(q)
        report['trials'].append(dict(smoothing=smoothing, **row))
        rank = row['edge_stretch_p95'] + .023 * row['turn_p95_deg']
        if (row['edge_stretch_p95'] < before['edge_stretch_p95']*.94
                and row['turn_p95_deg'] <= before['turn_p95_deg'] and rank < score):
            score, best = rank, q
            report.update(accepted=True, after=row)
    return best.copy(), report



def polish_mandible(data):
    """Recover the chin and mandibular edge from the aligned detailed scan."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    import igl
    from scipy.spatial import cKDTree

    p, t, weld, exterior = (data[k] for k in ('points', 'triangles', 'weld', 'exterior'))
    source, source_faces = data['detail_source'], data['detail_faces']
    split = int(data['split'])
    skin = t[exterior[t].all(1)]
    x, forward, height = p.T
    width = abs(x)
    # The lip/chin groove, jaw hinges, and attached side of the throat are pins.
    support = (ramp(forward, -.040, .009)
               * (1 - ramp(height, -.087, -.068))
               * ramp(height, -.148, -.126)
               * (1 - ramp(width, .068, .083)))
    support[split:] = 0.
    support[data['head_seam']] = 0.
    family = np.ones(int(weld.max()) + 1)
    np.minimum.at(family, weld, support)
    support = family[weld]
    ids = np.flatnonzero(support > .003)

    # Cast vertically into the underside at fixed horizontal stations. A
    # nearest point alone slides across the mandibular edge toward the cheek.
    source_centers = source[source_faces].mean(1)
    cut = ((source_centers[:, 1] > -.100) & (source_centers[:, 2] > -.157)
           & (source_centers[:, 2] < -.055) & (abs(source_centers[:, 0]) < .092))
    scan_faces = source_faces[cut]
    if len(scan_faces) < 100 or len(ids) < 50:
        return p.copy(), {'accepted': False}
    native_centers = p[skin].mean(1)
    probe = skin[(native_centers[:, 1] > -.100) & (native_centers[:, 2] > -.155)
                 & (native_centers[:, 2] < -.057) & (abs(native_centers[:, 0]) < .092)]
    x_grid = np.linspace(-.084, .084, 113)
    y_grid = np.linspace(-.081, .041, 83)
    origins = np.column_stack((x_grid, np.full(len(x_grid), -.148)))
    rays = np.broadcast_to((0., 1.), origins.shape)

    def underside(points, faces):
        return section_radii(points[:, (0, 2, 1)], faces, origins, y_grid, rays)
    a = underside(p, probe)
    b = underside(source, scan_faces)
    grid_x, grid_y = np.meshgrid(x_grid, y_grid)
    valid = (np.isfinite(a) & np.isfinite(b) & (a > .006) & (b > .006) & (a < .071) & (b < .071)
             & (abs(a - b) < .023) & (grid_y > -.053) & (abs(grid_x) < .067))
    if valid.sum() < 200:
        return p.copy(), {'accepted': False}
    mass = gaussian_filter(valid.astype(float), (4., 5.))
    delta = gaussian_filter(np.where(valid, b-a, 0.), (4., 5.)) / np.maximum(mass, 1e-9)
    u = (forward[ids] - y_grid[0]) / (y_grid[1] - y_grid[0])
    v = (x[ids] - x_grid[0]) / (x_grid[1] - x_grid[0])

    def sample(grid):
        return map_coordinates(grid, (u, v), order=1, mode='nearest')

    scan = igl.AABB()
    scan.init(source, scan_faces)
    # A single through-thickness vertical field keeps neighboring layers in
    # order. It avoids pinning individual samples when the jaw is very thin.
    shift = np.clip(sample(delta), -.0036, .0036) * ramp(sample(mass), .18, .72)
    goal = p.copy()
    goal[ids, 2] += shift * support[ids]
    count = np.bincount(weld)
    motion = goal - p
    consistent = np.column_stack([np.bincount(weld, weights=axis) / count for axis in motion.T])
    goal = p + consistent[weld]

    fixed = valid & (grid_y > -.021) & (abs(grid_x) < .057)
    chin = (support > .60) & (forward > -.027) & exterior
    if not chin.any() or not fixed.any():
        return p.copy(), {'accepted': False}
    throat = (height > -.157) & (height < -.137) & (forward < -.048) & (forward > -.090) & (width < .041)
    if not throat.any():
        return p.copy(), {'accepted': False}
    body = igl.AABB()
    body.init(data['source'], data['source_faces'])
    mm = float(data['scale']) * 1000

    def measure(q):
        view = underside(q, probe)
        covered = fixed & np.isfinite(view)
        displacement = np.where(covered[fixed], view[fixed] - b[fixed], .025)
        sq = scan.squared_distance(source, scan_faces, q[chin])[0]
        body_sq = body.squared_distance(data['source'], data['source_faces'], q[throat])[0]
        return dict(underside_rms_mm=float(np.sqrt(np.mean(displacement ** 2)) * mm),
                    chin_surface_rms_mm=float(np.sqrt(sq.mean()) * mm),
                    throat_rms_mm=float(np.sqrt(body_sq.mean()) * mm),
                    underside_coverage=float(covered.sum() / fixed.sum()))

    before = measure(p)
    report = dict(accepted=False, before=before, trials=[])
    tolerance = float(np.linalg.norm(np.ptp(p[:split], axis=0)) * 1e-6)
    best, score = p, float('inf')
    flags = (support > .003)[skin].any(1)
    moved_faces = skin[flags]
    contacts = crossings(p, skin, weld, pairs=True, tolerance=tolerance, active_faces=flags)
    old = p[moved_faces]
    normals = np.cross(old[:, 1] - old[:, 0], old[:, 2] - old[:, 0])
    centers = np.column_stack([np.bincount(weld, weights=axis) / count for axis in p.T])
    blocked = np.empty(0, dtype=int)
    for margin in (0., .008, .011, .014, .018, .022):
        if len(blocked):
            distance = cKDTree(centers[blocked]).query(centers)[0]
            retention = ramp(distance[weld], margin * .42, margin)
        else:
            retention = np.ones(len(p))
        q = p + (goal - p) * retention[:, None]
        patch = q[moved_faces]
        normal = np.cross(patch[:, 1] - patch[:, 0], patch[:, 2] - patch[:, 0])
        area_loss = int(np.count_nonzero((normal*normals).sum(1) < .24 * (normals**2).sum(1)))
        if area_loss:
            report['trials'].append(dict(margin_mm=margin*mm, area_losses=area_loss))
            continue
        introduced = crossings(q, skin, weld, pairs=True, tolerance=tolerance, active_faces=flags) - contacts
        if introduced:
            report['trials'].append(dict(margin_mm=margin*mm, new_crossings=len(introduced)))
            blocked = np.union1d(blocked, weld[skin[np.asarray(sorted(introduced), dtype=int)]])
            continue
        row = measure(q)
        report['trials'].append(dict(margin_mm=margin*mm, **row))
        merit = row['underside_rms_mm'] + row['chin_surface_rms_mm']
        if (row['underside_rms_mm'] < before['underside_rms_mm'] * .96
                and row['chin_surface_rms_mm'] < before['chin_surface_rms_mm'] * .98
                and row['throat_rms_mm'] < before['throat_rms_mm'] + .30
                and row['underside_coverage'] >= before['underside_coverage'] - .01 and merit < score):
            best, score = q, merit
            report.update(accepted=True, after=row)
    return best.copy(), report


def fit_mandible_contour(data):
    """Match the scan's jaw turn without transferring its separate throat."""
    from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
    from scipy.spatial import cKDTree
    native, dense, source = (data[k] for k in ('points', 'dense', 'detail_source'))
    faces = data['triangles']
    skin = faces[data['exterior'][faces].all(1)]
    weld = data['weld']
    split = int(data['split'])
    width = np.linspace(-.063, .063, 85)
    height = np.arange(-.153, -.066, .001)
    origins = np.column_stack((width, np.full(len(width), .21)))
    rays = np.broadcast_to((0., -1.), origins.shape)

    def profiles(points, triangles):
        return .21 - section_radii(points, triangles, origins, height, rays)

    base = profiles(dense, data['dense_faces'])
    observed = profiles(source, data['detail_faces'])

    def turns(profile):
        step = np.diff(profile, axis=0)
        keep = ((height[1:, None] < -.071) & (profile[1:] > -.065) & np.isfinite(step))
        choice = np.where(keep, step, -np.inf)
        rows = np.argmax(choice, axis=0)
        return rows, choice[rows, np.arange(len(rows))]

    i, strength = turns(base)
    j, measured = turns(observed)
    good = ((strength > .019) & (measured > .019) & (abs(i-j) < 20) & (abs(width) <= .060))
    if good.sum() < 28:
        return native.copy(), dense.copy(), {'accepted': False}
    cols = np.flatnonzero(good)
    def smooth(values):
        return gaussian_filter1d(np.interp(width, width[cols], values), 2.1)
    turn = smooth(height[i[cols] + 1])
    target_turn = smooth(height[j[cols] + 1])
    neck = smooth(base[i[cols], cols])
    jaw = smooth(base[i[cols] + 1, cols])
    # Jaw depth and height are tied to the same branch, rather than to a
    # coincident sample on the other scan's much thicker throat.
    jaw_depth = smooth(observed[j[cols] + 1, cols] - base[i[cols] + 1, cols])

    def displacement(points):
        x, y, z = points.T
        low = np.interp(x, width, neck)
        high = np.interp(x, width, jaw)
        h = np.interp(x, width, turn)
        target = np.interp(x, width, target_turn)
        across = 1 - ramp(abs(x), .050, .065)
        throat = ramp(y, low + .008, np.maximum(low + .025, high - .010))
        lift = np.clip(target - h, -.012, .018)
        # Smoothstep has peak derivative 1.5. Spread the upper release over
        # at least three lift distances so lower-face triangles cannot stack.
        upper = np.maximum(-.068, h + .016 + 3. * abs(lift))
        vertical = ramp(z, h - .024, h - .004) * (1 - ramp(z, h + .006, upper))
        motion = np.zeros_like(points)
        motion[:, 2] = lift * across * throat * vertical
        motion[:, 1] = np.clip(np.interp(x, width, jaw_depth), -.012, .012) * across * throat * vertical * .20
        return motion

    motion = displacement(native)
    motion[split:] = 0.
    locked = np.union1d(weld[data['head_seam']], weld[split:])
    motion[np.isin(weld, locked)] = 0.
    count = np.bincount(weld)
    joined = lambda a: np.column_stack([np.bincount(weld, weights=k)/count for k in a.T])
    motion = joined(motion)[weld]
    family_points = joined(native)
    sculpt_motion = displacement(dense)
    active = (np.linalg.norm(motion, axis=1) > 0)[skin].any(1)
    tolerance = np.linalg.norm(np.ptp(native[:split], axis=0)) * 1e-6
    allowed = crossings(native, skin, weld, pairs=True, tolerance=tolerance, active_faces=active)
    watch = good & (abs(width) < .055)
    mm = float(data['scale']) * 1000
    columns = np.arange(len(width))
    threshold = (np.minimum(base[i + 1, columns], observed[j + 1, columns])
                 + np.maximum(base[i, columns], observed[j, columns])) * .5
    has_observation = ((height[:, None] > (turn - .025)[None, :])
                       & (height[:, None] < (target_turn + .020)[None, :]))

    def lower_edge(profile):
        above = has_observation & (profile > threshold)
        found = above.any(0)
        rows = np.argmax(above, axis=0)
        return rows, found

    source_rows, witnessed = lower_edge(observed)
    watch &= witnessed

    def measure(depth):
        row, found = lower_edge(depth)
        identifiable = found[watch]
        error = (height[row[watch]] - height[source_rows[watch]]) * mm
        error[~identifiable] = 25.
        return dict(turn_rms_mm=float(np.sqrt(np.mean(error**2))),
                    turn_p95_mm=float(np.quantile(abs(error), .95)),
                    coverage=float(identifiable.mean()))

    before = dict(native=measure(profiles(native, skin)), sculpt=measure(base))
    report = dict(accepted=False, before=before, candidates=[], sections=int(watch.sum()))
    best = None
    blocked = np.empty(0, dtype=int)
    for gain in (.74, .65, .56, .48):
        if len(blocked):
            distance = cKDTree(family_points[blocked]).query(family_points)[0]
            keep = ramp(distance[weld], .0035, .013)
        else:
            keep = np.ones(len(native))
        q = native + motion * (keep * gain)[:, None]
        added = crossings(q, skin, weld, pairs=True, tolerance=tolerance, active_faces=active) - allowed
        if added:
            blocked = np.union1d(blocked, weld[skin[np.asarray(sorted(added), dtype=int)]])
            report['candidates'].append(dict(gain=gain, native_crossings=len(added)))
            continue
        d = dense + gain * sculpt_motion
        validate = dict(native=measure(profiles(q, skin)), sculpt=measure(profiles(d, data['dense_faces'])))
        report['candidates'].append(dict(gain=gain, **validate))
        if any(validate[k]['turn_rms_mm'] >= .93 * before[k]['turn_rms_mm'] for k in validate):
            continue
        score = sum(v['turn_rms_mm'] for v in validate.values())
        if best is None or score < best[0]:
            best = score, q, d, validate, gain
    if best:
        _, q, d, validate, gain = best
        # Correct the side-wall of the jaw after its edge meets the scan.
        # Otherwise the lift packs the old cheek shape into a shallow ridge.
        depth_grid = np.linspace(-.086, .043, 102)
        high_grid = np.linspace(-.134, -.034, 87)
        start = np.column_stack((depth_grid, np.full(len(depth_grid), -.145)))
        inward = np.broadcast_to((0., 1.), start.shape)

        def width_grid(points, triangles, side):
            aligned = points[:, (1,0,2)].copy()
            aligned[:, 1] *= side
            return section_radii(aligned, triangles, start, high_grid, inward)

        def side_field(points, side, source_width, fitted_width):
            valid = np.isfinite(source_width) & np.isfinite(fitted_width)
            density = gaussian_filter(valid.astype(float), (2.3, 2.3))
            offsets = gaussian_filter(np.where(valid, source_width-fitted_width, 0.), (2.3, 2.3))
            offsets /= np.maximum(density, 1e-9)
            x,y,z = points.T
            take = (side*x < -.011) & (y > depth_grid[0]) & (y < depth_grid[-1])
            take &= (z > high_grid[0]) & (z < high_grid[-1])
            take = np.flatnonzero(take)
            coordinates = ((z[take]-high_grid[0])/(high_grid[1]-high_grid[0]),
                           (y[take]-depth_grid[0])/(depth_grid[1]-depth_grid[0]))
            def lookup(grid):
                return map_coordinates(grid, coordinates, order=1, mode='nearest')
            edge_height = np.interp(x[take], width, target_turn)
            gate = ((1-ramp(abs(x[take]), .069, .088)) * ramp(abs(x[take]), .011, .026)
                    * ramp(y[take], -.081, -.052) * (1-ramp(y[take], .019, .040))
                    * ramp(z[take], edge_height - .010, edge_height + .009) * (1-ramp(z[take], -.058, -.036))
                    * ramp(lookup(density), .45, .88))
            result = np.zeros(len(points))
            result[take] = side * np.clip(lookup(offsets), -.015, .015) * gate
            return result

        offset_n, offset_d = np.zeros(len(q)), np.zeros(len(d))
        for side in (-1.,1.):
            reference = width_grid(source, data['detail_faces'], side)
            current = width_grid(d, data['dense_faces'], side)
            offset_n += side_field(q, side, reference, current)
            offset_d += side_field(d, side, reference, current)
        offset_n[split:] = 0.
        offset_n[np.isin(weld, locked)] = 0.
        offset_n = (np.bincount(weld, weights=offset_n)/count)[weld]
        moved = active | (offset_n != 0.)[skin].any(1)
        original = crossings(native, skin, weld, pairs=True, tolerance=tolerance, active_faces=moved)
        side_blocked = np.empty(0, dtype=int)
        for side_gain in (.90,.72,.54,.36):
            a, b = q.copy(), d.copy()
            attenuation = 1.
            if len(side_blocked):
                distance = cKDTree(family_points[side_blocked]).query(family_points)[0]
                attenuation = ramp(distance[weld], .004, .014)
            a[:, 0] += offset_n * side_gain * attenuation
            b[:, 0] += offset_d * min(1., side_gain + .25)
            added = crossings(a, skin, weld, pairs=True, tolerance=tolerance, active_faces=moved) - original
            if added:
                side_blocked = np.union1d(side_blocked, weld[skin[np.asarray(sorted(added), dtype=int)]])
                continue
            fit = dict(native=measure(profiles(a, skin)), sculpt=measure(profiles(b, data['dense_faces'])))
            if fit['sculpt']['turn_rms_mm'] <= validate['sculpt']['turn_rms_mm'] + 1.0:
                q, d, validate = a, b, fit
                report['side_gain'] = side_gain
                break
        d, safety = guard_dense_patch(data, _refine_dense_jaw_side(data, d))
        report['dense_safety'] = safety
        if d is None:
            return native.copy(), dense.copy(), report
        validate['sculpt'] = measure(profiles(d, data['dense_faces']))
        if validate['sculpt']['turn_rms_mm'] >= .90 * before['sculpt']['turn_rms_mm']:
            return native.copy(), dense.copy(), report
        report.update(accepted=True, after=validate, gain=gain)
        return q, d, report
    return native.copy(), dense.copy(), report



def _refine_dense_jaw_side(data, dense):
    """Fit the visible jaw side at fixed sagittal scan stations."""
    from scipy.ndimage import gaussian_filter, map_coordinates

    source, faces, source_faces = (data[key] for key in ('detail_source', 'dense_faces', 'detail_faces'))
    dense = dense.copy()
    x, y, z = dense.T
    low_y, high_y, low_z, high_z = -.094, .044, -.131, -.029
    bounded = (y > low_y) & (y < high_y) & (z > low_z) & (z < high_z)
    faces = faces[bounded[faces].any(1)]
    normal = surface_normals(dense, faces)[1]
    side_depth = np.linspace(low_y, high_y, 161)
    heights = np.linspace(low_z, high_z, 121)
    origins = np.column_stack((side_depth, np.full(len(side_depth), -.155)))
    rays = np.broadcast_to((0., 1.), origins.shape)
    for sign in (-1., 1.):
        a = dense[:, (1, 0, 2)].copy()
        b = source[:, (1, 0, 2)].copy()
        a[:, 1] *= sign
        b[:, 1] *= sign
        actual = section_radii(a, faces, origins, heights, rays)
        observed = section_radii(b, source_faces, origins, heights, rays)
        selected = np.flatnonzero((sign*x < -.018) & bounded)
        indices = ((z[selected]-low_z)/(heights[1]-heights[0]),
                   (y[selected]-low_y)/(side_depth[1]-side_depth[0]))

        def sample(grid):
            return map_coordinates(grid, indices, order=1, mode='nearest')

        valid = np.isfinite(actual) & np.isfinite(observed)
        density = gaussian_filter(valid.astype(float), (2., 2.))
        smoothed = gaussian_filter(np.where(valid, observed, 0.), (2., 2.)) / np.maximum(density, 1e-9)
        current = a[selected, 1] + .155
        gap = abs(sample(np.where(valid, actual, 0.)) - current)
        gate = (ramp(sample(density), .4, .9) * ramp(-sign*normal[selected, 0], .06, .5)
                * (1-ramp(gap, .002, .014))
                * ramp(y[selected], -.064, -.035) * (1-ramp(y[selected], .024, .043))
                * ramp(z[selected], -.119, -.102) * (1-ramp(z[selected], -.053, -.030))
                * ramp(abs(x[selected]), .018, .034) * (1-ramp(abs(x[selected]), .067, .095)))
        dense[selected, 0] += sign * np.clip(sample(smoothed)-current, -.012, .012) * gate * .92
    return dense


def guard_dense_patch(data, dense, *, region=None):
    """Back out new contacts across a smooth band of the subdivided skin."""
    from scipy.spatial import cKDTree

    start = data['dense']
    motion = dense - start
    moved = (abs(motion) > 1e-9).any(1)
    x, y, z = start.T
    permitted = (z > -.20) & (z < .015) & (y > -.17) & (abs(x) < .126) if region is None else region
    triangles = data['dense_faces']
    triangles = triangles[permitted[triangles].any(1)]
    active = moved[triangles].any(1)
    if not active.any():
        return None, {'new_crossings': 0}
    tolerance = np.linalg.norm(np.ptp(start, axis=0))*1e-6
    _, weld = np.unique(np.rint(start/3e-7).astype(np.int64), axis=0, return_inverse=True)
    options = dict(pairs=True, tolerance=tolerance, active_faces=active)
    original = crossings(start, triangles, weld, **options)
    blocked = np.empty(0, int)
    trials = []
    for radius in (0., .0028, .0035, .0045, .006, .008, .010):
        q = dense
        if len(blocked):
            gap = cKDTree(start[blocked]).query(start)[0]
            q = start + motion * ramp(gap, radius*.33, radius)[:, None]
        introduced = crossings(q, triangles, weld, **options) - original
        trials.append(len(introduced))
        if not introduced:
            return q, {'new_crossings': 0, 'attempt_crossings': trials}
        blocked = np.union1d(blocked, triangles[np.asarray(sorted(introduced), dtype=int)])
    return None, {'new_crossings': len(introduced), 'attempt_crossings': trials}



def polish_mandible_corners(data):
    """Fit the rear jaw planes with fixed side rays and a protected throat."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    from scipy.spatial import cKDTree

    native, dense, source = (data[k] for k in ('points', 'dense', 'detail_source'))
    faces, weld = data['triangles'], data['weld']
    skin = faces[data['exterior'][faces].all(1)]
    df, sf = data['dense_faces'], data['detail_faces']
    split = int(data['split'])
    y_steps = np.linspace(-.093, .029, 115)
    z_steps = np.linspace(-.137, -.046, 91)
    starts = np.column_stack((y_steps, np.full(len(y_steps), -.155)))
    rays = np.broadcast_to((0., 1.), starts.shape)
    py, pz = np.meshgrid(y_steps, z_steps)

    def coverage(points):
        x, y, z = points.T
        return (ramp(abs(x), .025, .045) * (1-ramp(abs(x), .071, .090))
                * ramp(y, -.079, -.055) * (1-ramp(y, -.016, .008))
                * ramp(z, -.130, -.103) * (1-ramp(z, -.074, -.052)))

    dense_support = coverage(dense)
    native_support = coverage(native)
    native_support[split:] = 0.
    native_support[data['head_seam']] = 0.
    family = np.ones(int(weld.max()) + 1)
    np.minimum.at(family, weld, native_support)
    native_support = family[weld]
    d_tri = df[((dense[:,1] > -.105) & (dense[:,1] < .042) & (dense[:,2] > -.147) & (dense[:,2] < -.034))[df].any(1)]
    n_tri = skin[(native_support[skin] > 0.).any(1)]
    if min(len(d_tri), len(n_tri)) < 60:
        return native.copy(), dense.copy(), {'accepted': False}

    def side_profile(points, triangles, sign):
        aligned = points[:, (1, 0, 2)].copy()
        aligned[:, 1] *= sign
        return section_radii(aligned, triangles, starts, z_steps, rays)

    field_n, field_d = np.zeros(len(native)), np.zeros(len(dense))
    witness = []
    normal = surface_normals(dense, d_tri)[1]
    for sign in (-1., 1.):
        seen = side_profile(source, sf, sign)
        prior = side_profile(dense, d_tri, sign)
        both = np.isfinite(seen) & np.isfinite(prior)
        # The outward plane must be visible in both meshes. Exclude the
        # neckline and other sheets where the two references differ greatly.
        comparable = both & (abs(seen-prior) < .012)
        band = ((py > -.057) & (py < -.014) & (pz > -.109) & (pz < -.071))
        target_width = .155 - seen
        station = comparable & band & (target_width > .036) & (target_width < .076)
        if station.sum() < 80:
            return native.copy(), dense.copy(), {'accepted': False}
        witness.append((sign, seen, station))
        mass = gaussian_filter(comparable.astype(float), (3.0, 3.25))
        scan_depth = gaussian_filter(np.where(comparable, seen, 0.), (3., 3.25)) / np.maximum(mass, 1e-9)
        delta = gaussian_filter(np.where(comparable, seen-prior, 0.), (3., 3.25)) / np.maximum(mass, 1e-9)
        for points, support, result in ((native, native_support, field_n), (dense, dense_support, field_d)):
            ids = np.flatnonzero((sign*points[:, 0] < 0.) & (support > .001))
            x, y, z = points[ids].T
            coordinates = ((z-z_steps[0])/(z_steps[1]-z_steps[0]),
                           (y-y_steps[0])/(y_steps[1]-y_steps[0]))

            def sample(grid):
                return map_coordinates(grid, coordinates, order=1, mode='nearest')

            trust = ramp(sample(mass), .35, .87)
            if points is dense:
                current = .155 + sign*x
                face = ramp(-sign*normal[ids, 0], .04, .41)
                disparity = abs(sample(np.where(comparable, prior, 0.))-current)
                trust *= face * (1-ramp(disparity, .001, .009))
                shift = .58*(sample(scan_depth)-current) + .42*sample(delta)
            else:
                shift = sample(delta)
            result[ids] = sign*np.clip(shift, -.0045, .0045)*support[ids]*trust

    count = np.bincount(weld)
    field_n = (np.bincount(weld, weights=field_n)/count)[weld]
    centers = np.column_stack([np.bincount(weld, weights=value)/count for value in native.T])
    active = (abs(field_n) > 1e-10)[skin].any(1)
    tol = np.linalg.norm(np.ptp(native[:split], axis=0))*1e-6
    allowed = crossings(native, skin, weld, pairs=True, tolerance=tol, active_faces=active)
    blocked = np.empty(0, int)
    clean = native.copy()
    for gain in (.8, .6, .45, .3, .15):
        retention = 1.
        if len(blocked):
            gap = cKDTree(centers[blocked]).query(centers)[0]
            retention = ramp(gap[weld], .004, .012)
        attempt = native.copy()
        attempt[:, 0] += field_n*gain*retention
        added = crossings(attempt, skin, weld, pairs=True, tolerance=tol, active_faces=active)-allowed
        if not added:
            clean = attempt
            break
        blocked = np.union1d(blocked, weld[skin[np.asarray(sorted(added), int)]])
    # Preserve the accepted jaw height and silhouette. This pass moves only
    # along the side-view rays, with a separate dense contact check.
    sculpt = dense.copy()
    sculpt[:, 0] += field_d
    sculpt, safety = guard_dense_patch(data, sculpt)
    report = dict(accepted=False, dense_safety=safety)
    if sculpt is None or np.array_equal(clean, native):
        return native.copy(), dense.copy(), report

    def measure(points):
        sides = []
        for sign, observed, stations in witness:
            current = side_profile(points, d_tri, sign)
            offset = current[stations]-observed[stations]
            offset = np.where(np.isfinite(offset), offset, .020)
            sides.append(float(np.sqrt(np.mean(offset**2))*data['scale']*1000))
        return sides

    before, after = measure(dense), measure(sculpt)
    report.update(before=dict(side_rms_mm=before), after=dict(side_rms_mm=after),
                  accepted=max(a-b for a,b in zip(after,before)) < .10 and sum(after) < .97*sum(before))
    return (clean, sculpt, report) if report['accepted'] else (native.copy(), dense.copy(), report)


def mandible_relief_weight(points):
    """Feather the transition from dense scan relief to the fitted jaw."""
    x,y,z = points.T
    return (ramp(abs(x),.020,.036)*(1-ramp(abs(x),.070,.088))
            *ramp(y,-.095,-.077)*(1-ramp(y,-.033,-.015))
            *ramp(z,-.143,-.124)*(1-ramp(z,-.081,-.066)))


def finish_mandible_surface(data):
    """Refine the scan's jawline and underside while fixing the face and collar."""
    import igl

    from .head_volume_fit import deformation, fit_surface_patch, surface_normals
    from .surface_contacts import ContactStepGuard

    native, dense, scan = (data[k] for k in ('points', 'dense', 'detail_source'))
    triangles, df, sf = (data[k] for k in ('triangles', 'dense_faces', 'detail_faces'))
    split, weld, exterior = int(data['split']), data['weld'], data['exterior']
    skin = triangles[exterior[triangles].all(1)]

    def authority(v):
        x,y,z = v.T
        edge = -.070-.025*(1-ramp(y,-.092,-.032))+.006*ramp(abs(x),.035,.065)
        return (ramp(z, -.151, -.130)*(1-ramp(z, edge-.014, edge+.007))
                *ramp(y, -.109, -.081)*(1-ramp(y, .022, .043))
                *(1-ramp(abs(x), .065, .091))*(1-ramp(z,-.071,-.061)))

    weight = authority(native)*exterior
    weight[split:] = 0.
    weight[data['head_seam']] = 0.
    family = np.ones(int(weld.max())+1)
    np.minimum.at(family,weld,weight)
    weight = family[weld]
    patch = sf[authority(scan[sf].mean(1))>.07]
    if (weight>.2).sum()<70 or len(patch)<80:
        return native.copy(), dense.copy(), {'accepted':False,'reason':'Insufficient jaw surface coverage'}

    tolerance = np.linalg.norm(np.ptp(native[:split],axis=0))*1e-6
    guard = ContactStepGuard(native,skin,weld=weld,movable=weight>.001,tolerance=tolerance)
    fitted,_ = fit_surface_patch(native,triangles,scan,patch,exterior,weight,weld,
                                radii=(.018,.014,.010,.007),smoothness=1.08,guard=guard)
    tree = igl.AABB()
    tree.init(scan,patch)
    scan_normals = surface_normals(scan,patch)[0]
    dense_weight = authority(dense)
    guide = data['jaw_detail_guide']
    guide_delta = guide-dense
    nearby = np.flatnonzero(dense_weight>.001)
    native_skin = igl.AABB()
    native_skin.init(native,skin)
    gap = np.sqrt(native_skin.squared_distance(native,skin,guide[nearby])[0])
    # The subdivision includes the oral interior. Follow only points whose
    # guide actually belongs to the exterior of the native jaw.
    dense_weight[nearby] *= 1-ramp(gap,.0014,.0038)
    dense_ids = np.flatnonzero(dense_weight>.001)
    local = df[dense_weight[df].max(1)>.005]
    if len(dense_ids)<180:
        return native.copy(),dense.copy(),{'accepted':False,'reason':'Insufficient dense jaw patch'}
    _,even = np.unique(np.floor(dense[dense_ids]/.0026).astype(int),axis=0,return_index=True)
    samples = dense_ids[even]
    weights = dense_weight[samples]
    check_dense = samples[weights>.54]
    support = weight>.001
    x,y,z = dense.T
    validation = (abs(x)<.104)&(y>-.128)&(y<.059)&(z>-.170)&(z<-.046)

    unit = float(data['scale'])*1000
    def error(v):
        return float(np.sqrt(tree.squared_distance(scan,patch,v)[0].mean())*unit)

    check_native = weight>.54
    if check_native.sum()<22 or len(check_dense)<52:
        return native.copy(),dense.copy(),{'accepted':False,'reason':'Insufficient confident jaw stations'}
    before = dict(native=error(native[check_native]), sculpt=error(dense[check_dense]))
    trials = []
    for gain in (.90,.72,.54):
        q = guard(native,native+(fitted-native)*gain)
        if error(q[check_native])>=.97*before['native']:
            continue
        flow,_ = deformation(dense[dense_ids],native[support],.3+.65*weight[support],
                              q[support],.0125,smoothness=1.34)
        sculpt = dense.copy()
        # The largest dense offsets in this band often come from projected
        # folds. Use the already fitted subdivision as a local shape guide.
        excess = ramp(np.linalg.norm(guide_delta[dense_ids],axis=1),.0013,.0055)
        sculpt[dense_ids] += guide_delta[dense_ids]*(.88*excess*dense_weight[dense_ids])[:,None]
        sculpt[dense_ids] += flow*dense_weight[dense_ids,None]
        # Correct remaining source-normal detail without driving vertices
        # sideways toward an adjacent lip, cheek, or throat surface.
        _, directions = surface_normals(sculpt,local)
        d2,match,closest = tree.squared_distance(scan,patch,sculpt[samples])
        reference = scan_normals[match]
        cosine = np.einsum('ij,ij->i',reference,directions[samples])
        observed = (cosine>.51)&(d2<.0095**2)
        hits = samples[observed]
        if len(hits)>=54:
            displacement = np.einsum('ij,ij->i',closest[observed]-sculpt[hits],reference[observed])
            displacement = np.clip(displacement,-.003,.003)[:,None]*reference[observed]
            correction,_ = deformation(sculpt[dense_ids],sculpt[hits],cosine[observed]**2*weights[observed],
                                       sculpt[hits]+displacement,.008,smoothness=1.3)
            sculpt[dense_ids] += correction*(dense_weight[dense_ids]*.8)[:,None]
        settle = mandible_relief_weight(guide[dense_ids])*dense_weight[dense_ids]
        fitted_guide = guide[dense_ids]+flow
        sculpt[dense_ids] += (fitted_guide-sculpt[dense_ids])*(.95*settle)[:,None]
        clean,safety = guard_dense_patch(data,sculpt,region=validation)
        if clean is None:
            trials.append(dict(gain=gain,dense_safety=safety))
            continue
        after = dict(native=error(q[check_native]),sculpt=error(clean[check_dense]))
        trials.append(dict(gain=gain,after_rms_mm=after,dense_safety=safety))
        if after['sculpt']<.985*before['sculpt']:
            return q,clean,dict(accepted=True,before_rms_mm=before,after_rms_mm=after,
                                maximum_native_motion_mm=float(np.linalg.norm(q-native,axis=1).max()*unit),
                                gain=gain,dense_safety=safety,trials=trials)
    return native.copy(),dense.copy(),dict(accepted=False,before_rms_mm=before,trials=trials)
