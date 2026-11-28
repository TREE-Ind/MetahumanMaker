"""Fit a smooth volumetric deformation from two oriented surface samples."""
import numpy as np


def lattice(points, origin, spacing, shape):
    """Return the trilinear design matrix for a fixed control grid."""
    from scipy.sparse import coo_matrix

    coordinates = (points - origin) / spacing
    cells = np.floor(coordinates).astype(np.int64)
    fraction = coordinates - cells
    rows = np.arange(len(points))
    indices, weights = [], []
    for corner in np.ndindex(2, 2, 2):
        indices.append(np.ravel_multi_index((cells + corner).T, shape))
        weights.append(np.prod(np.where(corner, fraction, 1. - fraction), axis=1))
    return coo_matrix((np.concatenate(weights), (np.tile(rows, 8), np.concatenate(indices))),
                      shape=(len(points), int(np.prod(shape)))).tocsr()


def deformation(points, observations, weights, destinations, spacing, *, smoothness):
    """Solve a regularized field and bound its spatial gradient before applying it."""
    from scipy.sparse import coo_matrix, diags, eye
    from scipy.sparse.linalg import cg

    if (len(observations) < 32 or observations.shape != destinations.shape
            or len(weights) != len(observations) or not 0 < spacing or not 0 < smoothness):
        raise ValueError('A volume fit needs distributed corresponding surface evidence')
    minimum = np.minimum(observations.min(0), points.min(0))
    maximum = np.maximum(observations.max(0), points.max(0))
    origin = minimum - 2 * spacing
    shape = tuple(np.ceil((maximum - origin) / spacing).astype(int) + 3)
    design = lattice(observations, origin, spacing, shape)
    grid = np.arange(np.prod(shape)).reshape(shape)
    starts, ends = [], []
    for axis in range(3):
        rolled = grid.swapaxes(0, axis)
        starts.append(rolled[:-1].ravel())
        ends.append(rolled[1:].ravel())
    a, b = np.concatenate(starts), np.concatenate(ends)
    edge = coo_matrix((np.r_[np.ones(len(a)), -np.ones(len(a))],
                       (np.tile(np.arange(len(a)), 2), np.r_[a, b])),
                      shape=(len(a), grid.size)).tocsr()
    weighted = design.multiply(weights[:, None]).tocsr()
    system = (design.T @ weighted + smoothness * (edge.T @ edge) + .006 * eye(grid.size)).tocsr()
    rhs = weighted.T @ (destinations - observations)
    active = np.zeros(grid.size, dtype=bool)
    active[design.indices] = True
    for _ in range(2):
        connected = active[a] | active[b]
        active[a[connected]] = True
        active[b[connected]] = True
    restricted = system[active][:, active]
    preconditioner = diags(1. / restricted.diagonal())
    coefficients = np.zeros((grid.size, 3))
    for axis in range(3):
        solved, status = cg(restricted, rhs[active, axis], M=preconditioner,
                            rtol=5e-5, maxiter=100)
        if status < 0 or not np.isfinite(solved).all():
            raise ValueError('The smooth deformation field could not be solved')
        coefficients[active, axis] = solved
    field = coefficients.reshape((*shape, 3))
    # Each derivative of a trilinear field is a convex combination of
    # differences along that axis. This conservative bound limits folding.
    derivative = [np.max(np.linalg.norm(np.diff(field, axis=k), axis=-1)) / spacing
                  for k in range(3)]
    bound = np.linalg.norm(derivative)
    step = min(1., .48 / max(bound, 1e-10))
    return (lattice(points, origin, spacing, shape) @ coefficients) * step, float(step)


def surface_normals(points, faces):
    corners = points[faces]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    face = cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-12)
    vertex = np.zeros_like(points)
    for ids in faces.T:
        np.add.at(vertex, ids, cross)
    vertex /= np.maximum(np.linalg.norm(vertex, axis=1, keepdims=True), 1e-12)
    return face, vertex


def fair_transition(points, faces, weld, influence, *, maximum, iterations=12):
    """Smooth an attachment zone across UV splits with bounded, nonshrinking passes."""
    count = np.bincount(weld)
    if (len(influence) != len(points) or len(weld) != len(points)
            or not np.isfinite(influence).all() or np.any((influence < 0) | (influence > 1))
            or not 0 < maximum or not 1 <= iterations <= 30):
        raise ValueError('Use one bounded influence per vertex of the original surface')
    base = np.column_stack([np.bincount(weld, weights=axis) / count for axis in points.T])
    mask = np.ones(len(base))
    np.minimum.at(mask, weld, influence)
    tri = weld[faces]
    edges = np.unique(np.sort(np.vstack((tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]])), axis=1), axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    i, j = np.vstack((edges, edges[:, ::-1])).T
    weights = 1. / np.maximum(np.linalg.norm(base[i] - base[j], axis=1), .00035)
    degree = np.maximum(np.bincount(i, weights=weights, minlength=len(base)), 1e-8)
    output = base.copy()
    for _ in range(iterations):
        for factor in (.48, -.51):
            average = np.column_stack([np.bincount(i, weights=axis[j] * weights,
                                                  minlength=len(base)) / degree for axis in output.T])
            output += (average - output) * (factor * mask)[:, None]
    delta = output - base
    delta *= np.minimum(1., maximum / np.maximum(np.linalg.norm(delta, axis=1), 1e-12))[:, None]
    return points + delta[weld]


def coherent_scan_relief(normals, offsets, edges, supported, influence, *, smoothing=.75):
    """Retain measured relief and carry it smoothly across unsupported samples."""
    if (normals.shape != offsets.shape or influence.shape != (len(normals),)
            or supported.shape != influence.shape
            or not np.isfinite(influence).all() or np.any((influence < 0) | (influence > 1))
            or not np.isfinite(smoothing) or smoothing <= 0.):
        raise ValueError('Use corresponding scan samples and bounded projection influence')
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    a, b = np.vstack((edges, edges[:, ::-1])).T
    confidence = influence * supported
    observed = np.einsum('ij,ij->i', normals, offsets)
    field = observed.copy()
    degree = np.maximum(np.bincount(a, minlength=len(normals)), 1)
    for _ in range(5):
        average = np.bincount(a, weights=field[b], minlength=len(normals)) / degree
        field = (observed * confidence + average * smoothing) / (confidence + smoothing)
    return normals * (field * influence)[:, None]


def normal_line_relief(points, normals, reach, trace, *, minimum_alignment=.78):
    """Recover short signed distances along the fitted skin normals.

    Two opposed traversals detect cases where a line spans more than one
    surface. Leave ambiguous samples unsupported for the coherent relief pass.
    """
    if (points.shape != normals.shape or reach.shape != (len(points),)
            or not np.isfinite(reach).all() or np.any(reach < 0)):
        raise ValueError('Use a local projection radius for each corresponding normal')
    offset = np.zeros_like(points)
    supported = np.zeros(len(points), dtype=bool)
    for index in np.flatnonzero(reach > 0):
        point, normal, radius = points[index], normals[index], reach[index]
        if np.linalg.norm(normal) < .95:
            continue
        depths = []
        for side in (1, -1):
            hit = trace(point + normal * (radius * side), -normal * side, 2 * radius)
            if hit is not None and np.dot(hit[1], normal) >= minimum_alignment:
                depths.append(float(np.dot(hit[0] - point, normal)))
        if not depths or max(depths) - min(depths) > .18 * radius:
            continue
        offset[index] = normal * np.mean(depths)
        supported[index] = True
    return offset, supported


def lower_face_contour(depth, heights, *, minimum_jump=.008):
    """Locate the chin-to-throat occlusion in each frontal depth column."""
    if depth.ndim != 2 or heights.shape != (depth.shape[0],) or len(heights) < 9:
        raise ValueError('Use an increasing height coordinate for every row of the depth image')
    near = np.stack([depth[offset:len(depth) - 6 + offset] for offset in (3, 4, 5)])
    far = np.stack([depth[offset:len(depth) - 6 + offset] for offset in (0, 1, 2)])
    near, far = np.median(near, axis=0), np.median(far, axis=0)
    jump = near - far
    strength = np.where(np.isfinite(jump), jump, -np.inf)
    columns = np.arange(depth.shape[1])
    row = np.argmax(strength, axis=0)
    middle = (heights[row + 2] + heights[row + 3]) * .5
    reliable = strength[row, columns] >= minimum_jump
    return np.column_stack((middle, near[row, columns], far[row, columns], strength[row, columns])), reliable


def rebuild_crossing_patch(points, native_rest, faces, weld, affected, pinned, *, radius):
    """Restore a folded patch from its compatible native rest geometry.

    Grow the patch along the rest surface, then solve for a smooth displacement
    whose boundary matches the fitted head. Existing damaged vertices do not
    provide constraints inside the patch.
    """
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.csgraph import dijkstra
    from scipy.sparse.linalg import spsolve

    if (points.shape != native_rest.shape or points.shape != (len(weld), 3)
            or pinned.shape != (len(points),) or not len(affected) or radius <= 0):
        raise ValueError('Use corresponding native topology and a bounded crossing patch')
    _, ids, counts = np.unique(weld, return_inverse=True, return_counts=True)

    def physical(values):
        return np.column_stack([np.bincount(ids, weights=axis) / counts for axis in values.T])

    current, rest = physical(points), physical(native_rest)
    triangles = ids[faces]
    edges = np.unique(np.sort(np.vstack((triangles[:, [0, 1]], triangles[:, [1, 2]],
                                         triangles[:, [2, 0]])), axis=1), axis=0)
    edges = edges[edges[:, 0] != edges[:, 1]]
    left, right = edges.T
    spans = np.maximum(np.linalg.norm(rest[left] - rest[right], axis=1), 1e-7)
    rows, columns = np.r_[left, right], np.r_[right, left]
    graph = coo_matrix((np.tile(spans, 2), (rows, columns)),
                       shape=(len(rest), len(rest))).tocsr()
    distance = dijkstra(graph, indices=np.unique(ids[affected]), limit=radius,
                        min_only=True, directed=False)
    fixed = np.zeros(len(rest), bool)
    np.logical_or.at(fixed, ids, pinned)
    patch = (distance < radius) & ~fixed
    rim_edges = edges[np.any(patch[edges], axis=1) & np.any(~patch[edges], axis=1)]
    rim = np.unique(rim_edges[~patch[rim_edges]])
    if not patch.any() or len(rim) < 8:
        raise ValueError('The damaged patch needs enough fixed native boundary vertices')
    source_center, target_center = rest[rim].mean(0), current[rim].mean(0)
    a, b = rest[rim] - source_center, current[rim] - target_center
    u, singular, v = np.linalg.svd(a.T @ b)
    sign = np.linalg.det(u @ v)
    rotation = u @ np.diag((1., 1., sign)) @ v
    scale = np.clip(np.sum(singular * (1., 1., sign)) / np.sum(a * a), .72, 1.35)
    posed_rest = (rest - source_center) @ rotation * scale + target_center
    adjacency = coo_matrix((1 / np.tile(spans, 2), (rows, columns)),
                           shape=graph.shape).tocsr()
    laplacian = diags(np.asarray(adjacency.sum(axis=1)).ravel()) - adjacency
    delta = current - posed_rest
    solved = spsolve(laplacian[patch][:, patch], -(laplacian[patch][:, ~patch] @ delta[~patch]))
    if not np.isfinite(solved).all():
        raise ValueError('The native patch displacement could not be solved')
    candidate = points.copy()
    take = patch[ids]
    delta[patch] = solved
    candidate[take] = (posed_rest + delta)[ids[take]]
    return candidate, take


def limit_relief_gradient(points, offset, edges, pinned, *, slope=.52, iterations=24):
    """Remove abrupt projection steps while holding protected topology families."""
    if (points.shape != offset.shape or pinned.shape != (len(points),)
            or not np.isfinite(slope) or not 0 < slope < 1 or not 1 <= iterations <= 50):
        raise ValueError('Use a bounded relief gradient on corresponding vertices')
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    a, b = edges[edges[:, 0] != edges[:, 1]].T
    limit = np.linalg.norm(points[a] - points[b], axis=1) * slope
    wa, wb = (~pinned[a]).astype(float), (~pinned[b]).astype(float)
    share = np.maximum(wa + wb, 1.)
    degree = np.maximum(np.bincount(np.r_[a, b], minlength=len(points)), 1.)
    field = offset.copy()
    for _ in range(iterations):
        difference = field[a] - field[b]
        length = np.linalg.norm(difference, axis=1)
        excess = np.clip(1. - limit / np.maximum(length, 1e-10), 0., 1.)
        correction = difference * (excess / share)[:, None]
        change = np.column_stack([
            np.bincount(a, weights=-component * wa, minlength=len(points))
            + np.bincount(b, weights=component * wb, minlength=len(points))
            for component in correction.T])
        field += change / degree[:, None]
    return field


def fit(points, faces, source, source_faces, external, mobility, rigid_centers, *, progress=None,
        stages=((.034, 4, .055), (.021, 4, .032), (.013, 4, .019), (.0075, 5, .011))):
    """Fit one connected exterior while extending the same field into internal anatomy."""
    import igl

    if not len(source_faces) or not len(faces):
        raise ValueError('Use triangulated target and scan exteriors')
    reference = points.copy()
    current = points.copy()
    centers = rigid_centers.copy()
    scan = igl.AABB()
    scan.init(source, source_faces)
    scan_normals, _ = surface_normals(source, source_faces)
    source_points = source[source_faces].mean(1)
    moving_faces = faces[np.all(external[faces], axis=1)]
    observed = np.flatnonzero(external & (mobility > .04))
    before = scan.squared_distance(source, source_faces, current[observed])[0]
    report = []

    for spacing, count, radius in stages:
        _, sample = np.unique(np.floor(source_points / (spacing * .30)).astype(int),
                              axis=0, return_index=True)
        for _ in range(count):
            moving = igl.AABB()
            moving.init(current, moving_faces)
            face_normals, normals = surface_normals(current, moving_faces)
            d2, facets, target = scan.squared_distance(source, source_faces, current[observed])
            forward_cosine = np.einsum('ij,ij->i', normals[observed], scan_normals[facets])
            forward = (d2 < radius**2) & (forward_cosine > .28)
            d2r, facets_r, hit = moving.squared_distance(current, moving_faces, source_points[sample])
            reverse_cosine = np.einsum('ij,ij->i', face_normals[facets_r], scan_normals[sample])
            reverse = ((d2r < radius**2) & (reverse_cosine > .38)
                       & (mobility[moving_faces[facets_r]].mean(1) > .24))
            seed = current[observed[forward]]
            coords = np.vstack((seed, hit[reverse]))
            goal = np.vstack((target[forward], source_points[sample[reverse]]))
            weights = np.r_[forward_cosine[forward]**2 * mobility[observed[forward]],
                            .85 * reverse_cosine[reverse]**2]
            # Cap a single observation's leverage at every scale.
            offset = goal - coords
            distance = np.linalg.norm(offset, axis=1)
            goal = coords + offset * np.minimum(1., spacing * .58 / np.maximum(distance, 1e-10))[:, None]
            displacement, step = deformation(np.vstack((current, centers)), coords, weights, goal,
                                             spacing, smoothness=.46 if spacing >= .02 else .32)
            current += displacement[:len(current)] * mobility[:, None]
            centers += displacement[len(current):]
            record = {'spacing_mm': spacing * 1000, 'step': step,
                      'forward': int(forward.sum()), 'reverse': int(reverse.sum())}
            report.append(record)
            if progress:
                progress(record)
    after = scan.squared_distance(source, source_faces, current[observed])[0]
    return current, centers, {'before_rms_mm': float(np.sqrt(before.mean()) * 1000),
                               'after_rms_mm': float(np.sqrt(after.mean()) * 1000),
                               'maximum_movement_mm': float(np.linalg.norm(current-reference, axis=1).max()*1000),
                               'iterations': report}


def fit_surface_patch(points, faces, source, source_faces, exterior, mobility, weld,
                      *, radii=(.020, .016, .012, .008), smoothness=.85, guard=None, progress=None):
    """Fit the native mesh in 3D while keeping its edge flow and attachment vertices.

    Correct both source-to-target and target-to-source gaps. A screened surface
    displacement spreads a correction across the native neighborhood and keeps
    unsupported motion bounded, including at split UVs.
    """
    import igl
    from scipy import sparse
    from scipy.sparse.linalg import lsmr

    if (points.shape != (len(weld), 3) or exterior.shape != mobility.shape
            or mobility.shape != (len(points),) or not np.isfinite(mobility).all()
            or np.any((mobility < 0) | (mobility > 1)) or len(source_faces) < 32):
        raise ValueError('Use matching native geometry, weld families, and a bounded scan patch')
    _, ids, counts = np.unique(weld, return_inverse=True, return_counts=True)
    reference = np.column_stack([np.bincount(ids, weights=value) / counts for value in points.T])
    support = np.ones(len(counts))
    np.minimum.at(support, ids, mobility)
    selected = np.flatnonzero(support > 1e-3)
    if len(selected) < 32:
        raise ValueError('The native surface patch does not have enough movable vertices')
    current = reference.copy()
    triangles = ids[faces]
    physical = np.all(np.diff(np.sort(triangles, axis=1), axis=1) != 0, axis=1)
    skin = triangles[physical & np.all(exterior[faces], axis=1)]
    full = triangles[physical]
    edges = np.unique(np.sort(np.vstack((full[:, [0, 1]], full[:, [1, 2]], full[:, [2, 0]])), axis=1), axis=0)
    edges = edges[np.any(support[edges] > 1e-3, axis=1)]
    one, two = edges.T
    lengths = np.linalg.norm(reference[one] - reference[two], axis=1)
    typical = float(np.median(lengths))
    strength = np.sqrt(smoothness) * np.sqrt(np.clip(typical / np.maximum(lengths, 1e-7), .25, 4))
    strain = sparse.coo_matrix((np.r_[strength, -strength],
                               (np.tile(np.arange(len(edges)), 2), np.r_[one, two])),
                              shape=(len(edges), len(current))).tocsr()
    adjacency = sparse.coo_matrix((np.r_[strength, strength],
                                   (np.r_[one, two], np.r_[two, one])),
                                  shape=(len(current), len(current))).tocsr()
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    laplacian = (sparse.eye(len(current)) - sparse.diags(1 / np.maximum(degree, 1e-9)) @ adjacency)
    shape_regularizer = sparse.vstack((strain * .70, laplacian[selected] * np.sqrt(smoothness) * 2))
    authority = sparse.diags(support[selected])
    regularizer = sparse.vstack((shape_regularizer[:, selected] @ authority,
                                 sparse.eye(len(selected)) * .38)).tocsr()
    scan = igl.AABB()
    scan.init(source, source_faces)
    scan_normals, _ = surface_normals(source, source_faces)
    scan_centers = source[source_faces].mean(1)
    # Use spatially even scan observations so dense triangulation contributes
    # support at its actual surface area, independently of tessellation.
    _, sampled = np.unique(np.floor(scan_centers / max(.0015, typical * .75)).astype(int),
                           axis=0, return_index=True)
    source_samples, source_normals = scan_centers[sampled], scan_normals[sampled]
    before = scan.squared_distance(source, source_faces, current[selected])[0]
    active_faces = full[np.any(support[full] > 1e-3, axis=1)]
    crosses = lambda tri: np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    baseline = crosses(reference[active_faces])
    area = np.linalg.norm(baseline, axis=1)
    measurements = []
    lookup = np.full(len(current), -1, dtype=int)
    lookup[selected] = np.arange(len(selected))

    for radius in radii:
        for _ in range(3):
            skin_normals, vertex_normals = surface_normals(current, skin)
            distance, facets, target = scan.squared_distance(source, source_faces, current[selected])
            alignment = np.einsum('ij,ij->i', vertex_normals[selected], scan_normals[facets])
            keep = (distance < radius**2) & (alignment > .52)
            forward = selected[keep]
            forward_ids = np.flatnonzero(keep)
            inverse = igl.AABB()
            inverse.init(current, skin)
            distance_r, facets_r, hits = inverse.squared_distance(current, skin, source_samples)
            alignment_r = np.einsum('ij,ij->i', skin_normals[facets_r], source_normals)
            keep_r = ((distance_r < radius**2) & (alignment_r > .52)
                      & (support[skin[facets_r]].mean(1) > .30))
            vertex_ids = skin[facets_r[keep_r]]
            reverse_hits = hits[keep_r]
            triangle_coordinates = current[vertex_ids]
            first = triangle_coordinates[:, 1] - triangle_coordinates[:, 0]
            second = triangle_coordinates[:, 2] - triangle_coordinates[:, 0]
            relative = reverse_hits - triangle_coordinates[:, 0]
            normal = np.cross(first, second)
            dot = lambda a, b: np.einsum('ij,ij->i', a, b)
            denominator = np.maximum(dot(normal, normal), 1e-25)
            u = dot(np.cross(relative, second), normal) / denominator
            v = dot(np.cross(first, relative), normal) / denominator
            barycentric = np.column_stack((1-u-v, u, v))
            if len(forward) + len(vertex_ids) < 32:
                break
            rows = np.arange(len(forward) + len(vertex_ids))
            design = sparse.coo_matrix((np.r_[np.ones(len(forward)), np.clip(barycentric, 0, 1).ravel()],
                                       (np.r_[rows[:len(forward)], np.repeat(rows[len(forward):], 3)],
                                        np.r_[forward, vertex_ids.ravel()])),
                                      shape=(len(rows), len(current))).tocsr()
            weight = np.r_[alignment[keep]**2, .85 * alignment_r[keep_r]**2]
            desired = np.vstack((target[keep] - current[forward], source_samples[keep_r] - reverse_hits))
            normals = np.vstack((scan_normals[facets[forward_ids]], source_normals[keep_r]))
            signed = np.einsum('ij,ij->i', desired, normals)
            support_weight = np.sqrt(weight * np.minimum(1., (.38 * radius) / np.maximum(abs(signed), 1e-9)))
            design = (design[:, selected] @ authority).multiply(support_weight[:, None]).tocsr()
            point_plane = sparse.hstack([design.multiply(normals[:, axis, None]) for axis in range(3)])
            point_position = sparse.block_diag([design * .24] * 3)
            matrix = sparse.vstack((point_plane, point_position, sparse.block_diag([regularizer] * 3))).tocsr()
            prior = np.vstack((-.68 * (shape_regularizer @ (current - reference)),
                               np.zeros((len(selected), 3))))
            rhs = np.r_[signed * support_weight, (desired * (.24 * support_weight[:, None])).T.ravel(),
                        prior.T.ravel()]
            motion = lsmr(matrix, rhs, atol=1e-5, btol=1e-5, maxiter=150)[0].reshape(3, -1).T
            motion *= support[selected, None]
            motion *= min(1., .0025 / max(np.linalg.norm(motion, axis=1).max(), 1e-9))
            retention = np.ones(len(selected))
            candidate = current.copy()
            step = 0.
            for attempt in range(24):
                candidate[selected] = current[selected] + motion * retention[:, None]
                corners = candidate[active_faces]
                cross = crosses(corners)
                moved = np.any(corners != current[active_faces], axis=(1, 2))
                invalid = moved & ((np.einsum('ij,ij->i', baseline, cross) <= 0)
                                   | (np.linalg.norm(cross, axis=1) <= .18 * area))
                if not invalid.any():
                    if guard is not None:
                        guarded = guard(points + (current - reference)[ids], points + (candidate - reference)[ids])
                        displacements = guarded - points
                        candidate = reference + np.column_stack([
                            np.bincount(ids, weights=axis) / counts for axis in displacements.T])
                    step = float(np.linalg.norm(candidate - current, axis=1).max())
                    current = candidate
                    break
                blocked = np.unique(lookup[active_faces[invalid]])
                retention[blocked[blocked >= 0]] *= .4 if attempt < 12 else 0.
            note = dict(radius_mm=radius * 1000, forward=len(forward), reverse=len(vertex_ids),
                        maximum_step_mm=step * 1000, limited_vertices=int((retention < 1).sum()))
            measurements.append(note)
            if progress:
                progress(note)
    after = scan.squared_distance(source, source_faces, current[selected])[0]
    return points + (current - reference)[ids], {
        'before_rms_mm': float(np.sqrt(before.mean()) * 1000),
        'after_rms_mm': float(np.sqrt(after.mean()) * 1000),
        'passes': measurements,
    }
