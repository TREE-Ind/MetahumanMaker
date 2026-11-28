"""Bounded photo guidance for a mesh-seeded MetaHuman face."""
import numpy as np

from . import geometry


def profile_silhouette(rgb, rows):
    """Measure left and right silhouette edges at normalized image heights."""
    rgb = np.asarray(rgb, dtype=float) / 255
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 16 or not np.isfinite(rgb).all():
        raise ValueError('Use an RGB profile image with the head framed on a neutral background')
    height, width = rgb.shape[:2]
    border = np.concatenate((rgb[0], rgb[:height // 2, 0], rgb[:height // 2, -1]))
    background = np.median(border, axis=0)
    foreground = np.linalg.norm(rgb - background, axis=2) > .12
    visible = np.flatnonzero(np.count_nonzero(foreground, axis=1) > width * .05)
    if not len(visible):
        raise ValueError('No reliable profile silhouette on the background')
    edges = []
    for row in rows:
        if not np.isfinite(row) or not 0 < row < 1:
            raise ValueError('Profile rows must use normalized image heights')
        y = int(np.clip(row * height, 2, height - 3))
        x = np.flatnonzero(foreground[y - 2:y + 3].sum(0) >= 3)
        if len(x) < width * .06 or x[0] < 2 or x[-1] > width - 3:
            raise ValueError('The profile silhouette is cropped or ambiguous')
        edges.append((x[0] / width, x[-1] / width))
    return visible[0] / height, np.asarray(edges).reshape(-1, 2)


def camera_offsets(current, observed, indices, alignment, *, profile=False):
    """Return camera-plane corrections after fitting scale and translation."""
    stable = np.array([current[key] for key in alignment], float)
    photo = np.array([observed[key] for key in alignment], float)
    if stable.shape != photo.shape or stable.shape[1:] != (2,) or len(stable) < 2:
        raise ValueError('Use corresponding camera alignment landmarks')
    # A side pose uses vertical distances for scale. Its photographed nose
    # depth must not determine the camera scale or its own correction.
    dims = [1] if profile else [0, 1]
    centered = photo[:, dims] - photo[:, dims].mean(0)
    denominator = np.sum(centered**2)
    if denominator < 1e-8:
        raise ValueError('Photo camera anchors are too close')
    scale = np.sum(centered * (stable[:, dims] - stable[:, dims].mean(0))) / denominator
    if not .35 <= scale <= 2.8:
        raise ValueError('Review the photo crop and viewing direction')
    translation = np.median(stable - photo*scale, axis=0)
    residual = np.array([observed[key] for key in indices], float)*scale + translation
    residual -= np.array([current[key] for key in indices], float)
    if not np.isfinite(residual).all():
        raise ValueError('Photo landmarks must be finite')
    if profile:
        residual[:, 1] = 0
    return residual, float(scale)


def guided_displacement(points, controls, offsets, *, radius=.022, maximum=.004):
    """Spread local image-plane changes while limiting drift from the source."""
    controls = geometry.points(controls)
    offsets = geometry.points(offsets)
    if controls.shape != offsets.shape or not 0 < maximum <= radius*.5:
        raise ValueError('Use bounded displacements for corresponding surface anchors')
    length = np.linalg.norm(offsets, axis=1)
    targets = controls + offsets*np.minimum(1,maximum/np.maximum(length,1e-10))[:,None]
    fitted, report = geometry.conditioned_rbf_displacement(points,controls,targets,radius)
    delta = fitted-points
    magnitude = np.linalg.norm(delta,axis=1)
    delta *= np.minimum(1, maximum/np.maximum(magnitude,1e-10))[:,None]
    report.update(method='BOUNDED_MESH_PHOTO_LANDMARKS',maximum=float(np.linalg.norm(delta,axis=1).max()))
    return delta,report


def fuse_canonical_surface(base, candidate, confidence, *, limit, reject):
    """Blend two vertex-corresponding wraps and attenuate large disagreements."""
    base = geometry.points(base)
    candidate = geometry.points(candidate)
    confidence = np.asarray(confidence, dtype=float)
    if (base.shape != candidate.shape or confidence.shape != (len(base),)
            or not np.isfinite(confidence).all() or not 0 < limit < reject):
        raise ValueError('Supply corresponding wraps, finite confidence and ordered distance limits')
    delta = candidate - base
    distance = np.linalg.norm(delta, axis=1)
    reliability = np.clip((reject - distance) / (reject - limit), 0., 1.)
    reliability = reliability * reliability * (3. - 2. * reliability)
    weight = np.clip(confidence, 0., 1.) * reliability
    cap = np.minimum(1., limit / np.maximum(distance, 1e-12))
    result = base + delta * (weight * cap)[:, None]
    return result, {'transferred_vertices': int(np.count_nonzero(weight > .02)),
                    'rejected_outliers': int(np.count_nonzero(distance >= reject)),
                    'maximum_transfer': float(np.linalg.norm(result - base, axis=1).max())}


def register_canonical_region(base, candidate, anchors, *, retained=.8):
    """Fit a similarity in a supported region of two corresponding head meshes."""
    base = geometry.points(base)
    candidate = geometry.points(candidate)
    anchors = np.asarray(anchors, dtype=bool)
    if (base.shape != candidate.shape or anchors.shape != (len(base),)
            or anchors.sum() < 40 or not .6 <= retained <= 1.):
        raise ValueError('Register two native wraps using a distributed set of reliable anchors')
    original = np.flatnonzero(anchors)
    selected = original
    for _ in range(4):
        rotation, scale, translation = geometry.similarity(candidate[selected], base[selected])
        residual = np.linalg.norm(candidate[original] @ rotation * scale + translation - base[original], axis=1)
        selected = original[residual <= np.quantile(residual, retained)]
    return rotation, scale, translation, {
        'anchors': int(len(original)), 'scale': scale,
        'median_residual': float(np.median(residual)),
        'retained_residual': float(np.quantile(residual, retained)),
    }


def observed_surface_controls(current, source, indices, camera, extent, current_hit, source_hit,
                              *, depth_limit, separation):
    """Pair named landmarks by camera ray and retain reliable scanned depth.

    The hit callables return a world point and normal, or None. Camera/image
    coordinates use top-down normalized pixels and an orthographic extent.
    """
    camera = np.asarray(camera, dtype=float)
    if camera.shape != (4, 4) or not np.isfinite(camera).all() or not 0 < depth_limit < extent or separation <= 0:
        raise ValueError('Use a finite orthographic camera and bounded depth tolerance')
    plane = camera[:3, :3]
    direction = -plane[:, 2]
    controls, offsets = [], []
    rejected, measured = 0, 0
    for index in indices:
        uv = np.asarray(current[index], dtype=float)
        target = np.asarray(source[index], dtype=float)
        if uv.shape != (2,) or target.shape != (2,) or not np.isfinite(np.r_[uv, target]).all():
            rejected += 1
            continue
        xy = (uv - .5) * [extent, -extent]
        target_xy = (target - .5) * [extent, -extent]
        a = current_hit(camera[:3, 3] + plane[:, :2] @ xy, direction)
        b = source_hit(camera[:3, 3] + plane[:, :2] @ target_xy, direction)
        if a is None or any(np.linalg.norm(a[0] - other) < separation for other in controls):
            rejected += 1
            continue
        offset = plane[:, :2] @ (target_xy - xy)
        if b is not None:
            depth = np.dot(b[0] - a[0], direction)
            same_surface = np.dot(a[1], b[1]) > .52 and np.dot(b[1], -direction) > .22
            if same_surface and abs(depth) <= depth_limit * 2.5:
                offset += direction * np.clip(depth, -depth_limit, depth_limit)
                measured += 1
        controls.append(np.asarray(a[0]))
        offsets.append(offset)
    return np.asarray(controls).reshape(-1, 3), np.asarray(offsets).reshape(-1, 3), {
        'landmarks': len(controls), 'depth_supported': measured, 'rejected': rejected,
    }


def normal_line_offsets(points, normals, weights, hit, *, maximum, cosine=.72):
    """Transfer skin relief along bounded normal lines on smooth outer regions."""
    points = geometry.points(points)
    normals = geometry.points(normals)
    weights = np.asarray(weights, dtype=float)
    if (points.shape != normals.shape or weights.shape != (len(points),)
            or not np.isfinite(weights).all() or np.any((weights < 0.) | (weights > 1.))
            or not np.isfinite(maximum) or maximum <= 0 or not 0 < cosine < 1):
        raise ValueError('Use a bounded smooth-surface region and one valid normal per vertex')
    offsets = np.zeros_like(points)
    supported = np.zeros(len(points), dtype=bool)
    for index in np.flatnonzero(weights > 0.):
        length = np.linalg.norm(normals[index])
        if length < 1e-10:
            continue
        direction = normals[index] / length
        match = hit(points[index] + direction * maximum, -direction)
        if match is None:
            continue
        distance = np.dot(match[0] - points[index], direction)
        if abs(distance) > maximum or np.dot(match[1], direction) < cosine:
            continue
        offsets[index] = direction * distance * weights[index]
        supported[index] = True
    return offsets, supported


def visible_depth_offsets(points, normals, weights, direction, reference_hit, scan_hit,
                          *, reach, maximum, visibility=.00025):
    """Transfer visible relief along parallel rays, preserving image-plane positions."""
    points = geometry.points(points)
    normals = geometry.points(normals)
    weights = np.asarray(weights, dtype=float)
    direction = np.asarray(direction, dtype=float)
    if (points.shape != normals.shape or weights.shape != (len(points),)
            or direction.shape != (3,) or not np.isfinite(direction).all()
            or np.linalg.norm(direction) < 1e-8 or not np.isfinite(weights).all()
            or np.any((weights < 0.) | (weights > 1.))
            or not 0 < visibility < maximum < reach):
        raise ValueError('Use corresponding surfaces and bounded visible depth rays')
    direction /= np.linalg.norm(direction)
    facing = normals @ direction
    output = np.zeros_like(points)
    supported = np.zeros(len(points), dtype=bool)
    for index in np.flatnonzero((weights > 0.) & (facing > .22)):
        point = points[index]
        origin = point + direction * reach
        old = reference_hit(origin, -direction)
        if old is None or abs(np.dot(old[0] - point, direction)) > visibility:
            continue
        new = scan_hit(origin, -direction)
        if new is None or np.dot(new[1], direction) < .20:
            continue
        depth = np.dot(new[0] - point, direction)
        if abs(depth) > maximum:
            continue
        confidence = np.clip((facing[index] - .22) / .36, 0., 1.)
        output[index] = direction * depth * confidence * weights[index]
        supported[index] = True
    return output, supported


def radial_surface_offsets(points, center, weights, hit, *, reach, maximum):
    """Fit a convex scan envelope from an interior center and a bounded ray."""
    points = geometry.points(points)
    center = np.asarray(center, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if (center.shape != (3,) or not np.isfinite(center).all() or weights.shape != (len(points),)
            or not np.isfinite(weights).all() or np.any((weights < 0.) | (weights > 1.))
            or not np.isfinite(reach) or not 0 < maximum < reach):
        raise ValueError('Use a finite interior center, bounded fit weights and ray reach')
    offsets = np.zeros_like(points)
    supported = np.zeros(len(points), dtype=bool)
    for index in np.flatnonzero(weights > 0.):
        radial = points[index] - center
        radius = np.linalg.norm(radial)
        if not 1e-8 < radius < reach:
            continue
        direction = radial / radius
        match = hit(center + direction * reach, -direction)
        if match is None or np.dot(match[1], direction) < .37:
            continue
        after = np.dot(match[0] - center, direction)
        distance = after - radius
        if after <= 0. or abs(distance) > maximum * 1.5:
            continue
        offsets[index] = direction * np.clip(distance, -maximum, maximum) * weights[index]
        supported[index] = True
    return offsets, supported


def smooth_radial_field(points, center, weights, observations, supported, *, maximum, degree=4):
    """Continue a measured radial displacement smoothly over an outer shell."""
    points = geometry.points(points)
    observations = geometry.points(observations)
    center = np.asarray(center, dtype=float)
    weights = np.asarray(weights, dtype=float)
    supported = np.asarray(supported, dtype=bool)
    if (center.shape != (3,) or observations.shape != points.shape
            or weights.shape != (len(points),) or supported.shape != weights.shape
            or not np.isfinite(center).all() or not np.isfinite(weights).all()
            or np.any((weights < 0.) | (weights > 1.))
            or not np.isfinite(maximum) or maximum <= 0 or not 2 <= degree <= 5):
        raise ValueError('Use corresponding observations and a bounded radial fit')
    radial = points - center
    direction = radial / np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-9)
    x, y, z = direction.T
    powers = [(i, j, k) for i in range(degree + 1) for j in range(degree + 1 - i)
              for k in range(degree + 1 - i - j)]
    basis = np.column_stack([x**i * y**j * z**k for i, j, k in powers])
    valid = supported & (weights > .22)
    if np.count_nonzero(valid) < 3 * len(powers):
        raise ValueError('The scan does not cover enough of the requested shell')
    evidence = basis[valid]
    observed = np.einsum('ij,ij->i', observations[valid], direction[valid]) / weights[valid]
    confidence = weights[valid].copy()
    penalty = np.diag([.012 + .025 * (i + j + k)**2 for i, j, k in powers])
    for _ in range(3):
        lhs = evidence.T @ (evidence * confidence[:, None]) + penalty
        solution = np.linalg.solve(lhs, evidence.T @ (confidence * observed))
        residual = abs(evidence @ solution - observed)
        tolerance = max(float(np.median(residual)) * 3., maximum * .08)
        confidence = weights[valid] * np.minimum(1., tolerance / np.maximum(residual, 1e-10))
    radii = np.clip(basis @ solution, -maximum, maximum)
    return direction * (radii * weights)[:, None]


def monotone_depth_resize(depth, anchor, scale, transition):
    """Resize the rear of each slice while preserving depth order and the anchor."""
    depth = np.asarray(depth, dtype=float)
    scale = np.asarray(scale, dtype=float)
    if (not np.isfinite(depth).all() or not np.isfinite(scale).all()
            or np.any(scale <= 0.) or not np.isfinite(anchor)
            or not np.isfinite(transition) or transition <= 0.):
        raise ValueError('Depth resizing needs positive scales and a finite transition')
    rear = np.maximum(depth - anchor, 0.)
    blend = np.where(rear < transition, rear * rear / (2. * transition),
                     rear - transition / 2.)
    return depth + (scale - 1.) * blend


def retain_exportable_triangles(base, candidate, triangles, weld, centimeters_per_unit):
    """Attenuate the welded vertices of triangles below Unreal's area floor."""
    base, candidate = geometry.points(base), geometry.points(candidate)
    triangles = np.asarray(triangles, dtype=int)
    weld = np.asarray(weld, dtype=int)
    if base.shape != candidate.shape or weld.shape != (len(base),) or not 0 < centimeters_per_unit:
        raise ValueError('Use corresponding surface vertices and a positive scene scale')

    def areas(points):
        positions = np.asarray(points * centimeters_per_unit, dtype=np.float32)[triangles]
        a, b = positions[:, 1] - positions[:, 0], positions[:, 2] - positions[:, 0]
        return np.linalg.norm(np.cross(a, b), axis=1) * .5

    baseline = areas(base) > 1e-6
    weights = np.ones(int(weld.max()) + 1)
    offset = candidate - base
    result = candidate
    for step in range(12):
        small = baseline & (areas(result) <= 1e-6)
        if not small.any():
            return result, int(np.count_nonzero(weights < 1.))
        affected = np.unique(weld[triangles[small]])
        weights[affected] *= .5 if step < 8 else 0.
        result = base + offset * weights[weld, None]
    if np.any(baseline & (areas(result) <= 1e-6)):
        raise ValueError('Could not repair small triangles without changing the accepted fit')
    return result, int(np.count_nonzero(weights < 1.))


def apply_landmarks(context, controls, offsets, *, layer='Mesh Photo Landmarks',
                    radius_mm=22., maximum_mm=4., influence=None):
    """Apply reviewed camera-plane offsets to the fitted head as a shape key.

    Controls and offsets use Blender world coordinates. The caller supplies
    photo/mesh correspondence, so a photo cannot silently replace the mesh
    source or use ambiguous eye or mouth landmarks.
    """
    from . import mesh_ops, native_feature_restore, workflow
    settings = context.scene.cm_settings
    head = settings.result
    mesh_ops.check_mesh(head, 'Fitted head')
    if mesh_ops.topology(head) != mesh_ops.topology(settings.template):
        raise ValueError('Photo guidance needs the original MetaHuman head topology')
    scale = context.scene.unit_settings.scale_length
    if scale <= 0 or not 0 < maximum_mm <= 6:
        raise ValueError('Use bounded photo guidance of up to six millimeters')
    current = mesh_ops.evaluated_coordinates(context,head)
    delta,report = guided_displacement(current,controls,offsets,radius=radius_mm/(1000*scale),maximum=maximum_mm/(1000*scale))
    weld,physical = native_feature_restore._physical_correspondence(settings.template)
    if influence is not None:
        influence = np.asarray(influence, dtype=float)
        if (influence.shape != (len(current),) or not np.isfinite(influence).all()
                or np.any((influence < 0.) | (influence > 1.))):
            raise ValueError('Supply one bounded influence weight per head vertex')
        shared = np.ones(int(weld.max()) + 1)
        np.minimum.at(shared, weld, influence)
        delta *= shared[weld, None]
    ring = workflow.neck_ring(head)
    locked = np.isin(weld,weld[ring])
    target = current+physical(delta)
    target[locked] = current[locked]
    head.data.calc_loop_triangles()
    triangles = np.asarray([triangle.vertices[:] for triangle in head.data.loop_triangles],int)
    guard = geometry.SurfaceStepGuard(current,triangles,weld)
    candidate = current.copy()
    for fraction in (.2,.4,.6,.8,1.):
        candidate = guard.limit(candidate,current+(target-current)*fraction)
    candidate, area_limited = retain_exportable_triangles(current, candidate, triangles, weld, scale * 100.)
    mesh_ops.validate_fit_triangles(context,head,current,candidate)
    workflow.key_from_world(head,layer,candidate)
    report.update(applied_maximum_mm=float(np.linalg.norm(candidate-current,axis=1).max()*1000*scale),
                  neck_boundary_maximum_mm=float(np.linalg.norm(candidate[locked]-current[locked],axis=1).max()*1000*scale),
                  limited_vertices=guard.limited_vertices, area_limited_vertices=area_limited)
    return report
