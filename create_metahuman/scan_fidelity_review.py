"""Blender entry point for deterministic comparison with the aligned scan."""
import json
import os
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

from . import map_provenance, mesh_ops as mesh, native_feature_restore, scan_fidelity, wrap_interiors


REGIONS = (
    ('brow', ('brow', 'forehead')),
    ('eyelid rims', ('eyelid', 'eyecorner')),
    ('nose', ('nose', 'nasal', 'nostril')),
    ('lips', ('lip',)),
    ('cheeks', ('cheek', 'zygoma')),
    ('jaw', ('jaw', 'chin')),
)


def measurement(context, *, refresh_witness=False):
    settings, features = context.scene.cm_settings, context.scene.cm_features
    head, template, source = settings.result, settings.template, settings.source
    for obj, name in ((head, 'Wrapped head'), (template, 'Head template'), (source, 'Aligned scan')):
        mesh.check_mesh(obj, name)
    if settings.part == 'BODY' or mesh.topology(head) != mesh.topology(template):
        raise ValueError('Use the neutral MetaHuman head with its native vertex correspondence')
    if context.mode != 'OBJECT' or features.expression_active:
        raise ValueError('Return to the neutral head in Object Mode before measuring')
    eyes = [getattr(features, name) for name in ('eye_left', 'eye_right')]
    if not all(eyes):
        raise ValueError('Load both fitted eye meshes to establish the face measurement frame')
    centers = np.array([mesh.evaluated_coordinates(context, eye).mean(0) for eye in eyes])
    center = centers.mean(0)
    scale = np.linalg.norm(centers[0] - centers[1]) / .064
    if not .25 < scale < 5.:
        raise ValueError('Review the face scale and eye placement before measuring')
    yaw = {'-Y': 0., 'X': 90., 'Y': 180., '-X': -90.}[features.front_axis]
    stamp = json.dumps((1, map_provenance.mesh_digest(context, source), mesh.topology(template), yaw))
    project = (Path(bpy.path.abspath(settings.project_dir)) if settings.project_dir
               else Path(bpy.data.filepath).parent if bpy.data.filepath else None)
    path = (project / 'Review' / f'ScanFidelityWitness-{sha256(stamp.encode()).hexdigest()[:16]}.npz'
            if project is not None else None)
    stored = None
    if path and path.is_file() and not refresh_witness:
        try:
            with np.load(path, allow_pickle=False) as archive:
                if str(archive['stamp']) == stamp:
                    fields = {name: archive[name] for name in
                              ('center', 'scale', 'source_depth', 'masks', 'origins', 'directions')}
                    shape = fields['source_depth'].shape
                    if (len(shape) == 3 and shape[0] == 3 and fields['masks'].shape == shape
                            and fields['origins'].shape == (3, shape[1] * shape[2], 3)
                            and fields['directions'].shape == (3, 3) and fields['center'].shape == (3,)
                            and np.isfinite(fields['center']).all() and fields['scale'].ndim == 0
                            and .25 < float(fields['scale']) < 5.):
                        stored = fields
        except (OSError, ValueError, KeyError):
            stored = None
    if stored is not None:
        center, scale = stored['center'], float(stored['scale'])
    interval = .00135 * scale
    horizontal = np.arange(-.095 * scale, .098 * scale, interval)
    vertical = np.arange(-.112 * scale, .101 * scale, interval)
    shape = len(vertical), len(horizontal)

    def depth(tree, origins, direction, mask=None):
        result = np.full(len(origins), np.nan)
        direction = np.asarray(direction)
        ray = Vector(-direction)
        ids = range(len(origins)) if mask is None else np.flatnonzero(mask)
        for index in ids:
            point, normal, _, _ = tree.ray_cast(Vector(origins[index]), ray, .34 * scale)
            if point is not None and np.dot(normal, direction) > .12:
                result[index] = np.dot(np.asarray(point) - center, direction)
        return result.reshape(shape)

    angles = (yaw, yaw - 32., yaw + 32.)
    if stored is None:
        forward = np.array((np.sin(np.radians(yaw)), -np.cos(np.radians(yaw)), 0.))
        points = mesh.evaluated_coordinates(context, head)
        relative = (points - center) / scale
        support = []
        for _, joints in REGIONS:
            try:
                support.append(native_feature_restore.joint_region_weights(template, joints))
            except ValueError:
                support.append(np.zeros(len(points)))
        support = np.column_stack(support)
        support[:, 0] *= relative[:, 2] > .008
        support[:, 3] *= relative[:, 2] < -.037
        support[:, 5] *= relative[:, 2] < -.056
        labels = support.argmax(1) + 1
        labels[(support.max(1) < .055) | wrap_interiors.mouth_mask(head) |
               (relative @ forward < -.033) | (relative[:, 2] < -.112) | (relative[:, 2] > .096)] = 0

        search = KDTree(len(points))
        for index, point in enumerate(points):
            search.insert(Vector(point), index)
        search.balance()

        def classify(positions):
            result = np.zeros(len(positions), dtype=np.uint8)
            for index, point in enumerate(positions):
                _, vertex, distance = search.find(Vector(point))
                if distance <= .009 * scale:
                    result[index] = labels[vertex]
            return result

        native = mesh.source_bvh(context, head)
        scan = mesh.source_bvh(context, source)

        def samples(origins, direction):
            return depth(scan, origins, direction), depth(native, origins, direction)

        views = scan_fidelity.freeze_witness(center, horizontal, vertical, angles, samples, classify,
                                             reach=.26 * scale)
        if path and any(view['valid'].any() for view in views):
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temporary = Path(stream.name)
                try:
                    np.savez_compressed(stream, stamp=stamp, center=center, scale=scale,
                                        source_depth=[v['source_depth'] for v in views],
                                        masks=[v['masks'] for v in views], origins=[v['origins'] for v in views],
                                        directions=[v['direction'] for v in views])
                except BaseException:
                    stream.close()
                    temporary.unlink(missing_ok=True)
                    raise
            try:
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
    else:
        views = [dict(source_depth=reference, masks=labels, origins=origins,
                      direction=direction, valid=labels.ravel() > 0)
                 for reference, labels, origins, direction in
                 zip(stored['source_depth'], stored['masks'], stored['origins'], stored['directions'])]
    if not any(view['valid'].any() for view in views):
        raise ValueError('The aligned scan and head do not share visible anatomical regions')
    header = dict(source=source.name, head=head.name, grid_spacing_mm=interval * 1000.,
                  sample_count=sum(int(view['valid'].sum()) for view in views), view_directions_degrees=angles)
    return header, center, horizontal, vertical, views, depth


def named(metrics):
    return {REGIONS[index - 1][0]: entry for index, entry in metrics.items()}


def native_crossing_audit(context, head, template, center, forward, face_scale):
    """Count existing exterior crossings separately from fit-score regressions."""
    from . import eye_fit_jobs, region_projection

    points = mesh.evaluated_coordinates(context, head)
    exterior = ~wrap_interiors.mouth_mask(head)
    for part in eye_fit_jobs._caps(head):
        exterior[part] = False
    weld, _ = native_feature_restore._physical_correspondence(template)
    head.data.calc_loop_triangles()
    triangles = np.empty((len(head.data.loop_triangles), 3), dtype=np.int32)
    head.data.loop_triangles.foreach_get('vertices', triangles.ravel())
    triangles = triangles[np.all(exterior[triangles], axis=1)]
    pairs = region_projection.crossings(points, triangles, weld, pairs=True)
    lower = 0
    if pairs:
        contact = (points[triangles[np.asarray(sorted(pairs), dtype=int)]].mean(axis=2) - center) / face_scale
        horizontal = np.array((-forward[1], forward[0], 0.))
        height = contact[:, :, 2]
        near_jaw = ((height >= -.149) & (height <= -.081) & (abs(contact @ horizontal) < .080)
                    & (contact @ forward > -.145))
        lower = int(np.count_nonzero(np.any(near_jaw, axis=1)))
    return dict(exterior_crossings=len(pairs), jaw_and_upper_neck_crossings=lower)


def inspect(context, *, refresh_witness=False):
    result, center, _, _, views, depth = measurement(context, refresh_witness=refresh_witness)
    witnesses = [(view['source_depth'], view['masks']) for view in views]

    def measure(obj):
        tree = mesh.source_bvh(context, obj)
        return named(scan_fidelity.measure(witnesses, [
            depth(tree, view['origins'], view['direction'], view['valid']) for view in views]))

    settings = context.scene.cm_settings
    result['base'] = measure(settings.result)
    result['native_surface'] = native_crossing_audit(
        context, settings.result, settings.template, center, views[0]['direction'],
        result['grid_spacing_mm'] / 1.35)
    if settings.detail:
        result['sculpt'] = dict(name=settings.detail.name, regions=measure(settings.detail))
    return result


def write_report(name, result):
    output = bpy.data.texts.get(name) or bpy.data.texts.new(name)
    output.clear()
    output.write(json.dumps(result, indent=2))


class CM_OT_inspect_scan_fidelity(bpy.types.Operator):
    bl_idname = 'cm.inspect_scan_fidelity'
    bl_label = 'Measure Scan Fidelity'
    bl_description = 'Compare visible scan depth and relief by anatomical region on fixed rays'
    refresh_witness: bpy.props.BoolProperty(
        name='Capture New Witness',
        description='Rebuild the measurement frame and anatomical ray labels from the current neutral head',
        default=False,
    )

    def execute(self, context):
        try:
            result = inspect(context, refresh_witness=self.refresh_witness)
        except (RuntimeError, ValueError, OSError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        write_report('Scan Fidelity', result)
        self.report({'INFO'}, f"Measured {result['sample_count']:,} scan rays. Open Scan Fidelity in the Text Editor.")
        return {'FINISHED'}


def refine(context, *, rounds=8):
    from . import head_volume_fit, region_projection, regional_scan, scan_projection, workflow

    settings, features = context.scene.cm_settings, context.scene.cm_features
    obj = settings.detail
    scan_projection.check(obj)
    if obj.get('cm_scan_regions') or scan_projection.dirty(obj, features):
        raise ValueError('Generate a current whole-head scan layer before refining its measured fit')
    layer = obj.data.shape_keys.key_blocks['Scan Detail']
    if (abs(layer.value - 1.) > 1e-6 or abs(settings.detail_strength - 1.) > 1e-6
            or layer.mute or layer.vertex_group):
        raise ValueError('Set the pending Scan Detail layer to full strength before refining')
    report, center, horizontal, vertical, views, cast = measurement(context)
    witnesses = [(view['source_depth'], view['masks']) for view in views]
    source_surface = mesh.source_bvh(context, settings.source)
    step = horizontal[1] - horizontal[0]
    matrix = np.asarray(obj.matrix_world, dtype=float)
    basis = scan_projection.key_points(obj.data.shape_keys.key_blocks['Basis']).astype(float)
    local = scan_projection.key_points(layer).astype(float)
    rest = basis @ matrix[:3, :3].T + matrix[:3, 3]
    current = local @ matrix[:3, :3].T + matrix[:3, 3]
    _, weld = np.unique(np.rint(rest / 2e-7).astype(np.int64), axis=0, return_inverse=True)
    count = np.bincount(weld)
    obj.data.calc_loop_triangles()
    faces = np.empty((len(obj.data.loop_triangles), 3), dtype=np.int32)
    obj.data.loop_triangles.foreach_get('vertices', faces.ravel())
    edges = np.empty((len(obj.data.edges), 2), dtype=np.int32)
    obj.data.edges.foreach_get('vertices', edges.ravel())
    edges = weld[edges]
    triangles = faces.tolist()
    strength = 1 - mesh.pin_weights(obj)
    if features.use_detail_mask:
        strength *= workflow.group_weights(obj, 'CM_DetailMask', default=1)
    strength *= np.clip((rest[:, 2] - rest[:, 2].min()) /
                        max(np.ptp(rest[:, 2]) * features.neck_fade, 1e-9), 0, 1)
    capacity = np.ones(len(count))
    np.minimum.at(capacity, weld, strength)
    alpha = np.ones(len(rest))

    def average(points):
        return np.column_stack([np.bincount(weld, weights=axis) / count for axis in points.T])

    def score(points):
        tree = BVHTree.FromPolygons(points.tolist(), triangles, all_triangles=True)
        images = [cast(tree, v['origins'], v['direction'], v['valid']) for v in views]
        return scan_fidelity.measure(witnesses, images), images

    metrics, images = score(current)
    initial = metrics
    report['before'] = named(metrics)
    report['rounds'] = []
    visited = set()
    improved_in_sweep = False
    for _ in range(rounds):
        priorities = scan_fidelity.regional_priority(metrics, visited)
        if not priorities and improved_in_sweep:
            visited.clear()
            improved_in_sweep = False
            priorities = scan_fidelity.regional_priority(metrics)
        if not priorities:
            break
        focus = priorities[0]
        visited.add(focus)
        points = average(current)
        normals = average(region_projection.normals(current, faces))
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
        offset, supported, distant = scan_fidelity.surface_residual(
            points - center, normals, views, images, horizontal, vertical, focus)
        # Disconnected ray hits in a grazing view do not define a useful motion.
        # Use a normal-compatible nearby point on the scan in that case.
        nearest_samples = 0
        for index in np.flatnonzero(distant & ~supported & (capacity > 0)):
            hit, normal, _, distance = source_surface.find_nearest(Vector(points[index]), 6 * step)
            if hit is not None and distance > .45 * step and np.dot(normal, normals[index]) > .70:
                depth = np.dot(np.asarray(hit) - points[index], normals[index])
                offset[index] = normals[index] * np.clip(depth, -1.2 * step, 1.2 * step)
                supported[index] = True
                nearest_samples += 1
        offset = head_volume_fit.limit_relief_gradient(
            points, offset * capacity[:, None], edges, ~supported | (capacity <= 0), slope=.38, iterations=12)
        active = np.any((np.linalg.norm(offset[weld], axis=1) > 1e-11)[faces], axis=1)
        stage = dict(region=REGIONS[focus - 1][0], accepted=False,
                     normal_compatible_samples=nearest_samples, trials=[])
        report['rounds'].append(stage)
        if not active.any():
            stage['reason'] = 'No supported visible residual'
            continue
        contacts = None
        for gain in (.60, .31):
            motion = offset * gain
            for attempt in range(5):
                try:
                    proposed, visible, _ = regional_scan.limit_projection(
                        local, mesh.to_local(obj, current + motion[weld]), basis, matrix, alpha, faces, weld)
                except ValueError as exc:
                    stage['trials'].append(dict(gain=gain, topology_error=str(exc)))
                    break
                measured, candidate_images = score(visible)
                failures = scan_fidelity.gate_failures(metrics, measured, focus, neighbor_margin=.045)
                if any(measured[region]['coverage'] < original['coverage'] - .005
                       for region, original in initial.items()):
                    failures['coverage'] = 'Cumulative ray coverage dropped below the starting fit'
                if not failures and sum(v['score'] for v in measured.values()) >= sum(
                        v['score'] for v in metrics.values()):
                    failures = {'overall': 'Combined facial error did not improve'}
                if not failures and any(measured[region]['excess_depth_step_rms_mm']
                                        > previous['excess_depth_step_rms_mm'] + .05
                                        for region, previous in metrics.items()):
                    failures = {'relief': 'A facial region gained depth steps absent in the scan'}
                if failures:
                    stage['trials'].append(dict(gain=gain, failures=failures))
                    break
                if contacts is None:
                    contacts = region_projection.crossings(current, faces, weld, pairs=True, active_faces=active)
                new = region_projection.crossings(visible, faces, weld, pairs=True, active_faces=active) - contacts
                if not new:
                    stage['trials'].append(dict(gain=gain, new_intersections=0))
                    metrics, images = measured, candidate_images
                    local, current = proposed, visible
                    stage['accepted'] = True
                    improved_in_sweep = True
                    break
                blocked = np.unique(weld[faces[np.asarray(sorted(new), dtype=int)]])
                if attempt >= 2:
                    adjacent = edges[np.any(np.isin(edges, blocked), axis=1)]
                    blocked = np.union1d(blocked, adjacent)
                motion[blocked] *= .25 if attempt < 2 else 0.
            else:
                stage['trials'].append(dict(gain=gain, new_intersections=len(new)))
            if stage['accepted']:
                break
    report['after'] = named(metrics)
    if any(stage['accepted'] for stage in report['rounds']):
        scan_projection.commit(settings, features, obj, local)
    return report


class CM_OT_refine_scan_fidelity(bpy.types.Operator):
    bl_idname = 'cm.refine_scan_fidelity'
    bl_label = 'Refine Measured Scan Detail'
    bl_description = 'Iterate scan corrections on the pending layer using fixed measurements and topology checks'
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        from . import scan_projection
        settings, features = context.scene.cm_settings, context.scene.cm_features
        return (context.mode == 'OBJECT' and settings.part != 'BODY' and bool(settings.source)
                and not features.expression_active and scan_projection.editable(settings.detail))

    def execute(self, context):
        try:
            result = refine(context)
        except (RuntimeError, ValueError, OSError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        write_report('Scan Fidelity Refinement', result)
        accepted = sum(stage['accepted'] for stage in result['rounds'])
        self.report({'INFO'}, f'Accepted {accepted} scan corrections. See Scan Fidelity Refinement in the Text Editor.')
        return {'FINISHED'}


CLASSES = (CM_OT_inspect_scan_fidelity, CM_OT_refine_scan_fidelity)
