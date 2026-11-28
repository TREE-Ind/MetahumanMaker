"""Blender and agent entry point for independently sourced heads and bodies."""
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import bpy
import numpy as np

from . import anatomy, geometry, mesh_ops as mesh, setup_paths, workflow


def _triangles(obj):
    obj.data.calc_loop_triangles()
    values = np.empty((len(obj.data.loop_triangles), 3), dtype=np.int32)
    obj.data.loop_triangles.foreach_get('vertices', values.ravel())
    return values


def _scan_surface(context, obj):
    evaluated = obj.evaluated_get(context.evaluated_depsgraph_get())
    data = evaluated.to_mesh()
    try:
        points = np.empty((len(data.vertices), 3), dtype=np.float32)
        data.vertices.foreach_get('co', points.ravel())
        matrix = np.asarray(evaluated.matrix_world, dtype=float)
        data.calc_loop_triangles()
        triangles = np.empty((len(data.loop_triangles), 3), dtype=np.int32)
        data.loop_triangles.foreach_get('vertices', triangles.ravel())
        return points @ matrix[:3, :3].T + matrix[:3, 3], triangles
    finally:
        evaluated.to_mesh_clear()


def stitch_rear_shading(context, job):
    """Share shading normals across split rear-neck vertices in Blender."""
    head = job['objects'][0]
    data = job['data']
    start = data['points'][:int(data['split'])]
    x, y, z = start.T
    rear = (abs(x)<.060) & (y<-.115) & (z>-.198) & (z<-.088) & data['exterior'][:len(start)]
    families = data['weld'][:len(start)]
    counts = np.bincount(families)
    ids = np.flatnonzero(rear & (counts[families]>1))
    if not len(ids):
        return 0

    name = 'CM Rear Neck Seam Normals'
    helper = head.get('cm_rear_neck_normals')
    modifier = head.modifiers.get(name)
    if (helper and helper.get('cm_rear_neck_owner')!=head
            or modifier and (modifier.type!='DATA_TRANSFER' or modifier.object!=helper)):
        raise ValueError('Rear neck shading helper ownership changed')
    group = head.vertex_groups.get(name)
    if group and not helper:
        raise ValueError('Rear neck shading group name is already in use')

    bm = head.data
    positions = mesh.to_local(head, mesh.evaluated_coordinates(context, head))
    tris = _triangles(head)
    corners = positions[tris]
    area = np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0])
    average = np.zeros((len(counts), 3))
    for face_corner in tris.T:
        np.add.at(average, families[face_corner], area)
    loops = np.empty(len(bm.loops), dtype=np.int32)
    bm.loops.foreach_get('vertex_index', loops)
    normals = average[families[loops]]
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals /= np.maximum(lengths, 1e-12)
    shading = bpy.data.meshes.new(name)
    try:
        shading.from_pydata(positions, [], [p.vertices[:] for p in bm.polygons])
        smooth = np.empty(len(bm.polygons), dtype=bool)
        bm.polygons.foreach_get('use_smooth', smooth)
        shading.polygons.foreach_set('use_smooth', smooth)
        shading.normals_split_custom_set(normals)
        shading.update()
    except BaseException:
        bpy.data.meshes.remove(shading)
        raise
    if helper:
        old = helper.data
        helper.data = shading
        if not old.users:
            bpy.data.meshes.remove(old)
        if group:
            group.remove(list(range(len(start))))
    else:
        helper = bpy.data.objects.new(name, shading)
        context.scene.collection.objects.link(helper)
        helper['cm_rear_neck_owner'] = head
        head['cm_rear_neck_normals'] = helper
    group = group if group is not None else head.vertex_groups.new(name=name)
    helper.matrix_world = head.matrix_world
    helper.hide_render = True
    helper.hide_select = True
    helper.hide_set(True)
    group.add(ids.tolist(), 1., 'REPLACE')
    modifier = modifier or head.modifiers.new(name, 'DATA_TRANSFER')
    modifier.object = helper
    modifier.use_loop_data = True
    modifier.data_types_loops = {'CUSTOM_NORMAL'}
    modifier.loop_mapping = 'TOPOLOGY'
    modifier.vertex_group = group.name
    context.view_layer.update()
    return len(ids)


def _body_labels(template):
    names = {}
    groups = (('upperarm', 'upper arm'), ('lowerarm', 'forearm'), ('thigh', 'thigh'),
              ('calf', 'lower leg'), ('foot', 'foot'), ('ball', 'foot'))
    fingers = ('hand', 'index', 'middle', 'ring', 'pinky', 'thumb')
    for group in template.vertex_groups:
        base, _, side = group.name.lower().rpartition('_')
        if side not in ('l', 'r'):
            continue
        label = next((name for prefix, name in groups if base.startswith(prefix)), '')
        if base.startswith(fingers):
            label = 'hand'
        if label:
            names[group.index] = ('left ' if side == 'l' else 'right ') + label
    labels = []
    for vertex in template.data.vertices:
        dominant = max(vertex.groups, key=lambda g: g.weight, default=None)
        labels.append(names.get(dominant.group, 'torso') if dominant else 'torso')
    return np.asarray(labels)


def extremity_weights(template, part):
    anchor, proximal, digits = (
        ('hand_', 'lowerarm_', ('thumb_', 'index_', 'middle_', 'ring_', 'pinky_')) if part == 'hand'
        else ('foot_', 'calf_', ('ball_', 'toe_')))
    group_columns = {}
    for group in template.vertex_groups:
        name = group.name.lower()
        if name[-2:] not in ('_l', '_r'):
            continue
        side = int(name.endswith('_r'))
        if name.startswith(anchor):
            group_columns[group.index] = (side, (0, 1))
        elif name.startswith(digits):
            group_columns[group.index] = (side, (0,))
        elif name.startswith(proximal):
            group_columns[group.index] = (side, (2,))
    result = np.zeros((2, len(template.data.vertices), 3))
    for vertex in template.data.vertices:
        for group in vertex.groups:
            if group.group in group_columns:
                side, columns = group_columns[group.group]
                for column in columns:
                    result[side, vertex.index, column] += group.weight
    return np.clip(result, 0, 1)


def prepare(context, source):
    from . import eye_fit_jobs, wrap_interiors

    scene = context.scene
    s, f = scene.cm_settings, scene.cm_features
    if (s.part != 'FULL_BODY' or context.mode != 'OBJECT' or
            f.expression_active or f.body_editing or f.full_sculpt or f.restore_editing):
        raise ValueError('Use a neutral full-body character in Object Mode')
    head, body = s.result, f.body_result
    for obj, label in ((head, 'native head'), (body, 'native body'), (source, 'aligned full-body scan'),
                       (s.template, 'head template'), (f.body_template, 'body template'),
                       (f.eye_left, 'left eye'), (f.eye_right, 'right eye')):
        mesh.check_mesh(obj, label)
    if source in (head, body, s.source):
        raise ValueError('Choose the complete aligned body scan separately from the detailed head scan')
    if mesh.topology(head) != mesh.topology(s.template) or mesh.topology(body) != mesh.topology(f.body_template):
        raise ValueError('The accepted head and body need their native template topology')
    scanned, scanned_faces = _scan_surface(context, source)
    coords = tuple(mesh.evaluated_coordinates(context, obj) for obj in (head, body)) + (scanned,)
    if len(coords[0]) != len(head.data.vertices) or len(coords[1]) != len(body.data.vertices):
        raise ValueError('Use accepted native head and body geometry without topology effects')
    eyes = np.array([mesh.evaluated_coordinates(context, eye).mean(0) for eye in (f.eye_left, f.eye_right)])
    center, scale = eyes.mean(0), float(np.linalg.norm(eyes[0] - eyes[1]) / .064)
    if not scale > 0:
        raise ValueError('Fit both native eye placements before solving the collar')
    forward = {'X': (1, 0, 0), '-X': (-1, 0, 0), 'Y': (0, 1, 0), '-Y': (0, -1, 0)}[f.front_axis]
    up = (0., 0., 1.)
    basis = np.column_stack((np.cross(forward, up), forward, up))
    normalized = tuple((arr - center) @ basis / scale for arr in coords)
    if np.ptp(normalized[2][:, 2]) < 1.05:
        raise ValueError('The selected reference must include the full body')
    hi, bi = anatomy.match_neck(coords[0], workflow.neck_ring(head), coords[1], workflow.neck_ring(body, False))
    split = len(coords[0])
    weld = geometry.coupled_vertex_families(mesh.coordinates(s.template), mesh.coordinates(f.body_template), hi, bi)
    exterior = ~wrap_interiors.mouth_mask(head)
    for cap in eye_fit_jobs._caps(head):
        exterior[cap] = False
    exterior = np.r_[exterior, np.ones(len(coords[1]), dtype=bool)]
    faces = (_triangles(head), _triangles(body), scanned_faces)
    data = dict(points=np.vstack(normalized[:2]), source=normalized[2], split=split,
                source_faces=faces[2], triangles=np.vstack((faces[0], faces[1] + split)),
                head_seam=hi, body_seam=bi, weld=weld, exterior=exterior,
                scale=scale * scene.unit_settings.scale_length, body_labels=_body_labels(f.body_template))
    return dict(scene=scene, objects=(head, body, source), face_source=s.source, coordinates=coords,
                faces=faces, data=data, center=center, scale=scale, basis=basis)


def _collar_detail_plan(context, job, plan, *, blend_relief, blend_attachment=False, clean_neck_relief=False):
    """Keep scan-sculpt relief on the face and connect the dense collar to its native edge."""
    from mathutils.kdtree import KDTree
    from . import detail_layers

    source, detail = plan['source'], plan['detail']
    if source != job['objects'][0] or not any(k.name == 'Scan Detail' for k, _ in plan['updates']):
        return None
    target = plan['target']
    matrix = np.asarray(detail.matrix_world)
    world = target @ matrix[:3, :3].T + matrix[:3, 3]
    normalized = (world - job['center']) @ job['basis'] / job['scale']
    x, y, z = normalized.T

    def taper(values, low, high):
        t = np.clip((values - low) / (high - low), 0., 1.)
        return t*t*(3. - 2.*t)

    rear = (1. - taper(y, -.105, -.066)) * (1. - taper(z, -.104, -.034))
    jaw = ((1. - taper(abs(x), .070, .089)) * taper(y, -.145, -.097)
           * (1. - taper(y, .019, .040)) * (1. - taper(z, -.094, -.077)))
    replace = np.maximum(rear, jaw)
    blocks = {key.name: points for key, points in plan['updates']}
    sculpt = blocks['Scan Detail']
    base = blocks[detail.data.shape_keys.key_blocks[0].name]
    if blend_relief:
        sculpt[:] += (base - sculpt) * replace[:, None]
    if clean_neck_relief:
        from .collar_regions import collar_head_authority

        # Old projected relief can contain scan stretch or waves from the
        # former neck. Attenuate it over the new fitted neck and collar.
        neck = (taper(z,-.303,-.222)*(1-taper(z,-.119,-.092))
                *(1-taper(abs(x),.141,.225))*(1-taper(y,-.034,.014)))
        sculpt[:] += (base-sculpt)*(.78*neck*collar_head_authority(normalized))[:,None]

    hi = job['data']['head_seam']
    edges = np.asarray(mesh.edges(source), dtype=int)
    edges = edges[np.isin(edges, hi).all(1)]
    native = mesh.evaluated_coordinates(context, source)
    samples = native[edges]
    subdivisions = 2 ** sum(detail_layers.steps_for(detail))
    amount = np.linspace(0., 1., subdivisions + 1)
    samples = (samples[:, :1] + (samples[:, 1:] - samples[:, :1]) * amount[None, :, None]).reshape(-1, 3)
    if not len(samples):
        raise ValueError('The dense collar has no matching native boundary')
    tree = KDTree(len(samples))
    for i, point in enumerate(samples):
        tree.insert(point, i)
    tree.balance()
    simple = detail_layers.surface(context, source, detail.get('cm_detail_level', 1),
                                   target_mesh=detail.data, steps=detail_layers.steps_for(detail),
                                   subdivision_type='SIMPLE')
    tolerance = max(1e-7, float(job['scale']) * 2e-6)
    search = np.flatnonzero((simple >= samples.min(0) - tolerance).all(1)
                            & (simple <= samples.max(0) + tolerance).all(1))
    mapped = [(i, sid) for i in search for _, sid, dist in [tree.find(simple[i])] if dist < tolerance]
    if len(mapped) < len(hi):
        raise ValueError('The dense collar cannot be aligned with the native boundary')
    ids, matches = np.asarray(mapped).T
    local = mesh.to_local(detail, samples[matches])
    discrepancy = float(np.linalg.norm(world[ids] - samples[matches], axis=1).max())
    if blend_attachment:
        # Spread the edge correction into the interior so snapping cannot
        # squeeze several millimeters of motion into one row of subdivisions.
        strength = float(context.scene.cm_settings.detail_strength)
        intended = base + (sculpt-base)*strength
        correction = local-intended[ids]
        edge = KDTree(len(ids))
        for index, vertex in enumerate(ids):
            edge.insert(world[vertex], index)
        edge.balance()
        radius = .018*job['scale']
        near = np.flatnonzero((world >= world[ids].min(0)-radius).all(1)
                              & (world <= world[ids].max(0)+radius).all(1))
        correction_ids = []
        offsets = []
        for vertex in near:
            nearest = edge.find_n(world[vertex], min(4, len(ids)))
            distances = np.asarray([dist for _, _, dist in nearest])
            if distances[0]>=radius:
                continue
            weights = 1/np.maximum(distances, radius*.016)**2
            offset = np.average(correction[[i for _, i, _ in nearest]], axis=0, weights=weights)
            correction_ids.append(vertex)
            offsets.append(offset*(1-taper(distances[0], 0., radius))/strength)
        sculpt[correction_ids] += np.asarray(offsets).reshape(-1, 3)
    # Snap the edge on every key so a sculpt layer cannot open it again.
    for points in (plan['mesh'], target, *blocks.values()):
        points[ids] = local
    return dict(samples=len(ids), reference_edge_correction_mm=discrepancy * 1000)


def apply(context, job, solved, *, label='Two Source Collar Fit', continuous=False, blend_relief=True,
          translate_detail=False, dense_result=None, blend_attachment=False, clean_neck_relief=False):
    from . import detail_layers, region_projection, scan_projection

    scene = context.scene
    s, f = scene.cm_settings, scene.cm_features
    head, body, source = job['objects']
    if (scene != job['scene'] or s.result != head or f.body_result != body or s.source != job['face_source']
            or context.mode != 'OBJECT' or f.expression_active):
        raise ValueError('The active character changed while the fit was running')
    for obj, coords, faces in zip((head, body), job['coordinates'], job['faces']):
        if (not np.array_equal(mesh.evaluated_coordinates(context, obj), coords)
                or not np.array_equal(_triangles(obj), faces)):
            raise ValueError('Input geometry changed while the fit was running')
    scan_points, scan_faces = _scan_surface(context, source)
    if not (np.array_equal(scan_points, job['coordinates'][2]) and np.array_equal(scan_faces, job['faces'][2])):
        raise ValueError('The full-body source changed while the fit was running')
    data = job['data']
    if solved.shape != data['points'].shape or not np.isfinite(solved).all():
        raise ValueError('The collar worker returned invalid vertex positions')
    if dense_result is not None:
        detail, coords, triangles = job['detail_surface']
        if (s.detail != detail or not np.array_equal(coords, mesh.evaluated_coordinates(context, detail))
                or not np.array_equal(triangles, _triangles(detail)) or dense_result.shape != coords.shape
                or not np.isfinite(dense_result).all()):
            raise ValueError('The projected jaw sculpt changed while the fit was running')
        scan_projection.check(detail)
    original = np.vstack(job['coordinates'][:2])
    delta = solved - data['points']
    world_motion = (delta @ job['basis'].T) * job['scale']
    desired = original + world_motion
    split, hi, bi = int(data['split']), data['head_seam'], data['body_seam']
    if np.linalg.norm(desired[hi] - desired[split + bi], axis=1).max() > 1e-6 * job['scale']:
        raise ValueError('The proposed fit would separate the native collar')
    tri = data['triangles'][data['exterior'][data['triangles']].all(1)]
    active = np.any((np.linalg.norm(desired - original, axis=1) > 1e-10)[tri], axis=1)
    tolerance = float(np.linalg.norm(np.ptp(original[:split], axis=0)) * 1e-6)
    options = dict(pairs=True, active_faces=active, tolerance=tolerance)
    contacts = region_projection.crossings(original, tri, data['weld'], **options)
    snapshots = []
    for obj in (head, body):
        blocks = obj.data.shape_keys
        key = blocks.key_blocks.get(label) if blocks else None
        snapshots.append((obj, key, scan_projection.key_points(key) if key else None, key.value if key else 0.))
    pairs = [(obj, detail) for obj, detail in ((head, s.detail), (body, f.body_detail)) if detail]
    for _, detail in pairs:
        if scan_projection.editable(detail):
            scan_projection.check(detail)
    retention = np.ones(int(data['weld'].max()) + 1)
    fitted = desired.copy()
    try:
        for attempt in range(10):
            for obj, start, end in ((head, 0, split), (body, split, len(desired))):
                if active.any() and np.any(delta[start:end]):
                    mesh.validate_fit_triangles(context, obj, original[start:end], fitted[start:end])
                    workflow.key_from_world(obj, label, fitted[start:end])
            context.view_layer.update()
            actual = np.vstack([mesh.evaluated_coordinates(context, obj) for obj in (head, body)])
            added = region_projection.crossings(actual, tri, data['weld'], **options) - contacts
            if not added:
                break
            blocked = np.unique(data['weld'][tri[np.asarray(sorted(added), dtype=int)]])
            if attempt >= 4:
                local = tri[np.any(np.isin(data['weld'][tri], blocked), axis=1)]
                blocked = np.union1d(blocked, data['weld'][local])
            retention[blocked] *= .35 if attempt < 4 else 0.
            fitted = original + world_motion * retention[data['weld'], None]
            if not np.array_equal(original[hi], original[split + bi]):
                seam_ids = np.unique(data['weld'][hi])
                fitted[np.isin(data['weld'], seam_ids)] = desired[np.isin(data['weld'], seam_ids)]
        gap = np.linalg.norm(actual[hi] - actual[split + bi], axis=1).max()
        if gap > .000001 * job['scale'] or added:
            raise ValueError('The collar failed its Blender seam or intersection check')
        if not np.array_equal(actual[np.all(delta == 0., axis=1)], original[np.all(delta == 0., axis=1)]):
            raise ValueError('The fit moved protected vertices')
        plans = [detail_layers.prepare(context, obj, detail, transport_relief=not translate_detail)
                 for obj, detail in pairs]
        if dense_result is not None:
            plan = next((item for item in plans if item and item['detail'] == s.detail), None)
            if plan is None:
                raise ValueError('This fit requires a bound projected sculpt')
            blocks = {key.name: points for key, points in plan['updates']}
            basis = blocks['Basis']
            desired_sculpt = mesh.to_local(s.detail, dense_result @ job['basis'].T * job['scale'] + job['center'])
            strength = float(s.detail_strength)
            if strength <= .05:
                raise ValueError('Enable Scan Detail before fitting the projected sculpt')
            blocks['Scan Detail'][:] = basis + (desired_sculpt-basis) / strength
        detail_collar = [_collar_detail_plan(context, job, plan, blend_relief=blend_relief,
                                           blend_attachment=blend_attachment,
                                           clean_neck_relief=clean_neck_relief)
                         for plan in plans if plan] if continuous else []
    except BaseException:
        for obj, key, points, value in reversed(snapshots):
            if key is not None:
                key.data.foreach_set('co', points.ravel())
                key.value = value
                obj.data.update()
            elif obj.data.shape_keys and obj.data.shape_keys.key_blocks.get(label):
                obj.shape_key_remove(obj.data.shape_keys.key_blocks[label])
        context.view_layer.update()
        raise
    for (_, detail), plan in zip(pairs, plans):
        if detail_layers.commit(context, plan) and scan_projection.editable(detail):
            scan_projection.commit(s, f, detail, scan_projection.key_points(detail.data.shape_keys.key_blocks['Scan Detail']))
    return {'applied': True, 'evaluated_seam_gap_mm': float(gap * scene.unit_settings.scale_length * 1000),
            'new_exterior_crossings': 0, 'protected_vertices_exact': True,
            'dense_collar': [item for item in detail_collar if item is not None],
            'host_retracted_families': int((retention < 1).sum()),
            'host_deviation_mm': float(np.linalg.norm(actual - desired, axis=1).max() *
                                       scene.unit_settings.scale_length * 1000)}


class CM_OT_fit_two_source_collar(bpy.types.Operator):
    bl_idname = 'cm.fit_two_source_collar'
    bl_label = 'Fit Neck and Upper Torso from Body Scan'
    bl_description = 'Measure and join the native neck, traps and shoulders to an aligned full-body scan'
    bl_options = {'REGISTER', 'UNDO'}

    body_scan: bpy.props.StringProperty(name='Body Scan Object')
    mode: bpy.props.EnumProperty(name='Mode', items=(
        ('FIT', 'Apply verified collar fit', ''), ('PREVIEW', 'Measure collar candidate', ''),
        ('AUDIT', 'Audit body regions', ''), ('HANDS', 'Fit hands at the wrists', ''),
        ('FEET', 'Fit feet at the ankles', ''), ('THROAT', 'Refine the under-chin transition', ''),
        ('CONTINUITY', 'Refine traps and under-jaw', ''), ('LATERAL', 'Polish sides of the neck', ''),
        ('JAW_REVIEW', 'Refine jaw-open preview', ''), ('MANDIBLE', 'Refine chin and jawline', ''),
        ('JAW_CONTOUR', 'Match detailed jaw contour', ''), ('JAW_CORNERS', 'Polish rear jaw corners', ''),
        ('JAW_SURFACE', 'Refine jawline and underside', 'Fit the exposed mandible and under-chin transition to the detailed head scan'),
        ('PROFILE', 'Fit head and neck profile', ''),
        ('PROFILE_THROAT', 'Refine under-chin profile from both scans', ''),
        ('PROFILE_SIDES', 'Refine temple and side neck', ''),
        ('NECK_RELIEF', 'Transfer neck scan relief', ''), ('NECK_FORM', 'Fit neck shape from detailed scan', ''),
        ('NECK_ANATOMY', 'Match neck anatomy to scan', 'Fit the neck contours and sculpt detail to the aligned head scan'),
        ('NECK_TRANSITION', 'Blend scanned neck into shoulders', 'Fit shared neck sections and smooth the collar transition'),
        ('TRAPEZIUS', 'Match traps and neck to scans', 'Fit shoulder rise, nape, and throat from the aligned scans'),
        ('COLLAR_LANDMARKS', 'Refine collarbones and neck', 'Restore the clavicle ridge and shoulder caps from the body scan while tracing the neck from the detailed head scan')),
        default='FIT')

    def _start(self, context):
        s, f = context.scene.cm_settings, context.scene.cm_features
        setup_paths.resolve(f)
        python = Path(bpy.path.abspath(f.inference_python))
        if not python.is_file():
            raise ValueError('Set the add-on inference Python environment with SciPy and libigl')
        source = (bpy.data.objects.get(self.body_scan) if self.body_scan else
                  context.scene.cm_collar_body_scan or context.scene.get('cm_body_reference'))
        self.job = prepare(context, source)
        if self.mode in ('MANDIBLE', 'JAW_CONTOUR', 'JAW_CORNERS', 'JAW_SURFACE', 'PROFILE', 'PROFILE_THROAT', 'PROFILE_SIDES',
                         'NECK_RELIEF', 'NECK_FORM', 'NECK_ANATOMY', 'NECK_TRANSITION', 'TRAPEZIUS',
                         'COLLAR_LANDMARKS'):
            detailed = context.scene.get('cm_head_reference') or s.source
            mesh.check_mesh(detailed, 'aligned detailed head scan')
            if detailed in self.job['objects']:
                raise ValueError('Choose a separate aligned detailed head scan for the chin and jaw')
            points, faces = _scan_surface(context, detailed)
            self.job['detailed_scan'] = detailed, points, faces
            self.job['data'].update(detail_source=(points - self.job['center']) @ self.job['basis'] / self.job['scale'],
                                    detail_faces=faces)
        if self.mode == 'PROFILE_SIDES':
            rest = mesh.evaluated_coordinates(context, s.template)
            self.job['data']['template'] = (rest-self.job['center']) @ self.job['basis'] / self.job['scale']
        if self.mode in ('JAW_CONTOUR', 'JAW_CORNERS', 'JAW_SURFACE', 'NECK_RELIEF', 'NECK_FORM', 'NECK_ANATOMY',
                         'NECK_TRANSITION', 'TRAPEZIUS', 'COLLAR_LANDMARKS'):
            from . import scan_projection
            detail = s.detail
            scan_projection.check(detail)
            world = mesh.evaluated_coordinates(context, detail)
            triangles = _triangles(detail)
            self.job['detail_surface'] = detail, world, triangles
            self.job['data'].update(dense=(world-self.job['center']) @ self.job['basis'] / self.job['scale'],
                                    dense_faces=triangles)
            if self.mode == 'JAW_SURFACE':
                from . import detail_layers

                guide = detail_layers.surface(
                    context, s.result, int(detail.get('cm_detail_level', 1)), target_mesh=detail.data,
                    steps=detail_layers.steps_for(detail), subdivision_type='CATMULL_CLARK',
                    weld_seams=bool(detail.get('cm_detail_weld_seams', False)))
                self.job['data']['jaw_detail_guide'] = (guide-self.job['center']) @ self.job['basis'] / self.job['scale']
        if self.mode == 'JAW_REVIEW':
            from . import expressions
            library = expressions.bank(f)
            pose = next((item for item in library['poses'] if item['controls'] == expressions._JAW_OPEN_CONTROL), None)
            if pose is None:
                raise ValueError('The native library needs a full-strength jaw-open pose')
            target = dict(expressions.evaluate_pose(context, s, f, library, pose))[s.result]
            self.job['pose'] = pose
            self.job['pose_target'] = target
            self.job['data']['posed'] = (target-self.job['center']) @ self.job['basis'] / self.job['scale']
        if self.mode in ('HANDS', 'FEET'):
            part = 'hand' if self.mode == 'HANDS' else 'foot'
            self.job['data']['extremity_weights'] = extremity_weights(f.body_template, part)
        self.folder = TemporaryDirectory(prefix='metahuman-collar-')
        path = Path(self.folder.name)
        np.savez_compressed(path / 'input.npz', **self.job['data'])
        worker_mode = {'AUDIT': 'audit', 'HANDS': 'hands', 'FEET': 'feet', 'THROAT': 'throat',
                       'CONTINUITY': 'continuity', 'LATERAL': 'lateral', 'JAW_REVIEW': 'jaw_review',
                       'MANDIBLE': 'mandible', 'JAW_CONTOUR': 'jaw_contour', 'JAW_CORNERS': 'jaw_corners',
                       'JAW_SURFACE': 'jaw_surface',
                       'PROFILE': 'profile', 'PROFILE_THROAT': 'profile_throat', 'PROFILE_SIDES': 'profile_sides',
                       'NECK_RELIEF': 'neck_relief', 'NECK_FORM': 'neck_form', 'NECK_ANATOMY': 'neck_anatomy',
                       'NECK_TRANSITION': 'neck_transition', 'TRAPEZIUS': 'trapezius',
                       'COLLAR_LANDMARKS': 'collar_landmarks'}.get(
                           self.mode, 'collar')
        command = [str(python), str(Path(__file__).with_name('collar_fit_worker.py')), str(path), worker_mode]
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        with (path / 'worker.log').open('wb') as log:
            self.process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        s.status = 'Measuring the native collar and full-body scan'

    def _finish(self, context):
        from .scan_fidelity_review import write_report

        path = Path(self.folder.name)
        if self.process.returncode:
            raise ValueError((path / 'worker.log').read_text(errors='replace')[-1800:])
        report = json.loads((path / 'report.json').read_text())
        report.update(applied=False, source=self.job['objects'][2].name)
        if self.mode == 'JAW_REVIEW' and report['accepted']:
            from . import expressions
            s, f = context.scene.cm_settings, context.scene.cm_features
            head = self.job['objects'][0]
            neutral = self.job['coordinates'][0]
            if (context.scene != self.job['scene'] or s.result != head or f.expression_active
                    or not np.array_equal(mesh.evaluated_coordinates(context, head), neutral)
                    or not np.array_equal(_triangles(head), self.job['faces'][0])):
                raise ValueError('The accepted head changed while the expression fit was running')
            q = np.load(path / 'points.npy', allow_pickle=False)
            delta = (q - self.job['data']['posed']) @ self.job['basis'].T * self.job['scale']
            expressions.set_jaw_open_correction(head, neutral, delta, self.job['pose'])
            report['applied'] = True
        collar_modes = ('NECK_TRANSITION', 'TRAPEZIUS', 'COLLAR_LANDMARKS')
        dense_modes = ('JAW_CONTOUR', 'JAW_CORNERS', 'JAW_SURFACE', 'NECK_RELIEF', 'NECK_FORM', 'NECK_ANATOMY', *collar_modes)
        two_scan_modes = ('MANDIBLE', 'PROFILE', 'PROFILE_THROAT', 'PROFILE_SIDES', *dense_modes)
        if self.mode in ('FIT', 'HANDS', 'FEET', 'THROAT', 'CONTINUITY', 'LATERAL', *two_scan_modes) and report['accepted']:
            if self.mode in two_scan_modes:
                detailed, points, faces = self.job['detailed_scan']
                current = context.scene.get('cm_head_reference') or context.scene.cm_settings.source
                if current != detailed or not all(np.array_equal(a, b) for a, b in zip(
                        _scan_surface(context, detailed), (points, faces))):
                    raise ValueError('The detailed head scan changed while the jaw fit was running')
            q = np.load(path / 'points.npy', allow_pickle=False)
            sculpt = np.load(path / 'dense.npy', allow_pickle=False) if self.mode in dense_modes else None
            label = {'HANDS': 'Two Source Hand Pose', 'FEET': 'Two Source Foot Pose',
                     'THROAT': 'Body Scan Under-Chin Profile',
                     'CONTINUITY': 'Continuous Body Scan Collar', 'LATERAL': 'Lateral Scan Neck Polish',
                     'MANDIBLE': 'Detailed Scan Chin and Jaw', 'JAW_CONTOUR': 'Matched Jaw Contour',
                     'JAW_CORNERS': 'Scan Matched Rear Jaw Corners', 'PROFILE': 'Dual Scan Head and Neck Profile',
                     'JAW_SURFACE': 'Scan Matched Underjaw Surface',
                     'PROFILE_THROAT': 'Dual Scan Under-Chin Profile', 'PROFILE_SIDES': 'Scan Matched Temple and Side Neck',
                     'NECK_RELIEF': 'Two Scan Neck Surface Relief', 'NECK_FORM': 'Detailed Scan Neck Form',
                     'NECK_ANATOMY': 'Detailed Scan Neck Anatomy', 'NECK_TRANSITION': 'Dual Scan Neck Transition',
                     'TRAPEZIUS': 'Dual Scan Traps and Neck', 'COLLAR_LANDMARKS': 'Dual Scan Collar Landmarks'}.get(
                         self.mode, 'Two Source Collar Fit')
            report.update(apply(context, self.job, q, label=label,
                                continuous=self.mode in ('CONTINUITY', 'LATERAL', *two_scan_modes) and self.mode != 'JAW_SURFACE',
                                blend_relief=self.mode == 'CONTINUITY',
                                translate_detail=self.mode in two_scan_modes, dense_result=sculpt,
                                blend_attachment=self.mode in collar_modes,
                                clean_neck_relief=self.mode == 'COLLAR_LANDMARKS'))
            if self.mode in collar_modes:
                report['stitched_rear_shading_vertices'] = stitch_rear_shading(context, self.job)
        write_report('Two Source Fit Report', report)
        context.scene.cm_settings.status = ('Measured source fit applied' if report['applied']
                                            else 'Two-source fit measurements ready')
        return {'FINISHED'}

    def _error(self, context, exc):
        context.scene.cm_settings.status = str(exc)
        self.report({'ERROR'}, str(exc))
        return {'CANCELLED'}

    def execute(self, context):
        try:
            self._start(context)
            self.process.wait()
            return self._finish(context)
        except (OSError, RuntimeError, ValueError) as exc:
            return self._error(context, exc)
        finally:
            if hasattr(self, 'folder'):
                self.folder.cleanup()

    def invoke(self, context, event):
        if context.window is None:
            return self.execute(context)
        try:
            self._start(context)
        except (OSError, RuntimeError, ValueError) as exc:
            if hasattr(self, 'folder'):
                self.folder.cleanup()
            return self._error(context, exc)
        self.timer = context.window_manager.event_timer_add(.35, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if event.type == 'ESC' and self.process.poll() is None:
            self.process.terminate()
            self.process.wait()
            result = self._error(context, 'Two-source fit cancelled')
        elif event.type != 'TIMER' or self.process.poll() is None:
            return {'PASS_THROUGH'}
        else:
            try:
                result = self._finish(context)
            except (OSError, RuntimeError, ValueError) as exc:
                result = self._error(context, exc)
        context.window_manager.event_timer_remove(self.timer)
        self.folder.cleanup()
        return result


CLASSES = (CM_OT_fit_two_source_collar,)
