"""Editable surface-anchored skin details, with staged map publication."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
from uuid import uuid4

import bpy
from bpy.app.handlers import persistent
from bpy.props import (CollectionProperty, EnumProperty, FloatProperty,
                       FloatVectorProperty, IntProperty, PointerProperty, StringProperty)
from mathutils.bvhtree import BVHTree
import numpy as np

from . import bake_jobs, map_provenance, paint_session, skin_bloodflow, skin_projection


MAPS = ('ALBEDO', 'NORMAL', 'CAVITY', 'ROUGHNESS', 'CM1', 'CM2', 'CM3', 'WM1', 'WM2', 'WM3')
PRESETS = {
    'BRUISE': ('Bruise', (.78, .56, .80), 16.),
    'SCAR': ('Scar', (1.14, .76, .79), 1.8),
    'CUT': ('Cut', (.64, .26, .30), 1.5),
    'BLEMISH': ('Blemishes', (1.14, .72, .80), 8.),
    'FRECKLE': ('Freckles', (.76, .63, .49), 12.),
    'GRAIN': ('Skin Grain', (1., 1., 1.), 14.),
}
_JOBS = {}
_PREVIEW = None


def digest(file):
    with Path(file).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(file, value):
    temp = file.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temp.replace(file)


def read_json(file):
    return json.loads(file.read_text(encoding='utf-8'))


def target(context):
    role, obj = paint_session.part(context)
    settings = context.scene.cm_settings
    if role != 'HEAD' or not obj:
        raise ValueError('Select the fitted head in the Skin workspace')
    root = Path(bpy.path.abspath(settings.project_dir)).resolve()
    name = settings.character_name
    if not name or Path(name).name != name or not (root/'Maps').is_dir():
        raise ValueError('Save the character and bake its skin maps first')
    return obj, root, name


def surface(context, obj):
    points, loops, vertices, uv = skin_projection.surface(context, obj)
    return points, vertices[loops], uv[loops]


def attach(context, obj, positions):
    points, faces, _ = surface(context, obj)
    tree = BVHTree.FromPolygons(points.tolist(), faces.tolist(), all_triangles=True)
    coordinates = np.asarray(positions, dtype=float)
    if coordinates.ndim != 2 or coordinates.shape[1] != 3 or not 1 <= len(coordinates) <= 64 or not np.isfinite(coordinates).all():
        raise ValueError('Supply one to 64 finite XYZ surface points')
    limit = .008 / max(context.scene.unit_settings.scale_length, 1.e-8)
    anchors = []
    for coordinate in coordinates:
        location, _, index, _ = tree.find_nearest(coordinate.tolist(), limit)
        if index is None:
            raise ValueError('Place each mark point within 8 mm of the fitted skin')
        triangle = points[faces[index]]
        a, b = triangle[1:] - triangle[0]
        uv, _, rank, _ = np.linalg.lstsq(np.column_stack((a, b)),
                                       np.asarray(location) - triangle[0], rcond=None)
        if rank != 2:
            raise ValueError('The selected surface triangle is degenerate')
        weights = np.clip(np.r_[1. - uv.sum(), uv], 0, 1)
        anchors.append(dict(face=int(index), weights=(weights / weights.sum()).tolist()))
    return anchors


def create(context, kind, positions, *, label=None, strength=.65, invention=.35,
           operation='ADD', radius_mm=None, seed=1, generator='PROCEDURAL', brief=''):
    """Add one undoable layer using world XYZ points in Blender scene units."""
    obj, _, _ = target(context)
    title, tint, radius = PRESETS[kind]
    anchors = attach(context, obj, positions)
    layer = context.scene.cm_skin_marks.add()
    layer.label = label or title
    layer.kind = kind
    layer.operation = operation
    layer.anchors = json.dumps(anchors)
    layer.uv_layout = skin_projection.uv_layout_signature(obj)
    layer.strength = strength
    layer.invention = invention
    layer.radius_mm = radius if radius_mm is None else radius_mm
    layer.seed = seed
    layer.tint = tint
    layer.generator = generator
    layer.brief = brief
    context.scene.cm_skin_mark_index = len(context.scene.cm_skin_marks) - 1
    return layer


class CM_SkinMark(bpy.types.PropertyGroup):
    label: StringProperty(name='Name')
    kind: EnumProperty(name='Detail', items=[(key, item[0], '') for key, item in PRESETS.items()])
    operation: EnumProperty(name='Intent', items=[
        ('ADD', 'Add', 'Introduce a new mark'), ('ENHANCE', 'Enhance', 'Retain the mark and accent its existing appearance')])
    strength: FloatProperty(name='Strength', min=0, max=1, default=.65, subtype='FACTOR')
    invention: FloatProperty(name='Invention', min=0, max=1, default=.35, subtype='FACTOR')
    radius_mm: FloatProperty(name='Radius (mm)', min=.2, max=100, default=10)
    seed: IntProperty(name='Seed', min=0, max=2147483647, default=1)
    tint: FloatVectorProperty(name='Pigment multiplier', size=3, min=0, max=2, default=(1, 1, 1))
    anchors: StringProperty(options={'HIDDEN'})
    uv_layout: StringProperty(options={'HIDDEN'})
    mask: PointerProperty(name='Smart Paint mask', type=bpy.types.Image)
    guide: PointerProperty(name='Albedo guide', type=bpy.types.Image)
    generator: EnumProperty(name='Generator', items=[
        ('PROCEDURAL', 'Surface Procedural', 'Generate an editable surface material'),
        ('DEPTH', 'Depth Inpainting', 'Add a local model-generated color draft from two views')])
    brief: StringProperty(name='Detail brief', maxlen=450)


def image_record(image, uv, *, require_uv):
    if image is None:
        return None
    signature = image.get('cm_native_uv_layout')
    if (require_uv and signature != uv) or signature and signature != uv:
        raise ValueError('The selected layer image has a different or unverified UV layout')
    path = Path(bpy.path.abspath(image.filepath)).resolve()
    if not path.is_file():
        raise ValueError('Save the mask or matching UV guide as an image file before baking')
    return dict(file=str(path), sha256=digest(path))


def parameters(context, obj, face_count):
    uv = skin_projection.uv_layout_signature(obj)
    scale = max(context.scene.unit_settings.scale_length, 1.e-8)
    result = []
    for layer in context.scene.cm_skin_marks:
        anchors = json.loads(layer.anchors)
        if layer.uv_layout != uv or not anchors or any(not 0 <= a['face'] < face_count for a in anchors):
            raise ValueError('A skin layer belongs to a different head or UV layout')
        result.append(dict(label=layer.label, kind=layer.kind, operation=layer.operation,
                           strength=layer.strength, invention=layer.invention,
                           radius=layer.radius_mm / (1000 * scale), seed=layer.seed,
                           tint=list(layer.tint), faces=[a['face'] for a in anchors],
                           weights=[a['weights'] for a in anchors],
                           mask=image_record(layer.mask, uv, require_uv=True),
                           guide=image_record(layer.guide, uv, require_uv=False),
                           generator=layer.generator, brief=layer.brief))
    return result


def depth_settings(context, layers):
    if not any(item['generator'] == 'DEPTH' and item['strength'] and item['invention'] for item in layers):
        return None
    scene = context.scene
    base = Path(bpy.path.abspath(scene.cm_skin_depth_base)).resolve()
    control = Path(bpy.path.abspath(scene.cm_skin_depth_control)).resolve()
    if not (base/'model_index.json').is_file() or not (control/'config.json').is_file():
        raise ValueError('Select the local SD 1.5 Diffusers model and depth ControlNet directories')
    if not (base/'unet/config.json').is_file() or not (base/'text_encoder/config.json').is_file():
        raise ValueError('The selected SD 1.5 folder is missing Diffusers component settings')
    width = read_json(control/'config.json').get('cross_attention_dim')
    unet = read_json(base/'unet/config.json')
    text_width = read_json(base/'text_encoder/config.json').get('hidden_size')
    if width != 768 or text_width != width or unet.get('cross_attention_dim') != width:
        raise ValueError('Use a compatible SD 1.5 base with the SD 1.5 depth ControlNet')
    return dict(base=str(base), control=str(control))


def bases(context, root, name, uv):
    folder = root/'SkinLayers'/name
    baseline = folder/'Base'
    statefile = folder/'history.json'
    current = {kind: root/'Maps'/f'{name}_{kind}.png' for kind in MAPS}
    current = {kind: path for kind, path in current.items() if path.is_file()}
    if 'ALBEDO' not in current:
        raise ValueError('Bake a neutral face albedo before using skin layers')
    for prefix in ('CM', 'WM'):
        found = [kind for kind in current if kind.startswith(prefix)]
        if found and len(found) != 3:
            raise ValueError(f'Complete the {prefix}1–3 texture set before baking skin layers')
    signatures = {kind: digest(path) for kind, path in current.items()}
    if statefile.exists():
        state = read_json(statefile)
        if state['uv'] != uv or state['published'] != signatures:
            raise ValueError('The accepted maps changed outside Skin Layers. Use a fresh character map set to start a new stack.')
    else:
        # Finish all copies before making the baseline visible to future jobs.
        folder.mkdir(parents=True, exist_ok=True)
        temporary = folder/('.base-' + uuid4().hex[:8])
        temporary.mkdir()
        try:
            original = None
            if 'WM1' in current:
                from . import skin_bake_layers
                original = skin_bake_layers.native_wrinkle_baseline(context)
                if original:
                    shutil.copy2(original, temporary/'WrinkleOriginal.png')
            for path in current.values():
                shutil.copy2(path, temporary/path.name)
            temporary.replace(baseline)
            state = dict(uv=uv, base=signatures, published=signatures)
            if original:
                state['original_wrinkle_sha256'] = digest(baseline/'WrinkleOriginal.png')
            write_json(statefile, state)
        except BaseException:
            if temporary.exists():
                for path in temporary.iterdir():
                    path.unlink()
                temporary.rmdir()
            raise
    files = {kind: {'file': str(baseline/path.name), 'name': path.name, 'sha256': state['base'][kind]}
             for kind, path in current.items()}
    if state.get('original_wrinkle_sha256'):
        files['WRINKLE_BASE'] = dict(file=str(baseline/'WrinkleOriginal.png'),
                                    sha256=state['original_wrinkle_sha256'])
    return folder, state, files


def stage(context):
    scene = context.scene
    obj, root, name = target(context)
    if obj.name in _JOBS and _JOBS[obj.name].poll() is None:
        raise ValueError('Wait for the current skin layer bake')
    if scene.cm_features.expression_active:
        raise ValueError('Return to Neutral before baking skin layers')
    from . import paint_tools, skin_reconstruction
    if paint_tools.running() or skin_reconstruction.running() or bake_jobs._JOB:
        raise ValueError('Finish the active paint or bake before generating skin layers')
    points, triangles, uv = surface(context, obj)
    layers = parameters(context, obj, len(triangles))
    depth = depth_settings(context, layers)
    python = Path(bpy.path.abspath(scene.cm_features.skin_solver_sr_python if depth else
                                   scene.cm_features.inference_python)).resolve()
    if not python.is_file():
        raise ValueError('Choose the Diffusion Python for depth inpainting' if depth else
                         'Choose the add-on inference Python for skin-layer baking')
    layout = skin_projection.uv_layout_signature(obj)
    folder, state, maps = bases(context, root, name, layout)
    stage = folder/('Bake-' + uuid4().hex[:12])
    stage.mkdir()
    np.savez_compressed(stage/'surface.npz', points=points, triangles=triangles, uv=uv)
    request = dict(folder=str(stage), maps=maps, layers=layers, published=state['published'],
                   uv=layout, geometry=map_provenance.mesh_digest(context, obj), depth=depth)
    write_json(stage/'request.json', request)
    scene.cm_skin_mark_candidate = str(stage)
    with (stage/'worker.log').open('w', encoding='utf-8') as log:
        process = subprocess.Popen([str(python), str(Path(__file__).with_name('skin_layer_worker.py')), str(stage/'request.json')],
                                   stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                   creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
                                   env=os.environ | {'OPENBLAS_NUM_THREADS': '2', 'OMP_NUM_THREADS': '2'})
    _JOBS[obj.name] = process
    return stage, process


def ready(context):
    obj, root, name = target(context)
    stage = Path(context.scene.cm_skin_mark_candidate).resolve()
    parent = root/'SkinLayers'/name
    if stage.parent != parent or not stage.name.startswith('Bake-') or not (stage/'request.json').is_file():
        raise ValueError('Bake a skin layer candidate for the current character first')
    if not (stage/'receipt.json').is_file():
        raise ValueError('The skin layer bake is still running')
    receipt = read_json(stage/'receipt.json')
    if receipt['status'] != 'complete':
        raise ValueError(receipt['error'].strip().splitlines()[-1])
    request = read_json(stage/'request.json')
    live = read_json(parent/'history.json')
    if live['published'] != request['published'] or skin_projection.uv_layout_signature(obj) != request['uv']:
        raise ValueError('The skin layer candidate no longer matches the accepted maps')
    layers = parameters(context, obj, len(surface(context, obj)[1]))
    if (map_provenance.mesh_digest(context, obj) != request['geometry'] or request['layers'] != layers
            or request.get('depth') != depth_settings(context, layers)):
        raise ValueError('The head or layer controls changed after baking. Bake again.')
    for row in receipt['files'].values():
        if Path(row['name']).name != row['name'] or digest(stage/'Maps'/row['name']) != row['sha256']:
            raise ValueError('A baked skin layer map changed after generation')
    return stage, receipt, request, live


@persistent
def restore_preview(*_):
    global _PREVIEW
    preview, _PREVIEW = _PREVIEW, None
    if preview:
        for node, accepted, candidate in preview[0]:
            try:
                if node.image == candidate:
                    node.image = accepted
            except ReferenceError:
                pass
        for image in preview[1]:
            if not image.users:
                bpy.data.images.remove(image)


def preview(context):
    global _PREVIEW
    restore_preview()
    stage, receipt, _, _ = ready(context)
    settings = context.scene.cm_settings
    nodes = {}
    for obj in (settings.result, settings.detail):
        if obj:
            for material in obj.data.materials:
                if material and material.node_tree:
                    for node in material.node_tree.nodes:
                        if node.type == 'TEX_IMAGE' and node.image and node.get('cm_map_kind') in receipt['files']:
                            nodes[node.as_pointer()] = node
    if not nodes:
        raise ValueError('Assign the accepted skin material before previewing layers')
    loaded = {}
    swaps = []
    _PREVIEW = (swaps, [])
    try:
        for node in nodes.values():
            kind = node.get('cm_map_kind')
            if kind not in loaded:
                image = bpy.data.images.load(str(stage/'Maps'/receipt['files'][kind]['name']), check_existing=False)
                image.colorspace_settings.name = node.image.colorspace_settings.name
                loaded[kind] = image
                _PREVIEW[1].append(image)
            swaps.append((node, node.image, loaded[kind]))
            node.image = loaded[kind]
    except BaseException:
        restore_preview()
        raise


def apply(context):
    restore_preview()
    stage, receipt, request, history = ready(context)
    _, root, _ = target(context)
    files = receipt['files']
    live = root/'Maps'
    backup = stage/('Before-' + uuid4().hex[:8])
    backup.mkdir()
    for kind, record in request['maps'].items():
        if kind not in request['published']:
            continue
        path = live/record['name']
        if not path.is_file() or digest(path) != request['published'][kind]:
            raise ValueError('The live maps changed since this layer candidate was baked')
        if kind in files:
            shutil.copy2(path, backup/path.name)
    provenance = map_provenance.manifest(context.scene)
    previous = provenance.read_bytes() if provenance.is_file() else None
    published = []
    try:
        for kind, row in files.items():
            dest = live/row['name']
            incoming = stage/row['name']
            shutil.copy2(stage/'Maps'/row['name'], incoming)
            incoming.replace(dest)
            published.append(row['name'])
            history['published'][kind] = row['sha256']
        keys = set(files) & {'NORMAL', 'CAVITY', 'WM1', 'WM2', 'WM3'}
        if keys:
            names = {files[key]['name'] for key in keys}
            map_provenance.record(context.scene, map_provenance.basis_for_files(context.scene, names),
                                  outputs=names, origin='CUSTOM')
        skin_bloodflow.record(context.scene, [key for key in ('CM1', 'CM2', 'CM3') if key in files])
        if 'ROUGHNESS' in files:
            key = 'ROUGHNESS_HEAD'
            map_provenance.record(context.scene, {key: map_provenance.signature(context.scene, key)},
                                  outputs={files['ROUGHNESS']['name']}, origin='CUSTOM')
        write_json(stage.parent/'history.json', history)
        bake_jobs.refresh_maps(context.scene, live, list(files.values()), kinds=tuple(files))
    except BaseException:
        for name in published:
            shutil.copy2(backup/name, live/name)
        if previous is not None:
            provenance.write_bytes(previous)
        elif provenance.is_file():
            provenance.unlink()
        history['published'] = request['published']
        write_json(stage.parent/'history.json', history)
        raise
    if 'WM1' in files:
        context.scene.cm_features.unreal_wrinkle_neutral_mode = 'CURRENT'
    for path in backup.iterdir():
        path.unlink()
    backup.rmdir()
    context.scene.cm_skin_mark_candidate = ''
    return receipt


class CM_OT_skin_mark(bpy.types.Operator):
    """Edit generative surface details on the fitted face"""
    bl_idname = 'cm.skin_mark'
    bl_label = 'Skin Layers'
    action: EnumProperty(items=[(name, name.title(), '') for name in
        ('ADD', 'MOVE', 'POINT', 'MASK', 'REMOVE', 'BAKE', 'PREVIEW', 'RESTORE', 'APPLY')])
    kind: EnumProperty(items=[(key, item[0], '') for key, item in PRESETS.items()])
    positions: StringProperty(name='Surface points JSON', options={'HIDDEN'})

    def execute(self, context):
        scene = context.scene
        layers = scene.cm_skin_marks
        try:
            if self.action == 'ADD':
                create(context, self.kind, json.loads(self.positions) if self.positions else [list(scene.cursor.location)])
            elif self.action in {'MOVE', 'POINT', 'MASK', 'REMOVE'}:
                if not layers:
                    raise ValueError('Add a skin layer first')
                layer = layers[scene.cm_skin_mark_index]
                obj, _, _ = target(context)
                if self.action == 'REMOVE':
                    layers.remove(scene.cm_skin_mark_index)
                    scene.cm_skin_mark_index = max(0, min(scene.cm_skin_mark_index, len(layers)-1))
                elif self.action == 'MASK':
                    mask = obj.get('cm_last_paint_mask')
                    if not mask:
                        raise ValueError('Save a Smart Paint mask on the fitted head first')
                    layer.mask = mask
                else:
                    new = attach(context, obj, json.loads(self.positions) if self.positions else [list(scene.cursor.location)])
                    old = json.loads(layer.anchors) if self.action == 'POINT' else []
                    if len(old) + len(new) > 64:
                        raise ValueError('A stroke supports up to 64 points')
                    layer.anchors = json.dumps(old + new)
            elif self.action == 'BAKE':
                path, _ = stage(context)
                self.report({'INFO'}, 'Skin candidate baking in ' + path.name)
            elif self.action == 'PREVIEW':
                preview(context)
            elif self.action == 'RESTORE':
                restore_preview()
            elif self.action == 'APPLY':
                apply(context)
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


class CM_UL_skin_marks(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        layout.label(text=item.label, icon='BRUSH_DATA')


def draw(layout, context):
    if paint_session.part(context)[0] != 'HEAD':
        return
    box = layout.box()
    box.label(text='Generative Skin Layers', icon='TEXTURE')
    scene = context.scene
    box.template_list('CM_UL_skin_marks', '', scene, 'cm_skin_marks', scene, 'cm_skin_mark_index', rows=2)
    row = box.row(align=True)
    row.operator_menu_enum('cm.add_skin_mark', 'kind', text='Add at Cursor')
    row.operator('cm.skin_mark', text='', icon='X').action = 'REMOVE'
    if scene.cm_skin_marks:
        mark = scene.cm_skin_marks[scene.cm_skin_mark_index]
        for prop in ('label', 'operation', 'radius_mm', 'strength', 'invention', 'seed', 'tint', 'mask', 'guide', 'generator'):
            box.prop(mark, prop)
        if mark.generator == 'DEPTH':
            box.prop(mark, 'brief')
            box.prop(scene.cm_features, 'skin_solver_sr_python')
            box.prop(scene, 'cm_skin_depth_base')
            box.prop(scene, 'cm_skin_depth_control')
        row = box.row(align=True)
        row.operator('cm.skin_mark', text='Move to Cursor').action = 'MOVE'
        row.operator('cm.skin_mark', text='Append Cursor').action = 'POINT'
        box.operator('cm.skin_mark', text='Use Last Smart Paint Mask').action = 'MASK'
    row = box.row(align=True)
    row.operator('cm.skin_mark', text='Bake').action = 'BAKE'
    row.operator('cm.skin_mark', text='Preview').action = 'PREVIEW'
    row.operator('cm.skin_mark', text='Apply').action = 'APPLY'
    box.operator('cm.skin_mark', text='Show Accepted Maps').action = 'RESTORE'


class CM_OT_add_skin_mark(bpy.types.Operator):
    bl_idname = 'cm.add_skin_mark'
    bl_label = 'Add Skin Layer at Cursor'
    bl_options = {'REGISTER', 'UNDO'}
    kind: EnumProperty(items=[(key, item[0], '') for key, item in PRESETS.items()])

    def execute(self, context):
        try:
            create(context, self.kind, [list(context.scene.cursor.location)])
        except ValueError as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        return {'FINISHED'}


CLASSES = (CM_SkinMark, CM_OT_skin_mark, CM_UL_skin_marks, CM_OT_add_skin_mark)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.cm_skin_marks = CollectionProperty(type=CM_SkinMark)
    bpy.types.Scene.cm_skin_mark_index = IntProperty(default=0, min=0)
    bpy.types.Scene.cm_skin_mark_candidate = StringProperty()
    bpy.types.Scene.cm_skin_depth_base = StringProperty(name='SD 1.5 Model', subtype='DIR_PATH')
    bpy.types.Scene.cm_skin_depth_control = StringProperty(name='Depth ControlNet', subtype='DIR_PATH')
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.save_pre):
        handlers.append(restore_preview)


def unregister():
    restore_preview()
    for handlers in (bpy.app.handlers.load_pre, bpy.app.handlers.save_pre):
        if restore_preview in handlers:
            handlers.remove(restore_preview)
    del bpy.types.Scene.cm_skin_mark_candidate
    del bpy.types.Scene.cm_skin_depth_base
    del bpy.types.Scene.cm_skin_depth_control
    del bpy.types.Scene.cm_skin_mark_index
    del bpy.types.Scene.cm_skin_marks
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
