"""Stage native optical iris color edits without rebuilding character geometry.

Uses transient material permutations and the installed native property baker.
Staging never edits Creator, a Blueprint, a mesh or persistent material assets.
The outputs need an actual rendered review before any publication.
"""
import hashlib
import json
import runpy
import uuid
from pathlib import Path


SCALARS = {
    'global_saturation': 'Iris Global Saturation',
    'primary_color_value': 'Iris Primary Color Value',
    'primary_color_hue': 'Iris Primary Color Hue',
    'secondary_color_hue': 'Iris Secondary Color Hue',
    'secondary_color_value': 'Iris Secondary Color Value',
    'iris_color_blend': 'Iris Color Blend Coverage',
    'iris_blend_softness': 'Iris Color Blend Coverage Softness',
    'iris_rotation': 'Iris Rotation',
    'iris_shadow_details': 'Iris Shadow Details Amount',
    'limbal_ring_size': 'Limbal Ring Size',
    'limbal_ring_softness': 'Limbal Ring Softness',
}


def stage(component, options, directory, *, expected_project, size=1024):
    import unreal
    root = Path(__file__).parent
    if Path(expected_project).resolve() != Path(unreal.Paths.get_project_file_path()).resolve():
        raise ValueError('Open the linked Unreal project before baking its optical eyes')
    if size not in (512, 1024, 2048):
        raise ValueError('Use 512, 1024 or 2048 pixels for an iris-only bake')
    folder = Path(directory).resolve()
    if folder.exists():
        raise ValueError('Retain the previous eye bake and choose a fresh staging folder')
    budget = runpy.run_path(str(root / 'resource_budget.py'))
    budget['require']('native iris-only bake', 2 * 1024 ** 3)
    budget['require_disk']('native iris-only staging', folder.parent, 256 * 1024 ** 2)
    native = runpy.run_path(str(root / 'unreal_import.py'))
    options = native['eye_options'](options)
    look = runpy.run_path(str(root / 'unreal_face_look.py'))
    mesh = component.get_skeletal_mesh_asset()
    if not mesh:
        raise ValueError('Choose a prepared native face component')
    library = unreal.MaterialEditingLibrary
    rows = []
    for index, name in enumerate(component.get_material_slot_names()):
        if str(name) not in {'eyeLeft_shader_shader', 'eyeRight_shader_shader'}:
            continue
        material = component.get_material(index)
        if not material:
            raise ValueError('Both optical eye materials must be available')
        parent = material
        while isinstance(parent, unreal.MaterialInstanceDynamic):
            parent = parent.get_editor_property('parent')
        switches = {str(n): (library.get_material_default_static_switch_parameter_value(parent, n)
                            if isinstance(parent, unreal.Material)
                            else library.get_material_instance_static_switch_parameter_value(parent, n))
                    for n in library.get_static_switch_parameter_names(parent)}
        if not {'Use Baked Material', 'Bake Iris ON', 'Bake Sclera ON'} <= switches.keys():
            raise ValueError('This eye shader has no supported native optical bake permutation')
        values = look['uniforms'](unreal, material)
        for key, parameter in (('cornea_size', 'Cornea Size'), ('pupil_dilation', 'Pupil Dilation')):
            if key in options and abs(options[key] - values['scalars'].get(parameter, float('inf'))) > 1e-5:
                raise ValueError('Iris-only baking retains cornea size and pupil dilation; use the current values')
        if not switches['Use Baked Material'] or not values['textures'].get('Iris Basecolor Baked'):
            raise ValueError('Use an assembled native optical eye with its baked iris texture')
        if not set(SCALARS[key] for key in options if key in SCALARS) <= values['scalars'].keys():
            raise ValueError('The eye shader is missing requested iris controls')
        rows.append((index, str(name), parent, switches, values))
    if len(rows) != 2:
        raise ValueError('Choose a face with both native optical eye slots')
    folder.mkdir(parents=True)
    record = dict(schema=1, status='running', options=options, size=size, mesh=mesh.get_path_name(),
                  unreal_project_file=str(Path(expected_project).resolve()),
                  eyes=[], persistent_assets_modified=0, requires_rendered_review=True)

    def checkpoint():
        (folder / 'iris-bake.json').write_text(json.dumps(record, indent=2))

    actors = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    selection = list(actors.get_selected_level_actors())
    private_actor = None
    held = []
    checkpoint()
    try:
        private_actor = actors.spawn_actor_from_class(unreal.SkeletalMeshActor, unreal.Vector(0, 0, -100000))
        if not private_actor:
            raise RuntimeError('Could not prepare a private eye bake component')
        private = private_actor.get_component_by_class(unreal.SkeletalMeshComponent)
        private.set_skeletal_mesh_asset(mesh)
        for index, name, parent, switches, values in rows:
            mic = unreal.new_object(unreal.MaterialInstanceConstant, name='CM_IrisBake_' + uuid.uuid4().hex)
            held.append(mic)
            library.set_material_instance_parent(mic, parent)
            for key, value in switches.items():
                library.set_material_instance_static_switch_parameter_value(mic, key, value)
            library.set_material_instance_static_switch_parameter_value(mic, 'Use Baked Material', False)
            library.set_material_instance_static_switch_parameter_value(mic, 'Bake Iris ON', True)
            library.set_material_instance_static_switch_parameter_value(mic, 'Bake Sclera ON', False)
            library.update_material_instance(mic)
            mid = unreal.MaterialLibrary.create_dynamic_material_instance(private_actor.get_world(), mic)
            held.append(mid)
            for key, value in values['scalars'].items():
                mid.set_scalar_parameter_value(key, value)
            for key, value in values['vectors'].items():
                mid.set_vector_parameter_value(key, unreal.LinearColor(*value))
            for key, value in values['textures'].items():
                if value:
                    mid.set_texture_parameter_value(key, unreal.load_asset(value) or unreal.find_object(None, value))
            for key, parameter in SCALARS.items():
                if key in options:
                    mid.set_scalar_parameter_value(parameter, options[key])
            mid.set_vector_parameter_value('Iris Color Multiply', unreal.LinearColor(*options['global_tint'], 1))
            mid.set_scalar_parameter_value('Bake Basecolor Iris', 1)
            mid.set_scalar_parameter_value('Bake Normal Iris', 0)
            mid.set_scalar_parameter_value('Bake Normal Sclera', 0)
            private.set_material(index, mid)
            filename = folder / (name + '.png')
            if not unreal.CreateMHArtistLibrary.bake_material_property(private, index, 'basecolor', size, str(filename)):
                raise RuntimeError('Native iris color bake failed: ' + name)
            metadata = json.loads(Path(str(filename) + '.json').read_text())
            if metadata.get('constant_native_output'):
                raise RuntimeError('The native iris bake returned a constant image; retain existing eyes')
            record['eyes'].append(dict(slot=index, name=name, source=component.get_material(index).get_path_name(),
                                       source_uniforms=values, source_switches=switches,
                                       previous_texture=values['textures']['Iris Basecolor Baked'],
                                       file=str(filename), sha256=hashlib.sha256(filename.read_bytes()).hexdigest(),
                                       metadata=metadata))
            checkpoint()
        record['status'] = 'staged'
        checkpoint()
        return record
    except Exception as error:
        record.update(status='failed', error=str(error))
        checkpoint()
        raise
    finally:
        if private_actor:
            actors.destroy_actor(private_actor)
        actors.set_selected_level_actors([a for a in selection if a and not a.is_actor_being_destroyed()])
        held.clear()


def publish(character, blueprint, directory, destination, *, expected_project, reviewed=False):
    """Keep a reviewed iris-only stage on Creator and its existing materials.

    Original textures remain available. The receipt retains previous parameter
    arrays and Creator eye settings; failures restore them in the same session.
    This does not build or save a mesh, rig, groom, map or Blueprint.
    """
    import unreal
    root = Path(__file__).parent
    if not reviewed:
        raise ValueError('Review the staged irises on the actual character before keeping them')
    if Path(expected_project).resolve() != Path(unreal.Paths.get_project_file_path()).resolve():
        raise ValueError('Open the linked Unreal project before keeping its eyes')
    library = unreal.EditorAssetLibrary
    if not isinstance(character, unreal.MetaHumanCharacter) or not isinstance(blueprint, unreal.Blueprint):
        raise ValueError('Choose the linked native Character and its existing Blueprint')
    if library.get_metadata_tag(blueprint, 'MetaHumanMaker.SourceCharacter') != character.get_path_name():
        raise ValueError('The Blueprint does not belong to this Creator character')
    overrides = character.get_editor_property('skin_settings').get_editor_property('texture_material_overrides')
    if overrides.get_editor_property('enable_material_overrides'):
        eye_overrides = dict(overrides.get_editor_property('material_overrides').get_editor_property('teeth_and_eyes'))
        if any(eye_overrides.get(slot) for slot in (unreal.MetaHumanCharacterTeethAndEyesSlot.EYE_LEFT,
                                                   unreal.MetaHumanCharacterTeethAndEyesSlot.EYE_RIGHT)):
            raise ValueError('Restore Creator optical eyes before using iris-only publication with custom eye overrides')
    owner = blueprint.get_path_name().rsplit('/', 1)[0]
    character_root = character.get_path_name().rsplit('/', 1)[0]
    if (not destination.startswith(character_root + '/Maps/') or '\\' in destination
            or any(part in {'', '.', '..'} for part in destination.split('/')[1:])
            or library.does_directory_exist(destination)):
        raise ValueError('Choose a fresh eye texture destination inside this character Maps folder')
    folder = Path(directory).resolve()
    if (folder / 'iris-publication.json').exists():
        raise ValueError('This iris publication already has a receipt; inspect it before publishing again')
    stage_record = json.loads((folder / 'iris-bake.json').read_text())
    if stage_record.get('unreal_project_file') != str(Path(expected_project).resolve()):
        raise ValueError('The staged iris bake belongs to another Unreal project')
    if stage_record.get('status') != 'staged' or len(stage_record.get('eyes', [])) != 2:
        raise ValueError('Keep a completed two-eye staging result')
    look = runpy.run_path(str(root / 'unreal_face_look.py'))
    native = runpy.run_path(str(root / 'unreal_import.py'))
    faces = runpy.run_path(str(root / 'unreal_eye_overlays.py'))['_faces'](unreal, blueprint)
    materials = []
    for row in stage_record['eyes']:
        filename = Path(row['file']).resolve()
        if not filename.is_relative_to(folder) or hashlib.sha256(filename.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError('A staged eye image changed; review a fresh bake')
        material = unreal.load_asset(row['source'])
        if not isinstance(material, unreal.MaterialInstanceConstant) or not material.get_path_name().startswith(owner + '/Face/Materials/'):
            raise ValueError('Keep explicitly owned assembled optical eye materials')
        if 'source_uniforms' not in row or look['uniforms'](unreal, material) != row['source_uniforms']:
            raise ValueError('Eye parameters changed after staging; retain those edits and stage again')
        current_switches = {str(n): unreal.MaterialEditingLibrary.get_material_instance_static_switch_parameter_value(material, n)
                            for n in unreal.MaterialEditingLibrary.get_static_switch_parameter_names(material)}
        if current_switches != row.get('source_switches'):
            raise ValueError('The eye shader permutation changed after staging')
        eye = character.get_editor_property('eyes_settings').get_editor_property(
            'eye_left' if row['name'].startswith('eyeLeft') else 'eye_right')
        iris = eye.get_editor_property('iris')
        property_names = dict(global_saturation='global_saturation', primary_color_value='primary_color_v',
                              **{key: field[0] for key, field in native['IRIS_OPTION_FIELDS'].items()})
        for key, parameter in SCALARS.items():
            if abs(float(iris.get_editor_property(property_names[key])) - row['source_uniforms']['scalars'][parameter]) > 1e-5:
                raise ValueError('Creator iris controls differ from this assembly; reconcile those artist edits before publishing')
        tint = iris.get_editor_property('global_tint')
        if any(abs(a - b) > 1e-5 for a, b in zip((tint.r, tint.g, tint.b), row['source_uniforms']['vectors']['Iris Color Multiply'][:3])):
            raise ValueError('Creator iris tint changed independently of this assembly')
        for face in faces:
            names = list(map(str, face.get_material_slot_names()))
            if names.count(row['name']) != 1 or face.get_material(names.index(row['name'])) != material:
                raise ValueError('The assembled eye binding changed after staging')
        materials.append((row, material))
    if len({material for _, material in materials}) != 2:
        raise ValueError('The two staged eyes must retain separate native materials')
    for asset in (character, blueprint, *(material for _, material in materials)):
        state = json.loads(unreal.CreateMHArtistLibrary.snapshot_object(asset))
        if any(row['package_dirty'] for row in state['objects']):
            raise ValueError('Save artist edits before keeping the staged iris textures')
    budget = runpy.run_path(str(root / 'resource_budget.py'))
    budget['require_disk']('iris-only publication', folder, 256 * 1024 ** 2)
    subsystem = unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)
    owned = not subsystem.is_object_added_for_editing(character)
    if owned:
        budget['require']('iris-only Creator initialization', 8 * 1024 ** 3)
    if owned and not subsystem.try_add_object_to_edit(character):
        raise RuntimeError('Creator could not open this character for eye editing')
    original = character.get_editor_property('eyes_settings').copy()
    fields = ('scalar_parameter_values', 'vector_parameter_values', 'texture_parameter_values')
    snapshots = [(material, {field: [v.copy() for v in material.get_editor_property(field)] for field in fields})
                 for _, material in materials]
    previous = {material.get_path_name(): {field: [v.export_text() for v in values] for field, values in state.items()}
                for material, state in snapshots}
    report = dict(status='publishing', character=character.get_path_name(), blueprint=blueprint.get_path_name(),
                  previous_eyes=original.export_text(), previous_materials=previous, textures=[], imported_assets=[],
                  mesh_changed=False, rig_changed=False, groom_changed=False, blueprint_saved=False)

    def checkpoint():
        (folder / 'iris-publication.json').write_text(json.dumps(report, indent=2))

    checkpoint()
    try:
        native = runpy.run_path(str(root / 'unreal_import.py'))
        native['apply_eye_settings'](character, subsystem, stage_record['options'])
        report['eyes'] = character.get_editor_property('eyes_settings').export_text()
        checkpoint()
        for row, material in materials:
            name = 'Iris_' + ('Left' if row['name'].startswith('eyeLeft') else 'Right')
            task = unreal.AssetImportTask()
            task.filename = row['file']; task.destination_path = destination; task.destination_name = name
            task.automated = True; task.save = False; task.replace_existing = False
            unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
            if len(task.imported_object_paths) != 1:
                raise RuntimeError('Could not import the staged iris texture')
            texture = unreal.load_asset(task.imported_object_paths[0])
            report['imported_assets'].append(task.imported_object_paths[0])
            checkpoint()
            if not isinstance(texture, unreal.Texture2D) or texture.blueprint_get_size_x() != stage_record['size'] or texture.blueprint_get_size_y() != stage_record['size']:
                raise RuntimeError('The imported iris texture has an unexpected size')
            texture.set_editor_property('srgb', not row['metadata']['linear_color'])
            texture.set_editor_property('compression_settings', unreal.TextureCompressionSettings.TC_BC7)
            library.set_metadata_tag(texture, 'MetaHumanMaker.IrisOwner', character.get_path_name())
            if not library.save_loaded_asset(texture, False):
                raise RuntimeError('Could not save the new iris texture')
            unreal.MaterialEditingLibrary.set_material_instance_texture_parameter_value(material, 'Iris Basecolor Baked', texture)
            for key, parameter in SCALARS.items():
                if key in stage_record['options']:
                    unreal.MaterialEditingLibrary.set_material_instance_scalar_parameter_value(material, parameter, stage_record['options'][key])
            unreal.MaterialEditingLibrary.set_material_instance_vector_parameter_value(material, 'Iris Color Multiply', unreal.LinearColor(*stage_record['options']['global_tint'], 1))
            unreal.MaterialEditingLibrary.update_material_instance(material)
            if not library.save_loaded_asset(material, False):
                raise RuntimeError('Could not save the refreshed iris binding')
            report['textures'].append(dict(material=material.get_path_name(), asset=texture.get_path_name(),
                                           source_sha256=row['sha256'], previous=row['previous_texture']))
            checkpoint()
        report.update(status='complete', eyes=character.get_editor_property('eyes_settings').export_text(),
                      current_materials={m.get_path_name(): look['uniforms'](unreal, m) for _, m in materials})
        checkpoint()
        return report
    except Exception as error:
        report.update(status='failed', error=str(error), rollback_errors=[])
        for material, state in snapshots:
            try:
                for field, values in state.items():
                    material.set_editor_property(field, values)
                unreal.MaterialEditingLibrary.update_material_instance(material)
                if not library.save_loaded_asset(material, False):
                    raise RuntimeError('Could not save restored eye material')
            except Exception as rollback_error:
                report['rollback_errors'].append(str(rollback_error))
        try:
            subsystem.commit_eyes_settings(character, original)
            if not library.save_loaded_asset(character, False):
                raise RuntimeError('Could not save restored Creator eyes')
        except Exception as rollback_error:
            report['rollback_errors'].append(str(rollback_error))
        report['previous_appearance_restored'] = not report['rollback_errors']
        checkpoint()
        raise
    finally:
        if owned:
            subsystem.remove_object_to_edit(character)
