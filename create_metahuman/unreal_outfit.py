"""Attach a reviewed native-skeleton outfit body to one owned assembly."""
import json


def import_runtime_body(fbx,native_body_path,destination,name):
    """Import the reviewed body against the assembly's persistent skeleton.

    Creator's editing skeleton and the generated runtime skeleton are separate
    assets. Use Unreal's importer to create the runtime part; never rewrite a
    shared plugin skeleton or its reference pose.
    """
    import unreal,hashlib
    from pathlib import Path
    file=Path(fbx).resolve();native=unreal.load_asset(native_body_path)
    if not file.is_file() or file.suffix.lower()!='.fbx' or not isinstance(native,unreal.SkeletalMesh) or not destination.startswith('/Game/'):
        raise ValueError('Choose the reviewed FBX, native runtime body and a project destination')
    skeleton=native.get_editor_property('skeleton');digest=hashlib.sha256(file.read_bytes()).hexdigest();path=destination+'/'+name
    existing=unreal.load_asset(path) if unreal.EditorAssetLibrary.does_asset_exist(path) else None
    if existing:
        if not isinstance(existing,unreal.SkeletalMesh) or existing.get_editor_property('skeleton')!=skeleton or unreal.EditorAssetLibrary.get_metadata_tag(existing,'MetaHumanMaker.OutfitFBX_SHA256')!=digest:
            raise ValueError('Inspect the existing runtime outfit before replacing it')
        post=native.get_editor_property('post_process_anim_blueprint')
        if existing.get_editor_property('post_process_anim_blueprint')!=post:
            existing.set_editor_property('post_process_anim_blueprint',post)
            if not unreal.EditorAssetLibrary.save_loaded_asset(existing,False):raise RuntimeError('Could not preserve native body post-processing')
        return existing.get_path_name()
    options=unreal.FbxImportUI();options.import_mesh=True;options.import_as_skeletal=True;options.import_animations=False;options.import_materials=False;options.import_textures=False;options.automated_import_should_detect_type=False;options.mesh_type_to_import=unreal.FBXImportType.FBXIT_SKELETAL_MESH;options.skeleton=skeleton;options.create_physics_asset=False;options.physics_asset=native.get_editor_property('physics_asset')
    for key,value in [('update_skeleton_reference_pose',False),('use_t0_as_ref_pose',False),('import_morph_targets',False)]:options.skeletal_mesh_import_data.set_editor_property(key,value)
    task=unreal.AssetImportTask();task.filename=str(file);task.destination_path=destination;task.destination_name=name;task.automated=True;task.options=options;task.save=True
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task]);assets=[unreal.load_asset(p) for p in task.imported_object_paths];mesh=next((a for a in assets if isinstance(a,unreal.SkeletalMesh)),None)
    if not mesh or mesh.get_editor_property('skeleton')!=skeleton:raise RuntimeError('The imported outfit did not acquire the native runtime skeleton')
    mesh.set_editor_property('post_process_anim_blueprint',native.get_editor_property('post_process_anim_blueprint'))
    unreal.EditorAssetLibrary.set_metadata_tag(mesh,'MetaHumanMaker.OutfitFBX_SHA256',digest)
    if not unreal.EditorAssetLibrary.save_loaded_asset(mesh,False):raise RuntimeError('Could not save the runtime outfit body')
    return mesh.get_path_name()


def attach(blueprint_path,mesh_path,material_path,*,character):
    import unreal
    library=unreal.EditorAssetLibrary
    bp=unreal.load_asset(blueprint_path);mesh=unreal.load_asset(mesh_path);material=unreal.load_asset(material_path)
    if not isinstance(bp,unreal.Blueprint) or not isinstance(mesh,unreal.SkeletalMesh) or not isinstance(material,unreal.MaterialInterface):
        raise ValueError('Choose the owned assembly, reviewed outfit body and its material')
    owner=library.get_metadata_tag(bp,'MetaHumanMaker.SourceCharacter')
    if owner and owner!=character:raise ValueError('The assembly belongs to another character')
    subsystem=unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem);data=unreal.SubobjectDataBlueprintFunctionLibrary
    def components():
        return list(dict.fromkeys(data.get_object(data.get_data(handle)) for handle in subsystem.k2_gather_subobject_data_for_blueprint(bp)))
    values=[c for c in components() if isinstance(c,unreal.SkeletalMeshComponent)]
    bodies=[c for c in values if c.get_name().removesuffix('_GEN_VARIABLE')=='Body'];faces=[c for c in values if c.get_name().removesuffix('_GEN_VARIABLE')=='Face']
    if len(bodies)!=1 or len(faces)!=1:raise ValueError('The assembly must have one native Body and Face template')
    body,face=bodies[0],faces[0];package=bp.get_path_name().split('.')[0]
    if body.get_path_name().split('.')[0]!=package:raise ValueError('Create a local body override before attaching an outfit; shared parent retained')
    previous=body.get_skeletal_mesh_asset();skin=body.get_material(0);overrides=list(body.get_editor_property('override_materials'));head=face.get_skeletal_mesh_asset().get_path_name()
    if not previous:raise ValueError('The assembly has no native body mesh')
    target_skeleton=previous.get_editor_property('skeleton');original_skeleton=mesh.get_editor_property('skeleton')
    if target_skeleton!=original_skeleton:raise ValueError('Import the outfit against the assembly runtime skeleton before attaching it')
    if not skin or skin.get_path_name().startswith('/Engine/Transient'):raise ValueError('Assemble the persistent native skin material before attaching clothing')
    tag='MetaHumanMaker.RetainedSourceOutfit';old_tag=library.get_metadata_tag(bp,tag)
    animation=body.get_editor_property('anim_class');lod_before=[];lod_count=unreal.get_editor_subsystem(unreal.SkeletalMeshEditorSubsystem).get_lod_count(mesh)
    report=dict(status='running',blueprint=bp.get_path_name(),source_character=character,previous_body=previous.get_path_name(),outfit_body=mesh.get_path_name(),native_skin=skin.get_path_name(),clothing_material=material.get_path_name(),outfit_lods=lod_count)
    try:
        bp.modify();body.modify();body.set_skeletal_mesh_asset(mesh);body.set_material(0,skin);body.set_material(1,material)
        for sync in components():
            if not isinstance(sync,unreal.LODSyncComponent) or sync.get_path_name().split('.')[0]!=package:continue
            mappings={key:value.copy() for key,value in sync.get_editor_property('custom_lod_mapping').items()}
            if 'Body' not in mappings:continue
            lod_before.append((sync,{key:value.copy() for key,value in mappings.items()}))
            row=mappings['Body'];row.set_editor_property('mapping',[min(int(index),lod_count-1) for index in row.get_editor_property('mapping')]);mappings['Body']=row
            sync.set_editor_property('custom_lod_mapping',mappings)
        unreal.BlueprintEditorLibrary.compile_blueprint(bp)
        actual=[c for c in components() if isinstance(c,unreal.SkeletalMeshComponent)]
        body=next(c for c in actual if c.get_name().removesuffix('_GEN_VARIABLE')=='Body');face=next(c for c in actual if c.get_name().removesuffix('_GEN_VARIABLE')=='Face')
        if body.get_skeletal_mesh_asset()!=mesh or face.get_skeletal_mesh_asset().get_path_name()!=head or body.get_editor_property('anim_class')!=animation:
            raise RuntimeError('The outfit attachment changed an unrelated face or animation binding')
        report.update(status='complete',face_mesh_unchanged=True,body_animation_preserved=True)
        library.set_metadata_tag(bp,tag,json.dumps(report))
        if not library.save_loaded_asset(bp,False):raise RuntimeError('Could not save the outfit assembly')
        if not library.save_loaded_asset(mesh,False):raise RuntimeError('Could not save the outfit runtime skeleton link')
    except BaseException:
        body.set_skeletal_mesh_asset(previous);body.set_editor_property('override_materials',overrides)
        for sync,mappings in lod_before:sync.set_editor_property('custom_lod_mapping',mappings)
        library.set_metadata_tag(bp,tag,old_tag);unreal.BlueprintEditorLibrary.compile_blueprint(bp);raise
    return report
