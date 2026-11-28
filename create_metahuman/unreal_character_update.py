"""Explicit in-place head/body update for one existing editable character.

Head updates require explicit rig replacement. Exact body-only updates audit
the existing face and rig state. Save a package backup and artist-state
snapshot before changing geometry. Rigging and assembly are separate actions.
"""
import json,hashlib,shutil,runpy,traceback,re
from pathlib import Path


def update(request_file):
    import unreal
    request_file=Path(request_file).resolve();request=json.loads(request_file.read_text())
    body_only=request.get('body_only',False)
    if not body_only and request.get('allow_replace_rig') is not True:raise ValueError('Explicitly authorize replacing the existing face rig')
    if body_only and not (request.get('exact_body_mesh') and request.get('update_body') and request.get('update_textures') is False):
        raise ValueError('Use an exact geometry-only update for the body')
    project=Path(unreal.Paths.get_project_file_path()).resolve()
    if project!=Path(request['expected_project']).resolve():raise ValueError('Open the linked character project')
    manifest_file=Path(request['manifest']).resolve();bundle=manifest_file.parent;manifest=json.loads(manifest_file.read_text())
    character=unreal.load_asset(request['character'])
    if not isinstance(character,unreal.MetaHumanCharacter):raise ValueError('Choose an existing MetaHuman Character')
    subsystem=unreal.get_editor_subsystem(unreal.MetaHumanCharacterEditorSubsystem)
    if not subsystem.is_object_added_for_editing(character):raise ValueError('Open this character for editing before updating it')
    state=json.loads(unreal.CreateMHCharacterLibrary.inspect_character(character))
    if state.get('rig_request_pending') or state.get('texture_request_pending'):raise ValueError('Observe the active native request before editing')
    persist_preview=getattr(unreal.CreateMHCharacterLibrary,'commit_parametric_body_preview_dna',None)
    if request.get('exact_body_mesh') and state.get('has_body_dna') and persist_preview is None:
        raise RuntimeError('Update the native bridge before editing a body with embedded DNA')
    action_id=request.get('action_id','')
    if action_id and not re.fullmatch(r'[a-f0-9]{12}',action_id):raise ValueError('Use a twelve-digit hexadecimal action ID')
    output=request_file.parent/('NativeUpdate-'+action_id if action_id else 'NativeUpdate');output.mkdir(exist_ok=True)
    receipt=output/'receipt.json'
    if receipt.exists():raise ValueError('Inspect the original update receipt before repeating')
    report=dict(status='running',action='CHARACTER_GEOMETRY_UPDATE',character=character.get_path_name(),phase='backup',same_character=True,rig_replacement_requested=not body_only,
                request_sha256=hashlib.sha256(request_file.read_bytes()).hexdigest(),local_geometry_witness=request.get('local_geometry_witness'))
    def write():receipt.write_text(json.dumps(report,indent=2))
    write()
    try:
        root=Path(__file__).parent;api=runpy.run_path(str(root/'unreal_import.py'))
        runpy.run_path(str(root/'resource_budget.py'))['require']('existing character geometry update',2*1024**3)
        animated_records=[]
        for group in ((('CM1','CM2','CM3'),('WM1','WM2','WM3')) if request.get('update_textures',True) else ()):
            present=[kind for kind in group if (bundle/'Maps'/(manifest['name']+'_'+kind+'.png')).is_file()]
            if present and len(present)!=3:raise ValueError('Export all three '+group[0][:2]+' maps before updating the character')
            for kind in present:
                file=bundle/'Maps'/(manifest['name']+'_'+kind+'.png')
                animated_records.append({'kind':kind,'snapshot':'Maps/'+file.name,'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),'encoding':request.get('animated_encoding',manifest.get('animated_encodings',{})).get(kind,'FULL')})
        animated={}
        if animated_records:
            for kind in ('ALBEDO','NORMAL'):
                file=bundle/'Maps'/(manifest['name']+'_'+kind+'.png')
                if file.is_file():animated_records.append({'kind':kind,'snapshot':'Maps/'+file.name,'sha256':hashlib.sha256(file.read_bytes()).hexdigest()})
            animated=runpy.run_path(str(root/'unreal_native_animated.py'))['prepare']({'maps':animated_records,'animated_input_root':str(bundle),'animated_normal_base':manifest.get('animated_normal_base'),'image_python':request.get('image_python',manifest.get('image_python',''))},output)
            report['animated_map_encoding']=animated;write()
        if not unreal.EditorAssetLibrary.save_loaded_asset(character,False):raise RuntimeError('Save current character edits before updating')
        source=Path(unreal.Paths.project_content_dir()).resolve()/(character.get_path_name().split('.')[0].removeprefix('/Game/')+'.uasset')
        backup=output/'before-character.uasset'
        if backup.exists():raise ValueError('Retain the preceding character backup')
        shutil.copy2(source,backup)
        with backup.open('rb') as stream:backup_sha=hashlib.file_digest(stream,'sha256').hexdigest()
        report['backup']=str(backup);report['backup_sha256']=backup_sha
        (output/'artist-before.json').write_text(unreal.CreateMHArtistLibrary.snapshot_object(character))
        destination=character.get_path_name().rsplit('/',1)[0]+'/Inputs'+('/Update_'+action_id if action_id else '')
        options=unreal.FbxImportUI();options.import_mesh=True;options.import_as_skeletal=False;options.import_materials=False;options.import_textures=False;options.automated_import_should_detect_type=False;options.mesh_type_to_import=unreal.FBXImportType.FBXIT_STATIC_MESH
        options.static_mesh_import_data.combine_meshes=True;options.static_mesh_import_data.generate_lightmap_u_vs=False;options.static_mesh_import_data.remove_degenerates=False
        meshes={}
        update_body=request.get('update_body',True)
        inputs=[('head',manifest['mesh'])]+([('body',manifest['body_mesh'])] if update_body else [])
        for role,relative in inputs:
            file=(bundle/relative).resolve()
            if not file.is_relative_to(bundle) or not file.is_file():raise ValueError('Keep geometry inputs inside the exported bundle')
            name='AcceptedFace' if role=='head' else 'RegularBody';path=destination+'/'+name
            if unreal.EditorAssetLibrary.does_asset_exist(path):raise ValueError('Inspect existing in-place update inputs before replacing them')
            task=unreal.AssetImportTask();task.filename=str(file);task.destination_path=destination;task.destination_name=name;task.automated=True;task.save=True;task.options=options
            unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task]);paths=list(task.imported_object_paths)
            if len(paths)!=1:raise RuntimeError('Could not import the accepted '+role+' template')
            meshes[role]=unreal.load_asset(paths[0])
        report['phase']='regular_body_and_head';write()
        if state['rig_state']=='RIGGED' and not body_only:subsystem.remove_face_rig(character)
        if update_body:
            code,body_vertices=subsystem.get_mesh_for_body_conforming_from_template(character,meshes['body'],meshes['head'],True)
            if code!=unreal.ImportErrorCode.SUCCESS:raise RuntimeError('Regular body UV correspondence failed: '+str(code))
            if request.get('exact_body_mesh',False):
                # Local surface repairs already have accepted pose and joint
                # placement. Preserve that mesh instead of fitting the body
                # model again and potentially changing the repaired region.
                if not subsystem.set_body_mesh(character,body_vertices,False):raise RuntimeError('Exact native body mesh update failed')
                report['body_geometry_mode']='EXACT_NEUTRAL_MESH'
            else:
                if not subsystem.conform_body_to_target(character,body_vertices,[],True,True):raise RuntimeError('Regular body conform failed')
                report['body_geometry_mode']='CONFORM_TO_TARGET'
            subsystem.commit_body_state(character)
        vertices=request['geometry']['vertices'];params=unreal.MetaHumanCharacterFitToVerticesParams();fit=params.get_editor_property('options')
        fit.set_editor_property('alignment_options',unreal.MetaHumanAlignmentOptions.NONE);fit.set_editor_property('disable_high_frequency_delta',True);fit.set_editor_property('adapt_neck',False);params.set_editor_property('options',fit)
        for role,field in [('head','head_vertices'),('eye_left','left_eye_vertices'),('eye_right','right_eye_vertices'),('teeth','teeth_vertices')]:
            if role in vertices:setattr(params,field,[unreal.Vector(*p) for p in vertices[role]])
        if not body_only:
            if not subsystem.fit_state_to_target_vertices(character,params):raise RuntimeError('Accepted face and eye conform failed')
            subsystem.commit_face_state(character)
        report['head_geometry']=api['audit_head_conform'](character,vertices,output/'head-conform-state.json')
        if report['head_geometry'].get('within_native_precision') is False:raise RuntimeError('Native head differs from accepted geometry; inspect the retained audit')
        if body_only:
            current_state=json.loads(unreal.CreateMHCharacterLibrary.inspect_character(character))
            if current_state.get('rig_state')!=state.get('rig_state') or current_state.get('has_face_dna')!=state.get('has_face_dna'):
                raise RuntimeError('The body update changed the existing face rig state')
            report['face_rig_preserved']=True
        if update_body and request.get('exact_body_mesh',False):
            report['body_geometry']=api['audit_body_conform'](character,manifest['body_vertices'],output/'body-conform-state')
            if report['body_geometry'].get('within_native_precision') is not True:raise RuntimeError('Native body differs from accepted geometry; inspect the retained body audit')
            if state.get('has_body_dna'):
                dna_files=list((output/'body-conform-state').glob('*.dna'))
                if len(dna_files)!=1 or not persist_preview(character,str(dna_files[0])):
                    raise RuntimeError('Could not persist the verified neutral shape in the Character body DNA')
                preview=runpy.run_path(str(root/'unreal_body_review.py'))
                report['creator_body_preview']=preview['compare'](manifest['body_vertices'],preview['capture_creator_body'](subsystem,character))
                if not report['creator_body_preview']['matches']:
                    raise RuntimeError('Creator render geometry differs from the verified body DNA')
        if request.get('update_textures',True) is False:
            if not unreal.EditorAssetLibrary.save_loaded_asset(character,False):raise RuntimeError('Could not save updated geometry')
            subsystem.assemble_for_preview(character)
            report.update(status='complete',phase='body_updated' if body_only else 'needs_full_rig',body_policy=request['body_policy'],updated_textures=[],character_asset_unchanged=True,skin_settings_preserved=True)
            write();return report
        report['phase']='accepted_skin_maps';write()
        settings=character.get_editor_property('skin_settings').copy();overrides=settings.get_editor_property('texture_material_overrides').copy();textures=overrides.get_editor_property('texture_overrides').copy()
        updated=[]
        roughness={}
        for role,suffix,enum_type,prefix in [('face','',unreal.FaceTextureType,''),('body','_Body',unreal.BodyTextureType,'BODY_')]:
            values=dict(textures.get_editor_property(role))
            for kind in ('ALBEDO','NORMAL','CAVITY','ROUGHNESS')+(('CM1','CM2','CM3','WM1','WM2','WM3') if role=='face' else ()):
                name=manifest['name']+suffix+'_'+kind;file=bundle/'Maps'/(name+'.png')
                if not file.exists():continue
                if kind in animated:file=Path(animated[kind]['file'])
                task=unreal.AssetImportTask();task.filename=str(file);task.destination_path=character.get_path_name().rsplit('/',1)[0]+'/Maps';task.destination_name=name;task.automated=True;task.save=False;task.replace_existing=True
                unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task]);paths=list(task.imported_object_paths)
                if not paths:raise RuntimeError('Could not update '+name)
                texture=unreal.load_asset(paths[0]);texture.set_editor_property('srgb',kind=='ALBEDO')
                texture.set_editor_property('compression_settings',unreal.TextureCompressionSettings.TC_NORMALMAP if kind=='NORMAL' else unreal.TextureCompressionSettings.TC_DEFAULT if kind=='ALBEDO' else unreal.TextureCompressionSettings.TC_MASKS)
                if kind in animated:texture.set_editor_property('compression_settings',unreal.TextureCompressionSettings.TC_BC7)
                if kind=='NORMAL':texture.set_editor_property('flip_green_channel',False)
                if not unreal.EditorAssetLibrary.save_loaded_asset(texture,False):raise RuntimeError('Could not save '+name)
                if kind=='ROUGHNESS':
                    roughness['HEAD' if role=='face' else 'BODY']=texture
                    continue
                field=prefix+('BASE_COLOR' if kind=='ALBEDO' else kind)
                if kind=='ALBEDO':field=prefix+'BASECOLOR'
                if kind.startswith('CM'):field='BASECOLOR_ANIMATED_'+kind
                if kind.startswith('WM'):field='NORMAL_ANIMATED_'+kind
                values[getattr(enum_type,field)]=texture;updated.append(texture.get_path_name())
            textures.set_editor_property(role,values)
        overrides.set_editor_property('texture_overrides',textures);overrides.set_editor_property('enable_texture_overrides',True)
        if overrides.get_editor_property('enable_material_overrides'):
            skin_api=runpy.run_path(str(root/'unreal_roughness.py'))
            retained_body=skin_api['retain_body_texture_inputs'](character,overrides,skin_api['capture'](character))
            if retained_body:
                materials=overrides.get_editor_property('material_overrides').copy();materials.set_editor_property('body',retained_body);overrides.set_editor_property('material_overrides',materials)
        settings.set_editor_property('texture_material_overrides',overrides);subsystem.commit_skin_settings(character,settings)
        if roughness:report['roughness_materials']=runpy.run_path(str(root/'unreal_roughness.py'))['apply'](character,roughness,manifest.get('roughness_response'))
        if request.get('native_eyes'):
            report['native_eyes']=api['apply_eye_settings'](character,subsystem,request['native_eyes'])
        if not unreal.EditorAssetLibrary.save_loaded_asset(character,False):raise RuntimeError('Could not save updated character')
        subsystem.assemble_for_preview(character)
        report.update(status='complete',phase='needs_full_rig',body_policy=request['body_policy'],updated_textures=updated,character_asset_unchanged=True)
    except Exception:report.update(status='failed',error=traceback.format_exc())
    write();return report
