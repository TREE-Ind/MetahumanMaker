"""Evaluate authored arm morphs on a disposable Unreal preview component."""

import math


def evaluate_sample(component, clip, seconds, morph_weights):
    """Apply a review pose on an isolated skeletal component and capture LOD0.

    Explicit weights let the reviewer verify the authored mesh deltas before
    connecting gameplay drivers. This function changes component preview state.
    """
    import unreal

    if not isinstance(clip, unreal.AnimSequence) or not math.isfinite(seconds) or not 0<=seconds<=clip.get_play_length():
        raise ValueError('Supply a valid animation and sample time')
    component.set_forced_lod(1)
    component.set_update_animation_in_editor(True)
    component.play_animation(clip,False)
    component.set_play_rate(0.)
    component.set_position(seconds,False)
    if not unreal.CreateMHExpressionLibrary.refresh_editor_preview_pose(component):
        raise RuntimeError('Could not evaluate the sampled component pose')
    if callable(morph_weights):
        morph_weights=morph_weights(component)
    if any(not isinstance(name,str) or not name or not math.isfinite(weight) or not 0<=weight<=1
           for name,weight in morph_weights.items()):
        raise ValueError('Supply named morph targets with weights from zero to one')
    component.clear_morph_targets()
    for name,weight in morph_weights.items():
        component.set_morph_target(name,weight)
    lod=unreal.GeometryScriptMeshReadLOD(lod_type=unreal.GeometryScriptLODType.RENDER_DATA,lod_index=0)
    options=unreal.GeometryScriptCopyMeshFromComponentOptions(requested_lod=lod)
    mesh=unreal.DynamicMesh()
    result=unreal.GeometryScript_SceneUtils.copy_mesh_from_component(component,mesh,options,False)
    if unreal.GeometryScriptOutcomePins.SUCCESS not in result:
        raise RuntimeError('Could not capture the skinned LOD0 review mesh')
    _,points,gaps=unreal.GeometryScript_MeshQueries.get_all_vertex_positions(mesh,False)
    if gaps:
        raise RuntimeError('The review mesh is missing vertex IDs')
    return [(p.x,p.y,p.z) for p in unreal.GeometryScript_List.convert_vector_list_to_array(points)]
