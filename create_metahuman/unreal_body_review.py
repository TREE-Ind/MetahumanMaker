"""Verify the rendered body handed from Creator to an assembled character."""
import math,itertools


def render_points(mesh, *, source_model=False):
    """Read LOD0 render positions or the source positions used for rebuilds."""
    import unreal
    lod=unreal.GeometryScriptMeshReadLOD()
    lod.lod_type=(unreal.GeometryScriptLODType.SOURCE_MODEL if source_model
                  else unreal.GeometryScriptLODType.RENDER_DATA)
    lod.lod_index=0
    dynamic=unreal.DynamicMesh()
    result=unreal.GeometryScript_AssetUtils.copy_mesh_from_skeletal_mesh(
        mesh,dynamic,unreal.GeometryScriptCopyMeshFromAssetOptions(),lod)
    if result[1]!=unreal.GeometryScriptOutcomePins.SUCCESS:
        raise RuntimeError('Could not read the body LOD0 render mesh')
    _,positions,_=unreal.GeometryScript_MeshQueries.get_all_vertex_positions(dynamic,True)
    return [(p.x,p.y,p.z) for p in unreal.GeometryScript_List.convert_vector_list_to_array(positions)]


def compare(expected,actual,tolerance_cm=.002,*,allow_removed_vertices=False):
    """Check output positions and report coverage lost to native outfit masking.

    Only allow removed vertices when a native clothing build is known to prune
    covered body geometry. This does not certify correctness of the mask.
    """
    if not expected or not actual or not math.isfinite(tolerance_cm) or tolerance_cm<=0:
        raise ValueError('Supply nonempty body surfaces and a positive tolerance')
    def coverage(source,target):
        cells={}
        for point in target:
            if len(point)!=3 or not all(math.isfinite(v) for v in point):
                raise ValueError('Body render mesh contains invalid positions')
            key=tuple(math.floor(v/tolerance_cm) for v in point)
            cells.setdefault(key,[]).append(point)
        maximum=0.;missing=0
        for point in source:
            if len(point)!=3 or not all(math.isfinite(v) for v in point):
                raise ValueError('Body render mesh contains invalid positions')
            key=tuple(math.floor(v/tolerance_cm) for v in point);best=float('inf')
            for offset in itertools.product((-1,0,1),repeat=3):
                for other in cells.get(tuple(a+b for a,b in zip(key,offset)),[]):
                    best=min(best,math.dist(point,other))
            if best>tolerance_cm:missing+=1
            else:maximum=max(maximum,best)
        return dict(unmatched_vertices=missing,max_matched_error_mm=maximum*10)
    forward=coverage(expected,actual);reverse=coverage(actual,expected)
    return dict(matches=reverse['unmatched_vertices']==0 and (allow_removed_vertices or forward['unmatched_vertices']==0),
                complete_surface_coverage=forward['unmatched_vertices']==reverse['unmatched_vertices']==0,
                native_clothing_removal_allowed=bool(allow_removed_vertices),
                creator_vertices=len(expected),assembled_vertices=len(actual),
                creator_to_assembly=forward,assembly_to_creator=reverse,
                tolerance_mm=tolerance_cm*10,scope='LOD0 output positions; removed surface coverage, animation and shading need visual review')


def capture_creator_body(subsystem,character):
    import unreal
    actor=subsystem.spawn_meta_human_actor(character,True)
    if not actor:raise RuntimeError('Could not inspect the current Creator body')
    try:return render_points(actor.get_editor_property('body_component').get_skeletal_mesh_asset())
    finally:unreal.get_editor_subsystem(unreal.EditorActorSubsystem).destroy_actor(actor)
