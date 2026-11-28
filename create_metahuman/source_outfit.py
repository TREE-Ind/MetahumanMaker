"""Retain an explicitly reviewed source surface and skin it to a native rig.

Partitioning accepts face IDs supplied by an artist or an inspected proposal.
It does not infer which triangles are clothing. Binding transfers weights from
a registered rigged surface; it is not cloth simulation or an automatic fit.
"""
import hashlib,json
import numpy as np
import bpy
from mathutils.bvhtree import BVHTree
from . import mesh_ops


def retain_faces(context, source, face_ids, *, name='Retained Source Outfit', retain_deformation=False):
    modifiers_ok=retain_deformation and all(modifier.type=='ARMATURE' for modifier in source.modifiers)
    if source.type != 'MESH' or (source.modifiers and not modifiers_ok) or source.data.shape_keys:
        raise ValueError('Use an unmodified source mesh for exact surface retention')
    ids=np.asarray(face_ids,dtype=np.int64)
    if ids.ndim!=1 or not len(ids) or len(np.unique(ids))!=len(ids) or ids.min()<0 or ids.max()>=len(source.data.polygons):
        raise ValueError('Supply unique, valid source face IDs')
    ids=np.sort(ids);mesh=source.data
    coords=mesh_ops.coordinates(source,world=False)
    sizes=np.asarray([len(mesh.polygons[int(i)].vertices) for i in ids])
    loops=np.concatenate([np.arange(mesh.polygons[int(i)].loop_start,mesh.polygons[int(i)].loop_start+mesh.polygons[int(i)].loop_total) for i in ids])
    loop_vertices=np.empty(len(mesh.loops),np.int32);mesh.loops.foreach_get('vertex_index',loop_vertices)
    used,remapped=np.unique(loop_vertices[loops],return_inverse=True)
    faces=np.split(remapped,np.cumsum(sizes)[:-1])
    data=bpy.data.meshes.new(name);obj=None
    try:
        data.from_pydata(coords[used].tolist(),[],[f.tolist() for f in faces]);data.update()
        for material in mesh.materials:data.materials.append(material)
        data.polygons.foreach_set('material_index',[mesh.polygons[int(i)].material_index for i in ids])
        data.polygons.foreach_set('use_smooth',[mesh.polygons[int(i)].use_smooth for i in ids])
        for layer in mesh.uv_layers:
            values=np.empty(len(mesh.loops)*2,np.float32);layer.data.foreach_get('uv',values)
            data.uv_layers.new(name=layer.name).data.foreach_set('uv',values.reshape(-1,2)[loops].ravel())
        if mesh.uv_layers.active:data.uv_layers.active=data.uv_layers[mesh.uv_layers.active.name]
        normals=np.empty(len(mesh.loops)*3,np.float32);mesh.corner_normals.foreach_get('vector',normals)
        data.normals_split_custom_set(normals.reshape(-1,3)[loops].tolist())
        data.attributes.new('cm_source_vertex_id','INT','POINT').data.foreach_set('value',used)
        data.attributes.new('cm_source_face_id','INT','FACE').data.foreach_set('value',ids)
        obj=bpy.data.objects.new(name,data);context.collection.objects.link(obj);obj.matrix_world=source.matrix_world.copy()
        if retain_deformation:
            groups=[obj.vertex_groups.new(name=group.name) for group in source.vertex_groups]
            for index,source_id in enumerate(used):
                for membership in mesh.vertices[int(source_id)].groups:
                    groups[membership.group].add([index],membership.weight,'REPLACE')
            for original in source.modifiers:
                modifier=obj.modifiers.new(original.name,'ARMATURE');modifier.object=original.object
                modifier.use_deform_preserve_volume=original.use_deform_preserve_volume
        actual=mesh_ops.coordinates(obj,world=False)
        if not np.array_equal(actual,coords[used]):raise ValueError('Retained source positions changed')
        obj['cm_outfit_source']=source
        obj['cm_outfit_retention']='Original positions, topology, UVs and material assignments for selected faces'
        obj['cm_outfit_position_sha256']=hashlib.sha256(actual.astype('<f8').tobytes()).hexdigest()
        return obj
    except BaseException:
        if obj:bpy.data.objects.remove(obj,do_unlink=True)
        if not data.users:bpy.data.meshes.remove(data)
        raise


def bind_to_surface(context, outfit, driver, armature, *, max_distance=.3, max_influences=8):
    """Transfer barycentric skin weights without moving outfit vertices."""
    if outfit.vertex_groups or outfit.modifiers:raise ValueError('Bind a fresh retained outfit without existing deformation')
    if armature.type!='ARMATURE' or driver.find_armature()!=armature:raise ValueError('Choose a rigged driver and its matching armature')
    if not np.isfinite(max_distance) or max_distance<=0 or max_influences<1:raise ValueError('Choose positive binding limits')
    before=mesh_ops.coordinates(outfit)
    mesh=driver.data;mesh.calc_loop_triangles()
    triangles=np.asarray([t.vertices[:] for t in mesh.loop_triangles],np.int32)
    vertices=mesh_ops.coordinates(driver)
    tree=BVHTree.FromPolygons(vertices.tolist(),triangles.tolist(),all_triangles=True)
    unique,inverse=np.unique(before,axis=0,return_inverse=True)
    hits=[tree.find_nearest(tuple(p),max_distance) for p in unique]
    missing=sum(hit[0] is None for hit in hits)
    if missing:raise ValueError(f'{missing} outfit positions lie beyond the binding distance; review registration')
    points=np.asarray([h[0][:] for h in hits]);facets=np.asarray([h[2] for h in hits],np.int32)
    tri=vertices[triangles[facets]];ab=tri[:,1]-tri[:,0];ac=tri[:,2]-tri[:,0];ap=points-tri[:,0]
    dot=lambda a,b:np.einsum('ij,ij->i',a,b)
    aa=dot(ab,ab);bb=dot(ab,ac);cc=dot(ac,ac);d=dot(ap,ab);e=dot(ap,ac)
    denominator=aa*cc-bb*bb
    if np.any(abs(denominator)<1e-24):raise ValueError('Binding driver contains degenerate witness triangles')
    v=(cc*d-bb*e)/denominator;w=(aa*e-bb*d)/denominator
    bary=np.maximum(np.column_stack((1-v-w,v,w)),0);bary/=bary.sum(1)[:,None]
    names={g.index:g.name for g in driver.vertex_groups if g.name in armature.data.bones}
    source=[[(names[g.group],g.weight) for g in p.groups if g.group in names and g.weight>1e-7] for p in mesh.vertices]
    weights=[]
    for index,triangle in enumerate(triangles[facets]):
        row={}
        for corner,vertex in enumerate(triangle):
            for name,value in source[int(vertex)]:row[name]=row.get(name,0)+float(bary[index,corner])*value
        best=sorted(row.items(),key=lambda x:x[1],reverse=True)[:max_influences];total=sum(x[1] for x in best)
        if total<1e-8:raise ValueError('Binding witness has no usable native bone weights')
        weights.append([(name,value/total) for name,value in best])
    groups={}
    try:
        for index,row in enumerate(inverse):
            for name,value in weights[int(row)]:
                if name not in groups:groups[name]=outfit.vertex_groups.new(name=name)
                groups[name].add([index],value,'REPLACE')
        modifier=outfit.modifiers.new('Native Body Skinning','ARMATURE');modifier.object=armature
        if not np.array_equal(before,mesh_ops.coordinates(outfit)):raise ValueError('Binding changed the retained rest positions')
    except BaseException:
        for modifier in list(outfit.modifiers):outfit.modifiers.remove(modifier)
        for group in list(outfit.vertex_groups):outfit.vertex_groups.remove(group)
        raise
    report=dict(method='BARYCENTRIC_NATIVE_SURFACE_WEIGHTS',vertices=len(before),unique_positions=len(unique),max_influences=max_influences,max_residual=float(np.linalg.norm(unique-points,axis=1).max()),rest_positions_unchanged=True)
    outfit['cm_outfit_binding']=json.dumps(report)
    return report


def retarget_rest(context,outfit,source_rig,target_rig):
    """Fit retained clothing between corresponding native skeleton rest frames.

    Bind on the registered source-pose body first. This changes clothing's pose
    through its skin weights, retaining the target body's stock geometry and
    every clothing UV, polygon and material assignment.
    """
    if outfit.find_armature()!=source_rig or source_rig.type!='ARMATURE' or target_rig.type!='ARMATURE':
        raise ValueError('Choose the bound source rig and a corresponding target rig')
    if outfit.data.shape_keys:raise ValueError('Retarget a retained neutral outfit without shape keys')
    for rig in (source_rig,target_rig):
        # FBX decomposition leaves tiny basis translations in bone units.
        # Compare translation in world meters and dimensionless linear terms.
        scale=np.asarray(rig.matrix_world)[:3,:3]
        if any(np.linalg.norm(scale@np.asarray(bone.matrix_basis)[:3,3])>2e-6 or
               not np.allclose(np.asarray(bone.matrix_basis)[:3,:3],np.eye(3),atol=1e-4,rtol=0) for bone in rig.pose.bones):
            raise ValueError('Return both clothing drivers to their rest poses before retargeting')
    before=mesh_ops.coordinates(outfit);output=np.zeros_like(before);total=np.zeros(len(before))
    memberships={}
    for vertex in outfit.data.vertices:
        for group in vertex.groups:
            if group.weight>1e-8:memberships.setdefault(group.group,[]).append((vertex.index,group.weight))
    for index,values in memberships.items():
        name=outfit.vertex_groups[index].name
        if name not in source_rig.data.bones or name not in target_rig.data.bones:
            raise ValueError('Missing corresponding clothing bone: '+name)
        a=source_rig.matrix_world@source_rig.data.bones[name].matrix_local
        b=target_rig.matrix_world@target_rig.data.bones[name].matrix_local
        matrix=np.asarray(b@a.inverted(),dtype=float)
        if not np.isfinite(matrix).all() or np.linalg.det(matrix[:3,:3])<=0:
            raise ValueError('Invalid clothing rest-frame transform: '+name)
        ids=np.asarray([v[0] for v in values],int);weight=np.asarray([v[1] for v in values])
        output[ids]+=(before[ids]@matrix[:3,:3].T+matrix[:3,3])*weight[:,None];total[ids]+=weight
    if np.any(abs(total-1)>1e-4):raise ValueError('Normalize all clothing skin weights before rest retargeting')
    output/=total[:,None]
    if not np.isfinite(output).all():raise ValueError('Clothing rest retarget produced invalid coordinates')
    original=np.empty(len(outfit.data.vertices)*3,np.float32);outfit.data.vertices.foreach_get('co',original)
    modifiers=[modifier for modifier in outfit.modifiers if modifier.type=='ARMATURE' and modifier.object==source_rig]
    try:
        outfit.data.vertices.foreach_set('co',mesh_ops.to_local(outfit,output).ravel())
        for modifier in modifiers:modifier.object=target_rig
        outfit.data.update();context.view_layer.update()
        if not np.allclose(mesh_ops.evaluated_coordinates(context,outfit),output,atol=2e-6,rtol=0):
            raise ValueError('The target rig changes clothing outside the accepted rest-frame transfer')
    except BaseException:
        outfit.data.vertices.foreach_set('co',original)
        for modifier in modifiers:modifier.object=source_rig
        outfit.data.update();raise
    report=dict(method='CORRESPONDING_NATIVE_REST_FRAMES',bones=len(memberships),
        max_movement=float(np.linalg.norm(output-before,axis=1).max()),uvs_and_topology_unchanged=True)
    outfit['cm_outfit_rest_retarget']=json.dumps(report)
    return report


def transfer_vertex_mask_uv(source,target,mask,tolerance=3e-6):
    """Transfer conservative body coverage across reordered native exports.

    Require matching UV witnesses. Conflicting seam witnesses retain the body
    surface rather than incorrectly cutting exposed skin away.
    """
    mask=np.asarray(mask,bool)
    if mask.shape!=(len(source.data.vertices),):raise ValueError('Coverage must match the source driver vertices')
    def layout(obj):
        if not obj.data.uv_layers.active:raise ValueError('Both body drivers need their native primary UVs')
        uv=np.empty(len(obj.data.loops)*2,np.float32);obj.data.uv_layers.active.data.foreach_get('uv',uv)
        ids=np.empty(len(obj.data.loops),np.int32);obj.data.loops.foreach_get('vertex_index',ids)
        return uv.reshape(-1,2),ids
    uv,ids=layout(source);buckets={}
    for point,index in zip(uv,ids):buckets.setdefault(tuple(np.rint(point/tolerance).astype(int)),[]).append((point,mask[index]))
    target_uv,target_ids=layout(target);values=np.ones(len(target.data.vertices),bool);cached={}
    for point,index in zip(target_uv,target_ids):
        key=tuple(point)
        if key not in cached:
            cell=np.rint(point/tolerance).astype(int)
            witnesses=[value for x in (-1,0,1) for y in (-1,0,1) for candidate,value in buckets.get(tuple(cell+[x,y]),[]) if np.linalg.norm(point-candidate)<=tolerance]
            if not witnesses:raise ValueError('Native driver UV layouts differ; review coverage before cropping')
            cached[key]=all(witnesses)
        values[index]&=cached[key]
    return values


def fit_clearance(context,outfit,targets,*,clearance=.002,max_move=.04,mask=None,iterations=3):
    """Bounded skin collision repair on clothing, preserving native anatomy.

    This uses outward normals of the selected skin surfaces. Select only the
    relevant garment region when other skin is intentionally hidden. It is a
    rest-pose fit, not a cloth simulation or a motion-clearance guarantee.
    """
    from . import geometry
    if not 0<clearance<max_move or not np.isfinite(max_move):raise ValueError('Choose positive, bounded clothing clearance')
    before=mesh_ops.coordinates(outfit);count=len(before)
    allowed=np.ones(count,bool) if mask is None else np.asarray(mask,bool)
    if allowed.shape!=(count,):raise ValueError('Clearance mask must match garment vertices')
    vertices=[];faces=[]
    for target in targets:
        points=mesh_ops.evaluated_coordinates(context,target)
        if len(points)!=len(target.data.vertices):raise ValueError('Use base skin surfaces for clothing clearance')
        target.data.calc_loop_triangles();offset=len(vertices);vertices.extend(points.tolist())
        faces.extend([[int(v)+offset for v in triangle.vertices] for triangle in target.data.loop_triangles])
    if not faces:raise ValueError('Choose outward-facing skin surfaces')
    tree=BVHTree.FromPolygons(vertices,faces,all_triangles=True)
    outfit.data.calc_loop_triangles();tri=np.asarray([t.vertices[:] for t in outfit.data.loop_triangles],int)
    _,weld,counts=np.unique(before,axis=0,return_inverse=True,return_counts=True)
    guard=geometry.SurfaceStepGuard(before,tri,weld);current=before.copy();edges=mesh_ops.edges(outfit);moved=set()
    for _ in range(max(1,min(int(iterations),8))):
        trial=current.copy()
        for index in np.flatnonzero(allowed):
            hit,normal,_face,distance=tree.find_nearest(tuple(current[index]),max_move)
            if hit is None:continue
            normal=np.asarray(normal);signed=float((current[index]-np.asarray(hit))@normal)
            if signed<clearance:
                delta=normal*(clearance-signed);trial[index]+=delta;moved.add(int(index))
        delta=trial-before
        for _smooth in range(2):delta=delta*.65+geometry.neighbor_average(delta,edges)*.35
        delta[~allowed]=0
        total=np.linalg.norm(delta,axis=1);delta*=np.minimum(1,max_move/np.maximum(total,1e-12))[:,None]
        shared=np.column_stack([np.bincount(weld,weights=delta[:,axis],minlength=len(counts))/counts for axis in range(3)])
        current=guard.limit(current,before+shared[weld])
    outfit.data.vertices.foreach_set('co',mesh_ops.to_local(outfit,current).ravel());outfit.data.update()
    report=dict(method='BOUNDED_SKIN_CLEARANCE',corrected_vertices=len(moved),
        clearance_m=clearance,maximum_movement=float(np.linalg.norm(current-before,axis=1).max()),
        limited_vertex_steps=guard.limited_vertices,uvs_and_topology_unchanged=True)
    outfit['cm_outfit_clearance']=json.dumps(report)
    return report


def restore_export_root(context,rig,name='root'):
    """Restore the native root Blender can represent as an armature object.

    The FBX exporter strips the special Armature object. Keep the native root
    as a real identity bone, preserving every existing bone's rest matrix.
    """
    from mathutils import Matrix
    if rig.type!='ARMATURE' or context.mode!='OBJECT':raise ValueError('Choose the rest-pose armature in Object Mode')
    if name in rig.data.bones:
        if rig.data.bones[name].parent:raise ValueError('The native root must have no parent')
        return False
    roots=[bone.name for bone in rig.data.bones if not bone.parent]
    if not roots:raise ValueError('The imported armature has no root to preserve')
    matrices={bone.name:np.asarray(bone.matrix_local).copy() for bone in rig.data.bones}
    with mesh_ops.selection_state(context):
        mesh_ops.activate(context,rig)
        try:
            bpy.ops.object.mode_set(mode='EDIT')
            root=rig.data.edit_bones.new(name);root.head=(0,0,0);root.tail=(0,.01,0)
            for child in roots:
                bone=rig.data.edit_bones[child];bone.parent=root;bone.matrix=Matrix(matrices[child])
        finally:
            if context.mode!='OBJECT':bpy.ops.object.mode_set(mode='OBJECT')
    world=np.asarray(rig.matrix_world)
    if any(not np.allclose(world@np.asarray(rig.data.bones[key].matrix_local),world@matrix,atol=2e-6,rtol=0) for key,matrix in matrices.items()):
        raise ValueError('Native root restoration changed an existing bone rest frame')
    return True
