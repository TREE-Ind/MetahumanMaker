"""Deterministic coupled neck/torso registration against a supplied body scan."""
import numpy as np
from . import mesh_ops as m, workflow, anatomy, geometry


def fit(context, source, *, neck_top, torso_bottom, torso_half_width,
        maximum_distance=.08, iterations=40, head_protection=None, surface_tolerance_mm=2., layer_name="Body Surface Join", guarded_path=False):
    """Repeatable source join; retain the preceding accepted keys on failure."""
    s,f=context.scene.cm_settings,context.scene.cm_features;previous=[]
    for obj in (s.result,f.body_result):
        key=obj.data.shape_keys.key_blocks.get(layer_name) if obj and obj.data.shape_keys else None
        if key:previous.append((key,key.value));key.value=0
    context.view_layer.update()
    try:return _fit(context,source,neck_top=neck_top,torso_bottom=torso_bottom,
                    torso_half_width=torso_half_width,maximum_distance=maximum_distance,iterations=iterations,
                    head_protection=head_protection,surface_tolerance_mm=surface_tolerance_mm,layer_name=layer_name,guarded_path=guarded_path)
    except BaseException:
        for key,value in previous:key.value=value
        context.view_layer.update();raise


def _fit(context, source, *, neck_top, torso_bottom, torso_half_width,
         maximum_distance, iterations, head_protection, surface_tolerance_mm,layer_name,guarded_path):
    """Constrain a welded head/body collar to the actual source surface.

    Keep the detailed anterior face and limbs fixed. Solve both sides of the
    shared boundary together; UV duplicates share one physical unknown. No
    topology changes or reference edits occur. Return measured surface errors.
    Explicit region heights use the aligned upright reference's world units.
    """
    s,f=context.scene.cm_settings,context.scene.cm_features
    if s.part!='FULL_BODY' or not torso_bottom<neck_top or not .01<maximum_distance<=.1:
        raise ValueError('Review the upright body reference and bounded collar region')
    objects=(s.result,f.body_result);templates=(s.template,f.body_template)
    current=[m.evaluated_coordinates(context,o) for o in objects]
    protected=np.zeros(len(current[0]),bool) if head_protection is None else np.asarray(head_protection,bool)
    if protected.shape!=(len(current[0]),):raise ValueError('Head protection must match accepted head vertices')
    if not .05<=surface_tolerance_mm<=2:raise ValueError('Use a source surface tolerance between 0.05 and 2 millimeters')
    hi,bi=anatomy.match_neck(current[0],workflow.neck_ring(objects[0]),current[1],workflow.neck_ring(objects[1],False))
    weld=geometry.coupled_vertex_families(m.coordinates(templates[0]),m.coordinates(templates[1]),hi,bi)
    count=int(weld.max())+1
    counts=np.bincount(weld,minlength=count);split=len(current[0]);original=np.concatenate(current)
    def physical(p):return np.column_stack([np.bincount(weld,weights=p[:,i],minlength=count)/counts for i in range(3)])
    p=physical(original);initial=p.copy()
    edges=[]
    for offset,o in zip((0,split),objects):edges.extend((np.array(e.vertices)+offset).tolist() for e in o.data.edges)
    edges=np.unique(np.sort(weld[np.asarray(edges)],axis=1),axis=0);edges=edges[edges[:,0]!=edges[:,1]]
    degree=np.bincount(edges.ravel(),minlength=count)
    front=np.asarray({'X':(1,0,0),'-X':(-1,0,0),'Y':(0,1,0),'-Y':(0,-1,0)}[f.front_axis],float)
    eyes=np.mean([m.evaluated_coordinates(context,o).mean(0) for o in (f.eye_left,f.eye_right)],axis=0)
    head=current[0];face=np.clip(((head@front)-(eyes@front-.025))/.02,0,1)*np.clip((head[:,2]-neck_top+.035)/.02,0,1)
    neck=np.clip((neck_top-head[:,2])/.025,0,1)*(1-face)
    neck[protected]=0
    body=current[1];torso=np.clip((body[:,2]-torso_bottom)/.05,0,1)*np.clip((torso_half_width-np.abs(body[:,0]))/.04,0,1)
    weight=np.zeros(count);np.maximum.at(weight,weld,np.concatenate((neck,torso)))
    ring=weld[hi];weight[ring]=1
    if np.any(np.isin(ring,weld[np.flatnonzero(protected)])):
        raise ValueError('Protected facial vertices overlap the shared collar boundary')
    weight[np.unique(weld[np.flatnonzero(protected)])]=0
    tree=m.source_bvh(context,source)
    active=np.flatnonzero(weight>0);core=active[weight[active]>=1-1e-6]
    def project(points):
        result=points.copy()
        for i in active:
            hit,normal,face,distance=tree.find_nearest(tuple(points[i]))
            if hit is None or distance>maximum_distance:raise ValueError('Body/collar correspondence exceeds the reviewed source distance')
            result[i]=hit
        return result
    before=project(p)
    combined_triangles=[]
    for offset,o in zip((0,split),objects):
        o.data.calc_loop_triangles();combined_triangles.extend((np.asarray([t.vertices[:] for t in o.data.loop_triangles])+offset).tolist())
    path_guard=geometry.SurfaceStepGuard(p,weld[np.asarray(combined_triangles,dtype=np.int32)]) if guarded_path else None
    # Surface relaxation changes tangential distribution; projection supplies
    # the measured geometry. Fixed facial/limb boundary vertices never move.
    for _ in range(int(iterations)):
        total=np.zeros_like(p);np.add.at(total,edges[:,0],p[edges[:,1]]);np.add.at(total,edges[:,1],p[edges[:,0]])
        smooth=total/np.maximum(degree,1)[:,None]
        trial=p+(smooth-p)*(.18*weight[:,None])
        target=project(trial)
        desired=initial+(target-initial)*weight[:,None]
        if path_guard is not None:
            delta=desired-p;length=np.linalg.norm(delta,axis=1)
            delta*=np.minimum(1.,(.001/context.scene.unit_settings.scale_length)/np.maximum(length,1e-20))[:,None]
            p=path_guard.limit(p,p+delta)
        else:p=desired
    target=p[weld];candidates=[];guards=[]
    for offset,o,template,old in zip((0,split),objects,templates,current):
        o.data.calc_loop_triangles();tri=np.asarray([t.vertices[:] for t in o.data.loop_triangles]);local=np.unique(m.coordinates(template),axis=0,return_inverse=True)[1]
        guard=geometry.SurfaceStepGuard(old,tri,weld=local);candidate=old.copy();desired=target[offset:offset+len(old)]
        if path_guard is not None:candidate=desired.copy()
        else:
            for step in range(1,65):candidate=guard.limit(candidate,old+(desired-old)*(step/64))
        candidates.append(candidate);guards.append(guard)
    gap=np.linalg.norm(candidates[0][hi]-candidates[1][bi],axis=1).max()
    if gap>1e-5:raise ValueError('Triangle guards prevented a coupled seam; retain the preceding accepted fit')
    seam=(candidates[0][hi]+candidates[1][bi])*.5
    for k,ids in enumerate((hi,bi)):
        local=weld[:split] if k==0 else weld[split:]
        for i,value in zip(ids,seam):candidates[k][local==local[i]]=value
        m.validate_fit_triangles(context,objects[k],current[k],candidates[k])
    measured=physical(np.concatenate(candidates));after=project(measured)
    error=np.linalg.norm(after[core]-measured[core],axis=1)*context.scene.unit_settings.scale_length*1000
    if error.max(initial=0)>surface_tolerance_mm:
        worst=core[int(error.argmax())]
        raise ValueError('Coupled collar did not meet the '+str(surface_tolerance_mm)+' mm source-surface limit: '+str(dict(max_mm=float(error.max()),point=measured[worst].tolist(),target=after[worst].tolist(),limited=[g.limited_vertices for g in guards])))
    if not np.array_equal(candidates[0][protected],current[0][protected]):raise ValueError('The fit moved protected facial vertices')
    for o,candidate in zip(objects,candidates):workflow.key_from_world(o,layer_name,candidate)
    return dict(method='COUPLED_WELDED_SOURCE_SURFACE',source=source.name,shared_vertices=len(hi),
        source_constrained_vertices=len(core),source_error_before_max_mm=float(np.linalg.norm(before[core]-initial[core],axis=1).max()*1000),
        source_error_after_max_mm=float(error.max(initial=0)),source_error_after_rms_mm=float(np.sqrt(np.mean(error**2))),
        shared_gap_mm=float(np.linalg.norm(candidates[0][hi]-candidates[1][bi],axis=1).max()*1000),
        triangle_limited_vertices=[g.limited_vertices for g in guards],face_and_limbs_preserved=True)
