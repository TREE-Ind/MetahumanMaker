"""Explicit anatomical restoration using the compatible native template."""
import numpy as np
from . import mesh_ops as m,workflow,geometry


def _retain_on_failure(name):
    from functools import wraps
    def decorate(function):
        @wraps(function)
        def call(context,*args,**kwargs):
            obj=context.scene.cm_settings.result
            key=obj.data.shape_keys.key_blocks.get(name) if obj and obj.data.shape_keys else None
            previous=key.value if key else None
            try:return function(context,*args,**kwargs)
            except Exception:
                if key:key.value=previous;context.view_layer.update()
                raise
        return call
    return decorate


def joint_region_weights(obj, words):
    """Aggregate native joint support in one pass, including oral interiors."""
    indices={g.index for g in obj.vertex_groups if any(w.lower() in g.name.lower() for w in words)}
    if not indices:raise ValueError('The compatible head has no requested anatomical joint region')
    return np.array([min(1.,sum(g.weight for g in v.groups if g.group in indices)) for v in obj.data.vertices])


def match_body_head_frame(context, source, *, cranial_floor, neck_low, neck_high):
    """Place an accepted detailed face in an explicitly reviewed body head frame.

    The full-body source supplies cranial width, crown height, depth center and
    collar surface. Facial proportions stay rigid; eyes/teeth follow the same
    similarity. Require upright, aligned references and a shared native seam.
    """
    s,f=context.scene.cm_settings,context.scene.cm_features
    if not neck_low<neck_high<=cranial_floor:raise ValueError('Review the collar and cranial section heights')
    for obj in (s.result,f.eye_left,f.eye_right,f.teeth):
        if obj and obj.data.shape_keys:
            key=obj.data.shape_keys.key_blocks.get('Body Guided Head Placement')
            if key:key.value=0
    context.view_layer.update()
    head=s.result;current=m.evaluated_coordinates(context,head);scan=m.evaluated_coordinates(context,source)
    a=current[current[:,2]>cranial_floor];b=scan[scan[:,2]>cranial_floor]
    if len(a)<100 or len(b)<100:raise ValueError('The reviewed cranial section is incomplete')
    lo,hi=a.min(0),a.max(0);sl,sh=b.min(0),b.max(0)
    scale=float((sh[0]-sl[0])/(hi[0]-lo[0]))
    if not .8<scale<1.3:raise ValueError('Review head/body source scale before placement')
    offset=(sl+sh)/2-(lo+hi)/2*scale;offset[2]=sh[2]-hi[2]*scale
    amount=np.clip((current[:,2]-neck_low)/(neck_high-neck_low),0,1);amount=amount*amount*(3-2*amount)
    front=np.asarray({'X':(1,0,0),'-X':(-1,0,0),'Y':(0,1,0),'-Y':(0,-1,0)}[f.front_axis],float)
    eyes=np.mean([m.evaluated_coordinates(context,o).mean(0) for o in (f.eye_left,f.eye_right)],axis=0)
    facial=np.clip(((current@front)-(eyes@front-.025))/.02,0,1)*np.clip((current[:,2]-cranial_floor+.03)/.02,0,1)
    amount=np.maximum(amount,facial)
    proposed=current+(current*scale+offset-current)*amount[:,None]
    tree=m.source_bvh(context,source);collar=1-amount
    for i in np.flatnonzero(collar>0):
        hit,normal,face,distance=tree.find_nearest(tuple(current[i]))
        if hit is None or distance>.08:raise ValueError('The body collar is not aligned with the accepted head')
        proposed[i]+=(np.asarray(hit)-current[i])*collar[i]
    weld,physical=_physical_correspondence(s.template);proposed=physical(proposed)
    ring=workflow.neck_ring(head);pinned=np.isin(weld,weld[ring]);proposed[pinned]=current[pinned]
    # Freeze a short collar at the shared body boundary to avoid making a new
    # geometric gap when the source and wrapped torso differ slightly.
    distance=np.concatenate([np.linalg.norm(current[start:start+256,None]-current[ring][None],axis=2).min(1) for start in range(0,len(current),256)])
    seam=np.clip(distance/.015,0,1);seam=seam*seam*(3-2*seam)
    proposed=current+(proposed-current)*seam[:,None]
    edges=np.asarray([e.vertices[:] for e in head.data.edges]);degree=np.bincount(edges.ravel(),minlength=len(current))
    delta=proposed-current;free=(1-amount)*seam
    for _ in range(48):
        total=np.zeros_like(delta);np.add.at(total,edges[:,0],delta[edges[:,1]]);np.add.at(total,edges[:,1],delta[edges[:,0]])
        mean=total/np.maximum(degree,1)[:,None];delta+=(mean-delta)*free[:,None]*.65;delta=physical(delta)
    proposed=current+delta;proposed[pinned]=current[pinned]
    head.data.calc_loop_triangles();tri=np.asarray([t.vertices[:] for t in head.data.loop_triangles]);guard=geometry.SurfaceStepGuard(current,tri,weld=weld);candidate=current.copy()
    for step in range(1,49):candidate=guard.limit(candidate,current+(proposed-current)*(step/48))
    m.validate_fit_triangles(context,head,current,candidate);workflow.key_from_world(head,'Body Guided Head Placement',candidate)
    for obj in (f.eye_left,f.eye_right,f.teeth):
        if not obj:raise ValueError('Prepare paired native eyes and teeth before head placement')
        points=m.evaluated_coordinates(context,obj);workflow.key_from_world(obj,'Body Guided Head Placement',points*scale+offset)
    return dict(scale=scale,translation=offset.tolist(),cranial_floor=cranial_floor,neck_blend=[neck_low,neck_high],source=source.name,maximum_mm=float(np.linalg.norm(candidate-current,axis=1).max()*context.scene.unit_settings.scale_length*1000),limited_vertices=guard.limited_vertices,shared_seam_unchanged=True)


def _physical_correspondence(template):
    _,weld,counts=np.unique(m.coordinates(template),axis=0,return_inverse=True,return_counts=True)
    def average(points):
        return np.column_stack([np.bincount(weld,weights=points[:,i],minlength=len(counts))/counts for i in range(3)])[weld]
    return weld,average


@_retain_on_failure('Accepted Lip Contour')
def restore_lip_contour(context, reference, *, strength=1., maximum_mm=8.):
    """Restore an accepted compatible mouth locally, retaining surrounding anatomy."""
    s=context.scene.cm_settings
    if m.topology(reference)!=m.topology(s.result):raise ValueError('Lip restoration requires corresponding native topology')
    if not 0<strength<=1 or not 0<maximum_mm<=15:raise ValueError('Choose a bounded lip restoration')
    previous_key=s.result.data.shape_keys.key_blocks.get('Accepted Lip Contour') if s.result.data.shape_keys else None
    if previous_key:previous_key.value=0;context.view_layer.update()
    current=m.evaluated_coordinates(context,s.result);prior=m.evaluated_coordinates(context,reference)
    weights=joint_region_weights(s.template,('lip','mouth'))
    core=weights>.95
    center=np.median(current[core],axis=0)
    # Native lip joints spread into the cheeks. A compact support prevents a
    # local restore from rolling back nose, jaw, ears or skull improvements.
    radius=np.array((.042,.040,.025))/context.scene.unit_settings.scale_length
    distance=np.sqrt(np.sum(((current-center)/radius)**2,axis=1))
    falloff=np.clip((1.25-distance)/.4,0,1);falloff=falloff*falloff*(3-2*falloff)
    amount=weights*falloff*strength
    direction=prior-current
    limit=maximum_mm*.001/context.scene.unit_settings.scale_length
    direction*=np.minimum(1.,limit/np.maximum(np.linalg.norm(direction,axis=1),1e-12))[:,None]
    candidate=current+direction*amount[:,None]
    weld,physical=_physical_correspondence(s.template);candidate=physical(candidate)
    s.result.data.calc_loop_triangles();triangles=np.asarray([t.vertices[:] for t in s.result.data.loop_triangles],int)
    guard=geometry.SurfaceStepGuard(current,triangles,weld);candidate=guard.limit(current,candidate)
    m.validate_fit_triangles(context,s.result,current,candidate)
    workflow.key_from_world(s.result,'Accepted Lip Contour',candidate)
    return dict(reference=reference.name,affected_vertices=int(np.count_nonzero(amount>.01)),maximum_mm=float(np.linalg.norm(candidate-current,axis=1).max()*context.scene.unit_settings.scale_length*1000),limited_vertices=guard.limited_vertices)


@_retain_on_failure('Photo Neck Silhouette')
def fit_neck_silhouette(context, camera, contour, *, strength=1., maximum_mm=20., depth_strength=.4, submental_mm=3.):
    """Fit observed neck widths in a calibrated camera, pinning the body seam.

    Contour rows are (top-down normalized y, left x, right x). Depth changes
    are explicitly bounded artistic refinement, not depth recovered from a
    frontal photo. The jaw, eyes, ears and attachment ring stay fixed.
    """
    from mathutils.kdtree import KDTree
    from . import photo_color
    s=context.scene.cm_settings
    previous_key=s.result.data.shape_keys.key_blocks.get('Photo Neck Silhouette') if s.result.data.shape_keys else None
    if previous_key:previous_key.value=0;context.view_layer.update()
    rows=np.asarray(contour,float)
    if rows.ndim!=2 or rows.shape[1]!=3 or len(rows)<4 or not np.isfinite(rows).all() or np.any(np.diff(rows[:,0])<=0) or np.any(rows[:,1]>=rows[:,2]):raise ValueError('Supply ordered visible neck silhouette rows')
    if not 0<strength<=1 or not 0<maximum_mm<=25 or not 0<=depth_strength<=1 or not 0<=submental_mm<=6:raise ValueError('Choose bounded neck refinement settings')
    current=m.evaluated_coordinates(context,s.result);matrix=np.asarray(camera.matrix_world.inverted())
    points=current@matrix[:3,:3].T+matrix[:3,3];scale=camera.data.ortho_scale
    uv=points[:,:2]/scale+.5;y=1-uv[:,1]
    s.result.data.calc_loop_triangles();triangles=np.asarray([t.vertices[:] for t in s.result.data.loop_triangles],int)
    edges=np.unique(np.sort(np.concatenate((triangles[:,[0,1]],triangles[:,[1,2]],triangles[:,[2,0]])),axis=1),axis=0)
    a,b=uv[edges[:,0]],uv[edges[:,1]];measured=[]
    for row,left,right in rows:
        t=(1-row-a[:,1])/np.where(abs(b[:,1]-a[:,1])>1e-12,b[:,1]-a[:,1],np.nan)
        valid=(t>=0)&(t<=1);xs=a[valid,0]+t[valid]*(b[valid,0]-a[valid,0])
        if len(xs)<4:raise ValueError('The calibrated head does not overlap a neck contour row')
        measured.append((float(xs.min()),float(xs.max())))
    measured=np.asarray(measured);centers=measured.mean(1)
    ratios=np.clip((rows[:,2]-rows[:,1])/(measured[:,1]-measured[:,0]),.65,1.2)
    def profile(values):
        # Bounded C1 interpolation, using only Blender's bundled NumPy.
        t=np.clip(y,rows[0,0],rows[-1,0]);i=np.clip(np.searchsorted(rows[:,0],t)-1,0,len(rows)-2)
        h=rows[i+1,0]-rows[i,0];u=(t-rows[i,0])/h
        slope=np.diff(values)/np.diff(rows[:,0]);derivative=np.r_[slope[0],(slope[:-1]+slope[1:])*.5,slope[-1]]
        derivative[1:-1]=np.where(slope[:-1]*slope[1:]>0,np.sign(slope[1:])*np.minimum(abs(derivative[1:-1]),3*np.minimum(abs(slope[:-1]),abs(slope[1:]))),0)
        return (2*u**3-3*u**2+1)*values[i]+(u**3-2*u**2+u)*h*derivative[i]+(-2*u**3+3*u**2)*values[i+1]+(u**3-u**2)*h*derivative[i+1]
    width=profile(ratios);center=profile(centers);target_center=profile(rows[:,1:3].mean(1))
    ring=workflow.neck_ring(s.result);tree=KDTree(len(ring))
    for i,index in enumerate(ring):tree.insert(current[index],i)
    tree.balance();distance=np.array([tree.find(p)[2] for p in current])
    unit=context.scene.unit_settings.scale_length
    seam=np.clip(distance/(.03/unit),0,1);seam=seam*seam*(3-2*seam)
    ramp=np.clip((y-rows[0,0])/.035,0,1);ramp=ramp*ramp*(3-2*ramp)
    end=np.clip((rows[-1,0]+.02-y)/.04,0,1);end=end*end*(3-2*end)
    amount=ramp*end*seam*strength
    proposed=points.copy();proposed[:,0]+=(target_center+(uv[:,0]-center)*width-uv[:,0])*scale*amount
    # Preserve the posterior neck and retract its anterior fullness gently.
    posterior=np.quantile(points[(y>rows[0,0])&(y<rows[-1,0]),2],.1)
    proposed[:,2]-=np.maximum(points[:,2]-posterior,0)*(1-np.minimum(width,1))*depth_strength*amount
    chin=photo_color.world_landmarks(context,s.source)[8]
    chin_cam=chin@matrix[:3,:3].T+matrix[:3,3];below=np.clip((chin_cam[1]-points[:,1])/(.012/unit),0,1)
    band=np.exp(-((points[:,1]-(chin_cam[1]-.012/unit))/(.018/unit))**2)
    front=np.clip((points[:,2]-posterior)/(.07/unit),0,1)
    proposed[:,2]-=submental_mm*.001/unit*band*front*below*seam
    delta=proposed-points;limit=maximum_mm*.001/unit
    delta*=np.minimum(1.,limit/np.maximum(np.linalg.norm(delta,axis=1),1e-12))[:,None]
    candidate=current+delta@np.asarray(camera.matrix_world)[:3,:3].T
    weld,physical=_physical_correspondence(s.template);candidate=physical(candidate)
    pinned=np.isin(weld,weld[ring]);candidate[pinned]=current[pinned]
    guard=geometry.SurfaceStepGuard(current,triangles,weld)
    target=candidate.copy();candidate=current.copy()
    for step in range(1,9):candidate=guard.limit(candidate,current+(target-current)*(step/8))
    m.validate_fit_triangles(context,s.result,current,candidate)
    workflow.key_from_world(s.result,'Photo Neck Silhouette',candidate)
    return dict(contour=rows.tolist(),before=measured.tolist(),requested_width_ratios=ratios.tolist(),maximum_mm=float(np.linalg.norm(candidate-current,axis=1).max()*unit*1000),seam_maximum_mm=float(np.linalg.norm(candidate[ring]-current[ring],axis=1).max()*unit*1000),limited_vertices=guard.limited_vertices,depth_is_inferred=True)


def restore_ear_anatomy(context):
    s,f=context.scene.cm_settings,context.scene.cm_features
    if m.topology(s.result)!=m.topology(s.template):raise ValueError('Keep compatible head topology for native anatomy restoration')
    reference=m.coordinates(s.template);current=m.evaluated_coordinates(context,s.result)
    rotation,_,_=geometry.similarity(reference,current)
    corrected=current.copy();reports=[]
    for side in ('L','R'):
        names=[g.name for g in s.template.vertex_groups if g.name.startswith('FACIAL_'+side+'_Ear')]
        if not names:raise ValueError('The reference has no native ear weights')
        weights=np.clip(sum((workflow.group_weights(s.template,name) for name in names),np.zeros(len(reference))),0,1)
        core=weights>.5
        if core.sum()<10:raise ValueError('The native ear core is incomplete')
        center=current[core].mean(0);original=reference[core].mean(0)
        radius=lambda p,c:float(np.median(np.linalg.norm(p-c,axis=1)))
        scale=radius(current[core],center)/max(radius(reference[core],original),1e-9)
        if not .35<scale<3:raise ValueError('Review the ear placement before restoring its anatomy')
        target=(reference-original)@rotation*scale+center
        amount=weights*weights*(3-2*weights)
        corrected+=(target-current)*amount[:,None]
        reports.append(dict(side=side,scale=scale,core_vertices=int(core.sum())))
    m.validate_fit_triangles(context,s.result,current,corrected)
    workflow.key_from_world(s.result,'Native Ear Anatomy',corrected)
    return reports


@_retain_on_failure('Ear Patch Restoration')
def restore_ear_patch(context, centers, *, collar_radius=.035):
    """Restore native ears and their roots at explicitly measured source centers.

    A reference-space collar includes points that a failed projection moved
    outside the ear weights. Sources and facial topology remain untouched.
    """
    s,f=context.scene.cm_settings,context.scene.cm_features
    if set(centers)!={'L','R'} or not .015<=collar_radius<=.06:raise ValueError('Measure both source ears and use a bounded root collar')
    if m.topology(s.result)!=m.topology(s.template):raise ValueError('Keep compatible native head topology')
    reference=m.coordinates(s.template);current=m.evaluated_coordinates(context,s.result)
    rotation,scale,translation=geometry.similarity(reference,current)
    registered=reference@rotation*scale+translation;candidate=current.copy();reports=[]
    for side in ('L','R'):
        weights=np.clip(sum((workflow.group_weights(s.template,g.name) for g in s.template.vertex_groups if g.name.startswith('FACIAL_'+side+'_Ear')),np.zeros(len(reference))),0,1)
        core=weights>.5;center=np.asarray(centers[side],float)
        if center.shape!=(3,) or not np.isfinite(center).all() or core.sum()<10:raise ValueError('Invalid measured ear center')
        origin=registered[core].mean(0)
        if np.linalg.norm(center-origin)>.08:raise ValueError('Review source ear alignment before restoring its root')
        distance=np.concatenate([np.sqrt(np.min(np.sum((reference[start:start+256,None]-reference[core][None])**2,axis=2),axis=1)) for start in range(0,len(reference),256)])*scale
        amount=np.clip(1-distance/collar_radius,0,1);amount=amount*amount*(3-2*amount)
        target=registered+(center-origin);candidate+=(target-current)*amount[:,None]
        reports.append(dict(side=side,source_center=center.tolist(),collar_radius=collar_radius,core_vertices=int(core.sum())))
    m.validate_fit_triangles(context,s.result,current,candidate)
    workflow.key_from_world(s.result,'Ear Patch Restoration',candidate)
    return reports


def restore_extremity_anatomy(context, *, hands=True, feet=True):
    """Recover native digits in fitted palm/instep frames without moving limbs."""
    s,f=context.scene.cm_settings,context.scene.cm_features
    obj,template=f.body_result,f.body_template
    if not obj or not template or m.topology(obj)!=m.topology(template):raise ValueError('Use a fitted body with unchanged native topology')
    reference=m.coordinates(template);current=m.evaluated_coordinates(context,obj);candidate=current.copy();reports=[]
    for side in ('l','r'):
        for kind,enabled,anchor in (('hand',hands,'lowerarm'),('foot',feet,'calf')):
            if not enabled:continue
            prefixes=('foot_','ball_','toe_') if kind=='foot' else ('hand_','thumb_','index_','middle_','ring_','pinky_')
            names=[g.name for g in template.vertex_groups if g.name.endswith('_'+side) and g.name.startswith(prefixes)]
            weights=np.clip(sum((workflow.group_weights(template,n) for n in names),np.zeros(len(reference))),0,1)
            # The palm/instep constrains limb twist as well as its axis.
            # A forearm/calf-only similarity can spin restored digits away
            # from the source even when that long-bone fit has low error.
            support=np.clip(sum((workflow.group_weights(template,g.name) for g in template.vertex_groups if g.name.startswith(kind+'_') and g.name.endswith('_'+side)),np.zeros(len(reference))),0,1)
            anchors=support>.4
            if anchors.sum()<8 or np.count_nonzero(weights>.5)<8:raise ValueError('The body needs native '+kind+' skin weights and a stable palm/instep region')
            rotation,scale,translation=geometry.similarity(reference[anchors],current[anchors])
            if not .5<scale<2:raise ValueError('Review limb alignment before restoring digits')
            target=reference@rotation*scale+translation;amount=weights*weights*(3-2*weights)
            candidate+=(target-current)*amount[:,None];reports.append(dict(part=kind,side=side,scale=scale,anchors=int(anchors.sum()),frame='PALM' if kind=='hand' else 'INSTEP'))
    m.validate_fit_triangles(context,obj,current,candidate)
    workflow.key_from_world(obj,'Native Extremity Anatomy',candidate)
    return reports


def fit_limb_depth(context, source_points, *, maximum_mm=100.):
    """Correct forearm/palm depth from an aligned scan without warping digits.

    Requires an already matched frontal pose. Native skin weights interpolate
    measured cross-section depth offsets; lateral position and height stay fixed.
    """
    s,f=context.scene.cm_settings,context.scene.cm_features;obj,template=f.body_result,f.body_template
    if not obj or not template or m.topology(obj)!=m.topology(template):raise ValueError('Use a fitted body with native skin weights')
    scan=geometry.points(source_points);current=m.evaluated_coordinates(context,obj)
    front=np.asarray({'X':(1,0,0),'-X':(-1,0,0),'Y':(0,1,0),'-Y':(0,-1,0)}[f.front_axis],float)
    basis=np.column_stack((np.cross([0.,0.,1.],front),front,[0.,0.,1.]))
    scan_frame=scan@basis;frame=current@basis;candidate=current.copy();reports=[]
    limit=float(maximum_mm)/(1000*context.scene.unit_settings.scale_length)
    if not 0<maximum_mm<=150:raise ValueError('Use a bounded measured depth correction, up to 150 mm')
    def weights(prefixes,side):return np.clip(sum((workflow.group_weights(template,g.name) for g in template.vertex_groups if g.name.startswith(prefixes) and g.name.endswith('_'+side)),np.zeros(len(current))),0,1)
    for side in ('l','r'):
        hand=weights(('hand_','thumb_','index_','middle_','ring_','pinky_'),side);forearm=weights(('lowerarm_',),side)*(1-hand);offsets={}
        for name,anchor in (('forearm',forearm),('hand',weights(('hand_',),side))):
            selected=anchor>.5
            if selected.sum()<8:raise ValueError('The body lacks stable palm/forearm anchors')
            center=np.median(frame[selected],axis=0);radii=np.maximum(np.ptp(frame[selected][:,[0,2]],axis=0)*.35,.025/context.scene.unit_settings.scale_length)
            patch=np.all(abs(scan_frame[:,[0,2]]-center[[0,2]])<radii,axis=1)
            if patch.sum()<25:raise ValueError('Align the scan frontal pose before correcting limb depth')
            offset=float(np.median(scan_frame[patch,1])-center[1])
            if abs(offset)>limit:raise ValueError('The measured limb depth exceeds the requested correction bound')
            offsets[name]=offset;reports.append(dict(side=side,part=name,source_samples=int(patch.sum()),offset_mm=offset*context.scene.unit_settings.scale_length*1000))
        candidate+=(forearm*offsets['forearm']+hand*offsets['hand'])[:,None]*front
    m.validate_fit_triangles(context,obj,current,candidate)
    workflow.key_from_world(obj,'Source Limb Depth',candidate)
    return reports


def align_hand_axes(context, source_points, *, maximum_degrees=70.):
    """Align native finger direction to a measured, isolated source hand cloud."""
    from mathutils import Vector
    s,f=context.scene.cm_settings,context.scene.cm_features;obj,template=f.body_result,f.body_template
    if not obj or not template or m.topology(obj)!=m.topology(template):raise ValueError('Use a native-topology fitted body')
    scan=geometry.points(source_points);current=m.evaluated_coordinates(context,obj);candidate=current.copy();reports=[]
    front=np.asarray({'X':(1,0,0),'-X':(-1,0,0),'Y':(0,1,0),'-Y':(0,-1,0)}[f.front_axis],float);right=np.cross([0.,0.,1.],front);basis=np.column_stack((right,front,[0.,0.,1.]));cloud=scan@basis;frame=current@basis
    def weights(prefixes,side):return np.clip(sum((workflow.group_weights(template,g.name) for g in template.vertex_groups if g.name.startswith(prefixes) and g.name.endswith('_'+side)),np.zeros(len(current))),0,1)
    for side in ('l','r'):
        palm=weights(('hand_',),side)>.4;distal=weights(('index_03','middle_03','ring_03','pinky_03'),side)>.5;hand=weights(('hand_','thumb_','index_','middle_','ring_','pinky_'),side)
        if palm.sum()<8 or distal.sum()<8:raise ValueError('The body needs native palm and distal finger weights')
        center=current[palm].mean(0);direction=current[distal].mean(0)-center;direction/=np.linalg.norm(direction)
        region=frame[hand>.5][:,[0,2]];low=region.min(0)-[.025,.05];high=region.max(0)+[.025,.01];patch=np.all((cloud[:,[0,2]]>low)&(cloud[:,[0,2]]<high),axis=1)
        points=scan[patch]
        if len(points)<25:raise ValueError('Align the source hand region before correcting finger direction')
        values,axes=np.linalg.eigh(np.cov(points.T))
        if values[-1]<values[-2]*1.2:raise ValueError('The source hand cloud does not define an unambiguous finger axis')
        target=axes[:,-1];target*=1 if target@direction>=0 else -1;angle=float(np.degrees(np.arccos(np.clip(target@direction,-1,1))))
        if angle>maximum_degrees:raise ValueError('Review hand correspondence before applying this rotation')
        rotation=np.asarray(Vector(direction).rotation_difference(Vector(target)).to_matrix());desired=(current-center)@rotation.T+center;amount=hand*hand*(3-2*hand);candidate+=(desired-current)*amount[:,None];reports.append(dict(side=side,angle_degrees=angle,source_samples=len(points),direction_before=direction.tolist(),source_axis=target.tolist()))
    m.validate_fit_triangles(context,obj,current,candidate);workflow.key_from_world(obj,'Source Hand Direction',candidate)
    return reports


def optical_frame(context,eye,front,*,points=None):
    """Measure a compatible native spherical globe and its UV iris center."""
    points=m.evaluated_coordinates(context,eye) if points is None else np.asarray(points,float);front=np.asarray(front,float);front/=np.linalg.norm(front)
    depth=points@front;posterior=points[depth<=np.quantile(depth,.55)]
    matrix=np.column_stack((2*posterior,np.ones(len(posterior))))
    solution,_,rank,_=np.linalg.lstsq(matrix,np.einsum('ij,ij->i',posterior,posterior),rcond=None)
    if rank!=4:raise ValueError('The eye does not provide a stable posterior sphere')
    center=solution[:3];distances=np.linalg.norm(posterior-center,axis=1);radius=float(np.median(distances));residual=float(np.sqrt(np.mean((distances-radius)**2)))
    if not .001<radius<.1 or residual>radius*.05:raise ValueError('Use this gaze tool on a compatible spherical native eye')
    mesh=eye.data
    if not mesh.uv_layers.active:raise ValueError('Native eye UVs are required to locate the iris')
    uv=np.empty(len(mesh.loops)*2,np.float32);mesh.uv_layers.active.data.foreach_get('uv',uv);uv=uv.reshape(-1,2)
    ids=np.empty(len(mesh.loops),np.int32);mesh.loops.foreach_get('vertex_index',ids)
    squared=np.sum((uv-[.5,.5])**2,axis=1);selected=squared<=squared.min()+.0004
    pole=points[ids[selected]].mean(0);axis=pole-center;axis/=np.linalg.norm(axis)
    if float(axis@front)<.7:raise ValueError('The UV center is not a reliable front-facing iris witness; review this eye layout')
    return dict(center=center,axis=axis,radius=radius,sphere_rms=residual,uv_witness_loops=int(selected.sum()))


def align_neutral_gaze(context,*,targets=None):
    """Restore native neutral optical offsets, retaining centers and radii.

    UV-pole axes are optical witnesses, not the visual gaze itself. Flattening
    both onto the forward vector discards the native calibrated offsets.
    """
    from mathutils import Vector
    s,f=context.scene.cm_settings,context.scene.cm_features
    front=np.asarray({'X':(1,0,0),'-X':(-1,0,0),'Y':(0,1,0),'-Y':(0,-1,0)}[f.front_axis],float)
    if f.generated_head and f.generated_head.get('cm_photo_fit_report'):
        from . import photo_review
        camera,_=photo_review.camera_for(context,f.generated_head);front=np.asarray(camera.matrix_world.to_quaternion()@Vector((0,0,1)),float)
    if targets is None:
        from types import SimpleNamespace
        from . import expressions
        bank=expressions.bank(SimpleNamespace(expression_reference='',model_dir=f.model_dir))
        native_head=next(mesh for mesh in bank['meshes'] if mesh['name']=='head_lod0_mesh');mapping=expressions.uv_mapping(s.template,native_head)
        rotation,scale,translation=geometry.similarity(np.asarray(native_head['neutral'])[mapping]*[.01,-.01,.01],m.coordinates(s.template))
        reference={obj:(np.asarray(mesh['neutral'])[indices]*[.01,-.01,.01])@rotation*scale+translation
                   for obj,mesh,indices in expressions.accessory_subjects(context,f,bank,rotation,scale,translation,allow_alias_proof=False)}
        targets={role:optical_frame(context,getattr(f,role),front,points=reference[getattr(f,role)])['axis'] for role in ('eye_left','eye_right')}
    plans=[]
    for role in ('eye_left','eye_right'):
        eye=getattr(f,role)
        if not eye:raise ValueError('Choose the fitted native eye pair')
        target_axis=np.asarray(targets[role],float);target_axis/=np.linalg.norm(target_axis)
        frame=optical_frame(context,eye,front);axis=frame['axis'];cross=np.cross(axis,target_axis);cosine=float(np.clip(axis@target_axis,-1,1));sine=float(np.linalg.norm(cross))
        if cosine<.7:raise ValueError('The fitted iris is too far off-axis for bounded gaze correction')
        k=np.array([[0,-cross[2],cross[1]],[cross[2],0,-cross[0]],[-cross[1],cross[0],0]])
        rotation=np.eye(3)+k+(k@k)*((1-cosine)/max(sine*sine,1e-20))
        points=m.evaluated_coordinates(context,eye);target=(points-frame['center'])@rotation.T+frame['center']
        plans.append((eye,target,dict(role=role,method='NATIVE_NEUTRAL_OPTICAL_CALIBRATION',before_axis=axis.tolist(),target_axis=target_axis.tolist(),correction_degrees=float(np.degrees(np.arccos(cosine))),center=frame['center'].tolist(),radius=frame['radius'],sphere_rms=frame['sphere_rms'],uv_witness_loops=frame['uv_witness_loops'])))
    for eye,target,report in plans:
        workflow.key_from_world(eye,'Coherent Neutral Gaze',target)
        after=optical_frame(context,eye,front);report['after_axis']=after['axis'].tolist();report['remaining_degrees']=float(np.degrees(np.arccos(np.clip(after['axis']@np.asarray(report['target_axis']),-1,1))))
    return [report for _,_,report in plans]
