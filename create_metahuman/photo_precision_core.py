"""Reference-priority metric and visible-scalp refinement of a bounded identity.

Original implementation using the installed model, NumPy and SciPy. Generated
views remain weak observations. Measurements are image-space ratios, not claims
of metric reconstruction or recovery of unseen anatomy.
"""
import numpy as np

METRICS=(('nose_width',31,35),('nose_length',27,30),('nose_to_lip',33,51),
         ('mouth_width',48,54),('jaw_width',4,12),('chin_width',6,10),
         ('lower_face_height',30,8),('left_eye_width',36,39),('right_eye_width',42,45))


def proportions(points):
    points=np.asarray(points,float)
    scale=max(float(np.linalg.norm(points[36]-points[45])),1e-8)
    return np.asarray([np.linalg.norm(points[a]-points[b])/scale for _,a,b in METRICS])


def scalp_observation(rgb,landmarks):
    """Observe a bare scalp against a uniform neutral backdrop."""
    rgb=np.asarray(rgb);points=np.asarray(landmarks,float);h,w=rgb.shape[:2]
    eyes=points[[33,263]];distance=np.linalg.norm(eyes[0]-eyes[1])
    # Shoulders and clothing often touch the lower border. Estimate the
    # backdrop above the eyes, where it provides a useful scalp reference.
    top=max(1,min(h,int(eyes[:,1].mean())))
    border=np.concatenate((rgb[0],rgb[:top,0],rgb[:top,-1]))/255.
    background=np.median(border,axis=0)
    spread=float(np.quantile(np.linalg.norm(border-background,axis=1),.9))
    if np.ptp(background)>.16 or np.mean(background)<.24 or spread>.15:
        return dict(status='unavailable',reason='Scalp observation needs a uniform neutral background')
    threshold=max(.075,spread*1.5)
    y,x=np.mgrid[:h,:w];mask=np.linalg.norm(rgb.astype(float)/255.-background,axis=2)>threshold
    mask&=(y<eyes[:,1].mean()+distance*.12)&(abs(x-eyes[:,0].mean())<max(distance*1.8,w*.35))
    yy,xx=np.nonzero(mask)
    if len(xx)<100:return dict(status='unavailable',reason='No usable scalp outline')
    samples=(np.column_stack((xx,yy))-[w/2,h/2])*[1,-1]/max(w,h)
    theta=np.linspace(np.pi*.22,np.pi*.78,9);directions=np.column_stack((np.cos(theta),np.sin(theta)))
    return dict(status='observed',directions=directions.tolist(),support=np.quantile(samples@directions.T,.999,axis=0).tolist(),method='VISIBLE_BARE_SCALP_NEUTRAL_BACKGROUND',pixels=len(xx))


def refine(template,basis,definition,views,seed,*,skin=None,mesh_prior=None):
    from scipy.optimize import least_squares
    if __package__:
        from .photo_fit_core import landmarks,project,rotation,region_errors,eye_shape_operator,primary_corridor
        from .photo_color_core import register_view
    else:
        from photo_fit_core import landmarks,project,rotation,region_errors,eye_shape_operator,primary_corridor
        from photo_color_core import register_view
    mean,modes=landmarks(template,basis,definition);initial=np.asarray(seed['coefficients'],float)
    targets=[np.asarray(view['target'],float) for view in views];count=len(views)
    points0=mean+np.tensordot(initial[:170],modes,axes=(0,0));cameras=[];factors=[]
    for i,view in enumerate(views):
        if i==0:camera=np.asarray(seed['camera'],float);visible=np.ones(68)
        else:
            previous=seed.get('views',[])
            if len(previous)==count:
                camera=np.asarray(previous[i]['camera'],float);visible=np.zeros(68);visible[previous[i]['used_landmarks']]=1
            else:
                center,matrix,shift,scale,record=register_view(points0,targets[i])
                from scipy.spatial.transform import Rotation
                camera=np.r_[Rotation.from_matrix(matrix).as_euler('xyz'),np.log(1/scale),(shift-(center@matrix.T)[:2])/scale]
                visible=np.zeros(68);visible[record['used_landmarks']]=1
        normalizer=max(float(np.linalg.norm(targets[i][36]-targets[i][45])),float(np.linalg.norm(targets[i][27]-targets[i][8]))*.55,1e-5)
        weight=np.ones(68);weight[:17]=.65 if i==0 else .2;weight[17:27]=.55;weight[48:]=.75;weight[60:]=.35;weight[27:36]=1.25
        trust=.25 if i and view.get('generated') else 1.
        factors.append(np.sqrt(weight*visible*trust)/normalizer);cameras.append(camera)
    normalizer=max(float(np.linalg.norm(targets[0][36]-targets[0][45])),1e-5)
    target_metrics=proportions(targets[0]);eye=eye_shape_operator(targets[0])
    cap_ids=np.array([],int)
    if skin is not None and any(v.get('scalp',{}).get('status')=='observed' for v in views):
        height=float(np.ptp(mean[:,1]));cut=mean[36:48,1].mean()-height*.08
        cap_ids=np.flatnonzero(np.asarray(skin,bool)&(np.asarray(template)[:,1]>cut))
        cap_ids=cap_ids[::max(1,len(cap_ids)//6000)]
    cap_mean=np.asarray(template)[cap_ids];cap_modes=np.asarray(basis[:170,cap_ids],float)
    depth_ids=np.array([],int)
    if mesh_prior is not None and mesh_prior['valid'][27]:depth_ids=np.flatnonzero(mesh_prior['valid'])
    depth_scale=max(float(np.linalg.norm(points0[36]-points0[45])),1e-8)

    def projection_derivatives(points,modes,camera):
        image=project(points,camera);identity=np.exp(camera[3])*(modes@rotation(camera[:3]).T)[:,:,:2]
        pose=np.empty((len(points),2,6))
        for axis in range(6):
            shifted=camera.copy();shifted[axis]+=1e-6;pose[:,:,axis]=(project(points,shifted)-image)/1e-6
        return image,identity.reshape(170,-1).T,pose.reshape(-1,6)

    def evaluate(vector,jac=False):
        values=vector[:170];current=mean+np.tensordot(values,modes,axes=(0,0));camera_values=vector[170:].reshape(count,6)
        blocks=[];rows=[];primary=None;primary_jac=None
        cap=cap_mean+np.tensordot(values,cap_modes,axes=(0,0)) if len(cap_ids) else None
        for i,(camera,target,factor) in enumerate(zip(camera_values,targets,factors)):
            if jac:
                image,identity,pose=projection_derivatives(current,modes,camera)
                matrix=np.zeros((136,len(vector)));matrix[:,:170]=identity;matrix[:,170+6*i:176+6*i]=pose
            else:image=project(current,camera);matrix=None
            blocks.append(((image-target)*factor[:,None]).ravel())
            if jac:rows.append(matrix*np.repeat(factor,2)[:,None])
            if i==0:primary=image;primary_jac=matrix
            outline=views[i].get('scalp',{})
            if cap is not None and outline.get('status')=='observed':
                directions=np.asarray(outline['directions']);support=np.asarray(outline['support']);projected=project(cap,camera)
                selected=np.argmax(projected@directions.T,axis=0);observed=np.einsum('ij,ij->i',projected[selected],directions)
                strength=.6*np.sqrt(.25 if i and views[i].get('generated') else 1.)/normalizer
                blocks.append((observed-support)*strength)
                if jac:
                    _,di,dp=projection_derivatives(cap[selected],cap_modes[:,selected],camera)
                    di=di.reshape(-1,2,170);dp=dp.reshape(-1,2,6);row=np.zeros((len(selected),len(vector)))
                    row[:,:170]=np.einsum('ni,nij->nj',directions,di)*strength
                    row[:,170+6*i:176+6*i]=np.einsum('ni,nij->nj',directions,dp)*strength;rows.append(row)
        metric=proportions(primary);blocks.append((metric-target_metrics)*3.)
        if jac:
            dm=np.empty((len(METRICS),136));flat=primary.ravel()
            for axis in range(136):
                shifted=flat.copy();shifted[axis]+=1e-6;dm[:,axis]=(proportions(shifted.reshape(68,2))-metric)/1e-6
            rows.append(dm@primary_jac*3.)
        blocks.append(eye@(primary-targets[0]).ravel())
        if jac:rows.append(eye@primary_jac)
        if len(depth_ids):
            differences=(current[depth_ids,2]-current[27,2])-np.asarray(mesh_prior['relative_depth'])[depth_ids]
            blocks.append(differences*.05/depth_scale)
            if jac:
                row=np.zeros((len(depth_ids),len(vector)));row[:,:170]=(modes[:,depth_ids,2]-modes[:,27,2,None]).T*.05/depth_scale;rows.append(row)
        blocks.append((values-initial[:170])*.025)
        if jac:
            row=np.zeros((170,len(vector)));row[:,:170]=np.eye(170)*.025;rows.append(row)
            return np.vstack(rows)
        return np.concatenate(blocks)

    vector=np.r_[initial[:170],np.asarray(cameras).ravel()]
    delta=np.tile([.07,.07,.07,.08,.04,.04],count)
    lower=np.r_[np.maximum(-2.5,initial[:170]-.4),vector[170:]-delta]
    upper=np.r_[np.minimum(2.5,initial[:170]+.4),vector[170:]+delta]
    solved=least_squares(evaluate,vector,jac=lambda x:evaluate(x,True),bounds=(lower,upper),loss='soft_l1',f_scale=.02,max_nfev=80,ftol=1e-6,xtol=1e-6,gtol=1e-6)
    coefficients=initial.copy();coefficients[:170]=solved.x[:170];camera=solved.x[170:176]
    before=project(points0,cameras[0]);after=project(mean+np.tensordot(coefficients[:170],modes,axes=(0,0)),camera)
    regions=region_errors(after,before,targets[0],normalizer);old_metrics=proportions(before)-target_metrics;new_metrics=proportions(after)-target_metrics
    before_cost=float(evaluate(vector)@evaluate(vector));after_cost=float(evaluate(solved.x)@evaluate(solved.x))
    worsened=[name for name,value in regions.items() if value['after']>value['before']*1.03+.002]
    outward=float(np.sqrt(np.mean(primary_corridor(after,before,targets[0])[0]**2))/normalizer)
    accepted=bool(solved.success and np.isfinite(solved.x).all() and after_cost<before_cost*.995 and not worsened and np.linalg.norm(new_metrics)<=np.linalg.norm(old_metrics)*1.03+.001 and outward<.006 and not np.any(abs(new_metrics)>abs(old_metrics)*1.05+.004))
    report=dict(method='REFERENCE_PRIORITY_PROPORTIONS_AND_SCALP',accepted=accepted,evaluations=int(solved.nfev),objective_before=before_cost,objective_after=after_cost,primary_regions=regions,
                proportions={name:dict(target=float(target),before=float(old+target),after=float(new+target)) for (name,_,_),target,old,new in zip(METRICS,target_metrics,old_metrics,new_metrics)},
                scalp_views=sum(view.get('scalp',{}).get('status')=='observed' for view in views),mesh_depth_landmarks=len(depth_ids),generated_view_weight=.25,worsened_regions=worsened,primary_outward_normalized=outward,
                limitation='Image-space proportions and inferred supporting views are not measured 3D anatomy or a likeness certification.')
    result=dict(seed);result['precision_refinement']=report
    if accepted:
        result.update(coefficients=coefficients.tolist(),camera=camera.tolist(),projected=after.tolist(),target=targets[0].tolist(),after_rms=float(np.sqrt(np.mean(np.sum((after-targets[0])**2,axis=1)))),primary_regions=regions,method='PRECISION_MULTIVIEW_IDENTITY')
        fitted=solved.x[170:].reshape(count,6);new_points=mean+np.tensordot(coefficients[:170],modes,axes=(0,0))
        result['views']=[dict(view,camera=c.tolist(),after_normalized_rms=float(np.sqrt(np.mean(((project(new_points,c)-target)*factor[:,None])**2)))) for view,c,target,factor in zip(seed.get('views',[]),fitted,targets,factors)]
        before_eye=eye@(before-targets[0]).ravel();after_eye=eye@(after-targets[0]).ravel()
        result['primary_eye_shape']=dict(before=float(np.sqrt(np.mean(before_eye**2))),after=float(np.sqrt(np.mean(after_eye**2))),method='CENTERED_REFERENCE_WIDTH',per_eye={name:dict(before=float(np.sqrt(np.mean(a*a))),after=float(np.sqrt(np.mean(b*b)))) for name,a,b in zip(('image_left','image_right'),before_eye.reshape(2,12),after_eye.reshape(2,12))})
    return result
