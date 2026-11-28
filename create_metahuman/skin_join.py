"""Body-atlas-guided color continuity for an accepted native head/body seam."""
import numpy as np
import bpy
from pathlib import Path
from . import mesh_ops as m,workflow,anatomy,skin_projection,skin_anatomy,paint_session


def reference(context, *, base_image=None, feather=.09, padding=12, return_mask=False):
    """Prepare a reviewable Smart Paint reference; never changes either mesh/map.

    Match actual body UV samples on the shared boundary, extend their color
    smoothly through the collar, and retain the supplied face above the neck.
    The body atlas remains authoritative and is never repainted.
    """
    s,f=context.scene.cm_settings,context.scene.cm_features;head,body=s.result,f.body_result
    if s.part!='FULL_BODY' or not head or not body:raise ValueError('Use an accepted head and body with matching neck loops')
    if not .02<=feather<=.15 or not 0<=padding<=24:raise ValueError('Use a bounded neck feather and atlas padding')
    hp=m.evaluated_coordinates(context,head);bp=m.evaluated_coordinates(context,body);hi,bi=anatomy.match_neck(hp,workflow.neck_ring(head),bp,workflow.neck_ring(body,False))
    if np.linalg.norm(hp[hi]-bp[bi],axis=1).max()*context.scene.unit_settings.scale_length>.0001:raise ValueError('Match the physical neck seam before blending its color')
    base=base_image or paint_session.albedo(head);body_image=paint_session.albedo(body);width,height=map(int,base.size)
    uv=body.data.uv_layers.active.data;origin=np.floor(np.array([p.uv[:] for p in uv]).min(0)+1e-5);samples={int(i):[] for i in bi}
    for face in body.data.polygons:
        center=np.mean([uv[i].uv[:] for i in face.loop_indices],axis=0)
        for i in face.loop_indices:
            vertex=body.data.loops[i].vertex_index
            if vertex in samples:samples[vertex].append((np.asarray(uv[i].uv)*.95+center*.05-origin).tolist())
    counts=[len(samples[int(vertex)]) for vertex in bi]
    if not all(counts):raise ValueError('The body neck boundary lacks UV samples')
    offsets=np.cumsum([0]+counts);coordinates=[uv for vertex in bi for uv in samples[int(vertex)]]
    sampled=skin_projection.encoded(skin_projection.sample(body_image,coordinates));colors=[]
    for start,end in zip(offsets[:-1],offsets[1:]):
        values=sampled[start:end];valid=values.max(1)>.02
        if not valid.any():raise ValueError('Repair the body seam atlas coverage before joining color')
        colors.append(np.median(values[valid],axis=0))
    colors=np.asarray(colors);distance=np.sum((hp[:,None,:2]-bp[bi][None,:,:2])**2,axis=2);weights=1/(distance+.003**2)**2;field=(weights@colors)/weights.sum(1)[:,None]
    _,weld=np.unique(m.coordinates(s.template),axis=0,return_inverse=True)
    for index,color in zip(hi,colors):field[weld==weld[index]]=color
    points,tri,vertices,head_uv=skin_projection.surface(context,head);atlas=head_uv[tri]
    plane=np.stack([skin_anatomy.rasterize(atlas,field[vertices[tri],channel],(width,height)) for channel in range(3)],axis=2)[::-1].copy()
    eyes=np.asarray([m.evaluated_coordinates(context,o).mean(0) for o in (f.eye_left,f.eye_right)]);eye_z=float(eyes[:,2].min());high=eye_z-.04;low=high-feather
    strength=np.clip((high-points[:,2])/(high-low),0,1);strength=strength*strength*(3-2*strength)
    front=np.asarray({'X':(1,0,0),'-X':(-1,0,0),'Y':(0,1,0),'-Y':(0,-1,0)}[f.front_axis],float)
    # Protect the anterior face even when its chin/lips lie below the neck's
    # upper feather plane. Height alone cannot select a human neck reliably.
    face=np.clip(((points@front)-(float((eyes@front).mean())-.03))/.02,0,1)*np.clip((points[:,2]-(eye_z-.14))/.025,0,1)
    ears=np.clip(sum((workflow.group_weights(s.template,g.name) for g in s.template.vertex_groups if g.name.startswith(('FACIAL_L_Ear','FACIAL_R_Ear'))),np.zeros(len(points))),0,1)
    strength*=1-np.maximum(face,ears)
    mask=skin_anatomy.rasterize(atlas,strength[vertices[tri]],(width,height))[::-1].copy()
    valid=skin_anatomy.rasterize(atlas,np.ones((len(tri),3)),(width,height))[::-1]>.99
    for _ in range(int(padding)):
        count=np.zeros((height,width),np.float32);total=np.zeros_like(plane);amount=np.zeros_like(mask)
        for dy,dx in ((-1,0),(1,0),(0,-1),(0,1)):
            v=np.roll(valid,(dy,dx),(0,1))
            if dy>0:v[0,:]=False
            elif dy<0:v[-1,:]=False
            if dx>0:v[:,0]=False
            elif dx<0:v[:,-1]=False
            count+=v;total+=np.roll(plane,(dy,dx),(0,1))*v[:,:,None];amount+=np.roll(mask,(dy,dx),(0,1))*v
        new=~valid&(count>0);plane[new]=total[new]/count[new,None];mask[new]=amount[new]/count[new];valid|=new
    result=base.copy();result.name=s.character_name+'_BodyGuidedCollarReference';pixels=paint_session.pixels(base);pixels[:,:,:3]=pixels[:,:,:3]*(1-mask[:,:,None])+plane*mask[:,:,None];result.pixels.foreach_set(pixels.ravel());result.update()
    report=dict(seam_points=len(hi),maximum_geometry_gap_mm=float(np.linalg.norm(hp[hi]-bp[bi],axis=1).max()*1000*context.scene.unit_settings.scale_length),feather_z=[float(low),float(high)],body_atlas_untouched=True)
    return (result,report,mask) if return_mask else (result,report)


def clear_collar_projection(context, mask):
    return clear_projection_detail(context,mask)


def clear_projection_detail(context,mask,*,obj=None):
    """Attenuate invalid projection detail in an explicit native skin mask.

    Tangent normal vectors blend toward neutral, then normalize only inside
    the mask. Cavity zero denotes smooth skin. Geometry is retained; select
    the fitted head or body explicitly when repairing another skin region.
    """
    head=obj or context.scene.cm_settings.result;changed=[]
    for kind in ('NORMAL','CAVITY'):
        images={n.image.as_pointer():n.image for mat in head.data.materials if mat and mat.use_nodes
                for n in mat.node_tree.nodes if n.type=='TEX_IMAGE' and n.image and n.get('cm_map_kind')==kind}
        if not images:
            suffix='_Body' if head==context.scene.cm_features.body_result and context.scene.cm_settings.part=='FULL_BODY' else ''
            path=Path(bpy.path.abspath(context.scene.cm_settings.project_dir))/'Maps'/(context.scene.cm_settings.character_name+suffix+'_'+kind+'.png')
            if not path.is_file():raise ValueError('Prepare one '+kind+' map before collar cleanup')
            image=bpy.data.images.load(str(path),check_existing=True);image.colorspace_settings.name='Non-Color';images[image.as_pointer()]=image
        if len(images)!=1:raise ValueError('Prepare one '+kind+' map before collar cleanup')
        image=next(iter(images.values()));pixels=paint_session.pixels(image)
        if mask.shape!=pixels.shape[:2] or not np.isfinite(mask).all() or mask.min()<0 or mask.max()>1:
            raise ValueError('Use the reviewed collar mask at the map resolution')
        if kind=='NORMAL':
            vectors=pixels[:,:,:3]*2-1;vectors*=1-mask[:,:,None];vectors[:,:,2]+=mask
            vectors/=np.maximum(np.linalg.norm(vectors,axis=2,keepdims=True),1e-8)
            selected=mask>0;pixels[:,:,:3][selected]=(vectors*.5+.5)[selected]
        # Curvature cavity uses zero for a smooth surface, one for recesses.
        else:pixels[:,:,:3]*=1-mask[:,:,None]
        image.pixels.foreach_set(pixels.ravel());image.update();paint_session.atomic_save(image,bpy.path.abspath(image.filepath_raw))
        if image.packed_file:image.pack()
        changed.append(kind)
    is_body=head==context.scene.cm_features.body_result and context.scene.cm_settings.part=='FULL_BODY' or context.scene.cm_settings.part=='BODY'
    return dict(maps=changed,body_atlas_untouched=not is_body,target='BODY' if is_body else 'HEAD',geometry_preserved=True)
