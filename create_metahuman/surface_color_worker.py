"""Full-resolution source color transfer by deterministic surface correspondence."""
import json,sys,time,itertools
from pathlib import Path
import numpy as np
from PIL import Image
import igl
from scipy.ndimage import distance_transform_edt


def tangent_frame(points, faces, uv, normals):
    """Return the U tangent and signed V bitangent for each triangle."""
    edges = points[faces[:, 1:]] - points[faces[:, :1]]
    chart = uv[:, 1:] - uv[:, :1]
    determinant = chart[:, 0, 0] * chart[:, 1, 1] - chart[:, 0, 1] * chart[:, 1, 0]
    tangent = (edges[:, 0] * chart[:, 1, 1, None] - edges[:, 1] * chart[:, 0, 1, None])
    tangent *= np.where(determinant < 0, -1, 1)[:, None]
    length = np.linalg.norm(tangent, axis=1, keepdims=True)
    tangent /= np.maximum(length, 1e-20)
    return tangent, np.cross(normals, tangent) * np.sign(determinant)[:, None]


def sample_texture(texture, uv):
    height, width = texture.shape[:2]
    xy = uv * [width, height] - .5
    base = np.floor(xy).astype(np.int64)
    x, y = base.T
    fx, fy = (xy - base).T
    samples = np.stack((texture[y%height,x%width],texture[y%height,(x+1)%width],
                        texture[(y+1)%height,x%width],texture[(y+1)%height,(x+1)%width]))
    weights = np.stack(((1-fx)*(1-fy),fx*(1-fy),(1-fx)*fy,fx*fy))
    return np.einsum('kn,knc->nc', weights, samples)


def run(config_file):
    config_file=Path(config_file);cfg=json.loads(config_file.read_text());data=np.load(cfg['geometry'])
    size=int(cfg['size']);positions=np.zeros((size,size,3),np.float32);normals=np.zeros_like(positions);valid=np.zeros((size,size),bool)
    p=data['target_points'];tri=data['target_faces'];uv=data['target_uv']
    maps=cfg.get('material_maps')
    chart_indices=np.zeros((size,size),np.int32) if maps else None
    for chart_index,(ids,chart) in enumerate(zip(tri,uv)):
        q=chart*size-.5;low=np.maximum(np.ceil(q.min(0)).astype(int),0);high=np.minimum(np.floor(q.max(0)).astype(int),size-1)
        if np.any(high<low):continue
        a,b,c=q;den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(den)<1e-12:continue
        y,x=np.mgrid[low[1]:high[1]+1,low[0]:high[0]+1]
        u=((b[1]-c[1])*(x-c[0])+(c[0]-b[0])*(y-c[1]))/den
        v=((c[1]-a[1])*(x-c[0])+(a[0]-c[0])*(y-c[1]))/den;w=1-u-v
        inside=(u>=-1e-7)&(v>=-1e-7)&(w>=-1e-7)
        block=positions[low[1]:high[1]+1,low[0]:high[0]+1];values=u[:,:,None]*p[ids[0]]+v[:,:,None]*p[ids[1]]+w[:,:,None]*p[ids[2]]
        old=valid[low[1]:high[1]+1,low[0]:high[0]+1]
        if np.any(old&inside&(np.linalg.norm(values-block,axis=2)>.001)):raise ValueError('Overlapping native UV charts have conflicting surfaces')
        block[inside]=values[inside];old|=inside
        normal=np.cross(p[ids[1]]-p[ids[0]],p[ids[2]]-p[ids[0]]);normal/=max(float(np.linalg.norm(normal)),1e-20)
        normals[low[1]:high[1]+1,low[0]:high[0]+1][inside]=normal
        if maps:
            chart_indices[low[1]:high[1]+1,low[0]:high[0]+1][inside]=chart_index
    source=data['source_points'].astype(np.float64);faces=data['source_faces'].astype(np.int64);suv=data['source_uv']
    color=np.asarray(Image.open(cfg['source_image']).convert('RGB'),np.float32)[::-1]/255
    discarded=0;cutoff=float(cfg.get('source_empty_cutoff',0))
    if not 0<=cutoff<=.2:raise ValueError('Review source coverage before excluding empty source texels')
    if cutoff:
        hh,ww=color.shape[:2];samples=np.concatenate((suv,suv.mean(1)[:,None,:]),axis=1);cells=np.floor(samples*[ww,hh]).astype(int)
        covered=(color[cells[:,:,1]%hh,cells[:,:,0]%ww].max(2)>cutoff).all(1)
        discarded=int((~covered).sum());faces=faces[covered];suv=suv[covered]
        if len(faces)<len(covered)*.5:raise ValueError('The reviewed color floor excludes too much source geometry')
    tree=igl.AABB();tree.init(source,faces)
    cross=np.cross(source[faces[:,1]]-source[faces[:,0]],source[faces[:,2]]-source[faces[:,0]])
    source_normals=cross/np.maximum(np.linalg.norm(cross,axis=1,keepdims=True),1e-20)
    directions=np.asarray([v for v in itertools.product((-1,0,1),repeat=3) if any(v)],float);directions/=np.linalg.norm(directions,axis=1,keepdims=True)
    oriented={};corrected=0;unresolved=0
    color=np.where(color<=.04045,color/12.92,((color+.055)/1.055)**2.4)
    output=np.zeros((size*size,3),np.float32);ids=np.flatnonzero(valid);max_distance=0.;sum_distance=0.
    if maps:
        normal_map=np.asarray(Image.open(maps['source_normal']).convert('RGB'))[::-1]
        roughness_map=np.asarray(Image.open(maps['source_roughness']).convert('RGB'))[::-1,:,1:2]
        source_t,source_b=tangent_frame(source,faces,suv,source_normals)
        target_cross=np.cross(p[tri[:,1]]-p[tri[:,0]],p[tri[:,2]]-p[tri[:,0]])
        target_n=target_cross/np.maximum(np.linalg.norm(target_cross,axis=1,keepdims=True),1e-20)
        target_t,target_b=tangent_frame(p,tri,uv,target_n)
        output_normal=np.full((size*size,3),[128,128,255],np.uint8)
        output_roughness=np.full((size*size,1),150,np.uint8)
    print('Surface texels: '+str(len(ids)),flush=True)
    for start in range(0,len(ids),131072):
        batch=ids[start:start+131072];query=positions.reshape(-1,3)[batch].astype(np.float64);d,index,closest=tree.squared_distance(source,faces,query)
        target_normals=normals.reshape(-1,3)[batch];bad=np.einsum('ij,ij->i',source_normals[index],target_normals)<.2
        if bad.any():
            rows=np.flatnonzero(bad);groups=(target_normals[rows]@directions.T).argmax(1)
            for group in np.unique(groups):
                if int(group) not in oriented:
                    selected=np.flatnonzero(source_normals@directions[group]>.45);subfaces=faces[selected];subtree=igl.AABB();subtree.init(source,subfaces);oriented[int(group)]=(selected,subfaces,subtree)
                selected,subfaces,subtree=oriented[int(group)];part=rows[groups==group];dd,ii,cc=subtree.squared_distance(source,subfaces,query[part])
                maximum=cfg['maximum_distance']
                if 'orientation_extra_distance' in cfg:
                    maximum=np.minimum(maximum,np.sqrt(d[part])+float(cfg['orientation_extra_distance']))
                accepted=(dd<=maximum**2)&(np.einsum('ij,ij->i',source_normals[selected[ii]],target_normals[part])>.2)
                keep=part[accepted];d[keep]=dd[accepted];index[keep]=selected[ii[accepted]];closest[keep]=cc[accepted]
                corrected+=int(accepted.sum());unresolved+=int((~accepted).sum())
        maximum=float(np.sqrt(d.max(initial=0)));max_distance=max(max_distance,maximum);sum_distance+=float(d.sum())
        if maximum>cfg['maximum_distance']:raise ValueError('Source color correspondence exceeds the reviewed distance: '+str(maximum))
        corners=source[faces[index]];a=corners[:,1]-corners[:,0];b=corners[:,2]-corners[:,0];c=closest-corners[:,0]
        aa=np.einsum('ij,ij->i',a,a);ab=np.einsum('ij,ij->i',a,b);bb=np.einsum('ij,ij->i',b,b);ac=np.einsum('ij,ij->i',a,c);bc=np.einsum('ij,ij->i',b,c);den=aa*bb-ab*ab
        if np.any(np.abs(den)<1e-24):raise ValueError('The closest source triangle is degenerate')
        u=(bb*ac-ab*bc)/den;v=(aa*bc-ab*ac)/den;weights=np.stack((1-u-v,u,v),axis=1)
        coord=np.einsum('ni,nij->nj',weights,suv[index])
        rgb=sample_texture(color,coord)
        output[batch]=np.where(rgb<=.0031308,rgb*12.92,1.055*np.maximum(rgb,0)**(1/2.4)-.055)
        if maps:
            source_normal=source_normals[index]
            ts=sample_texture(normal_map,coord)/127.5-1
            ts[:,1]*=-1  # glTF source image with Blender's bottom-up UVs.
            tangent=source_t[index]*ts[:,0,None]+source_b[index]*ts[:,1,None]
            axis=np.cross(source_normal,target_normals)
            agreement=np.einsum('ij,ij->i',source_normal,target_normals)
            # Shortest-arc rotation preserves relief while the base surface changes.
            rotation=np.cross(axis,tangent)
            tangent+=rotation+np.cross(axis,rotation)/np.maximum(1+agreement[:,None],.1)
            target=chart_indices.ravel()[batch]
            confidence=np.clip((agreement-.15)/.45,0,1)*np.clip((.050-np.sqrt(d))/.035,0,1)
            mapped=np.column_stack((np.einsum('ij,ij->i',tangent,target_t[target])*confidence,
                                   -np.einsum('ij,ij->i',tangent,target_b[target])*confidence,
                                   np.maximum(ts[:,2],.05)))
            mapped/=np.maximum(np.linalg.norm(mapped,axis=1,keepdims=True),1e-20)
            output_normal[batch]=np.rint(np.clip(mapped*.5+.5,0,1)*255).astype(np.uint8)
            roughness=sample_texture(roughness_map,coord)[:,0]
            output_roughness[batch,0]=np.rint(roughness*confidence+150*(1-confidence)).astype(np.uint8)
        if start%(131072*8)==0:print(str(min(start+len(batch),len(ids)))+'/'+str(len(ids)),flush=True)
    output=output.reshape(size,size,3);distance,nearest=distance_transform_edt(~valid,return_indices=True);pad=(~valid)&(distance<=12)
    output[pad]=output[nearest[0][pad],nearest[1][pad]]
    Image.fromarray(np.rint(np.clip(output[::-1],0,1)*255).astype(np.uint8)).save(cfg['output'])
    if maps:
        for values,key in ((output_normal,'target_normal'),(output_roughness,'target_roughness')):
            values=values.reshape(size,size,-1)
            values[pad]=values[nearest[0][pad],nearest[1][pad]]
            Image.fromarray(values[::-1] if values.shape[2]==3 else values[::-1,:,0]).save(maps[key])
    report=dict(status='complete',method='UV_SURFACE_TO_ORIENTATION_COMPATIBLE_SOURCE_TRIANGLE',texels=len(ids),maximum_distance_mm=max_distance*1000,rms_distance_mm=float(np.sqrt(sum_distance/len(ids))*1000),invented_pixels=False,excluded_empty_source_faces=discarded,source_empty_cutoff=cutoff,opposing_surface_correspondences_replaced=corrected,unresolved_orientation_queries_retaining_nearest_source=unresolved)
    config_file.with_suffix('.report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':run(sys.argv[1])
