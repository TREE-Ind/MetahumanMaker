"""Measured lateral limb-section transport in an upright X/Y/Z frame."""
import numpy as np,json
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def radial_limb_transport(source_points, source_faces, target_points, target_faces, levels, *, lateral_minimum):
    """Transport isolated upright limb sections without nearest-wall jumps.

    Preserve height and circumferential order. Suitable for a forearm/wrist
    region whose horizontal sections are single, star-shaped closed contours;
    fingers, torso junctions and concave sections require another fit method.
    Returns destinations only: callers must feather and guard the movement.
    """
    levels=np.asarray(levels,float)
    if levels.ndim!=1 or len(levels)<3 or np.any(np.diff(levels)<=0) or not np.isfinite(levels).all():
        raise ValueError('Supply increasing finite cross-section heights')
    if not np.isfinite(lateral_minimum) or lateral_minimum<=0:
        raise ValueError('Supply a positive lateral separation from the torso')
    result=np.asarray(target_points,float).copy()
    for side in (-1,1):
        ids=np.flatnonzero((target_points[:,0]*side>lateral_minimum)&(target_points[:,2]>=levels[0])&(target_points[:,2]<=levels[-1]))
        samples=[]
        for z in levels:
            pair=[]
            for points,faces in ((source_points,source_faces),(target_points,target_faces)):
                choices=[q for q in contours(points,faces,z) if np.mean(q[:,0])*side>lateral_minimum]
                if len(choices)!=1:raise ValueError('Select an isolated forearm section, above the fingers and below the elbow')
                q=choices[0][:,:2];center=(q.min(0)+q.max(0))*.5;delta=q-center
                angles=np.arctan2(delta[:,1],delta[:,0]);order=np.argsort(angles)
                pair.append((center,angles[order],np.linalg.norm(delta,axis=1)[order]))
            source,target=pair;delta=target_points[ids,:2]-target[0];angle=np.arctan2(delta[:,1],delta[:,0]);direction=np.column_stack((np.cos(angle),np.sin(angle)))
            sr=np.interp(angle,source[1],source[2],period=2*np.pi);tr=np.interp(angle,target[1],target[2],period=2*np.pi)
            samples.append(source[0]+direction*(sr*np.linalg.norm(delta,axis=1)/np.maximum(tr,1e-8))[:,None])
        samples=np.asarray(samples)
        for j,index in enumerate(ids):
            for axis in (0,1):result[index,axis]=np.interp(target_points[index,2],levels,samples[:,j,axis])
    return result

def contours(points,faces,height):
 p=points[faces];low=p[:,:,2].min(1);high=p[:,:,2].max(1);p=p[(low<height)&(high>height)];segments=[]
 # Generic non-vertex plane intersections yield exactly two crossed edges.
 hits=np.zeros((len(p),3,3));cross=np.zeros((len(p),3),bool)
 for k,(i,j) in enumerate([(0,1),(1,2),(2,0)]):
  a=p[:,i];b=p[:,j];cross[:,k]=(a[:,2]<height)!=(b[:,2]<height);factor=np.divide(height-a[:,2],b[:,2]-a[:,2],out=np.zeros(len(p)),where=abs(b[:,2]-a[:,2])>1e-14);hits[:,k]=a+factor[:,None]*(b-a)
 valid=cross.sum(1)==2;edges=hits[valid][cross[valid]].reshape(-1,2,3);flat=edges.reshape(-1,3)
 if not len(flat):return []
 _,first,weld=np.unique(np.rint(flat/1e-6).astype(np.int64),axis=0,return_index=True,return_inverse=True);pairs=weld.reshape(-1,2);n=weld.max()+1;adj=coo_matrix((np.ones(len(pairs)*2),(np.r_[pairs[:,0],pairs[:,1]],np.r_[pairs[:,1],pairs[:,0]])),shape=(n,n)).tocsr();_,labels=connected_components(adj,directed=False);q=flat[first];return [q[labels==i] for i in np.unique(labels) if (labels==i).sum()>=8]


def lateral_offsets(source_points, source_faces, target_points, target_faces, levels, *, lateral_band, maximum_offset=.08):
    """Measure per-side X/Y offsets from matching horizontal surface cuts.

    The caller supplies the upright frame, sampled heights and anatomical
    transport mask. The lateral strip follows the outer limb at each height,
    including the shoulder where an arm section joins the torso. This avoids
    selecting torso skin merely because it is closer to a misplaced arm.
    """
    levels=np.asarray(levels,float)
    if levels.ndim!=1 or len(levels)<3 or not np.isfinite(levels).all() or np.any(np.diff(levels)<=0):raise ValueError('Supply at least three increasing finite section heights')
    if not 0<lateral_band<maximum_offset*2 or not 0<maximum_offset<=.15:raise ValueError('Supply a bounded lateral limb strip and movement limit')
    offsets=np.zeros((2,len(levels),2));report=[]
    for i,z in enumerate(levels):
        source=contours(source_points,source_faces,float(z));target=contours(target_points,target_faces,float(z))
        if not source or not target:raise ValueError('Both body surfaces must cover every selected limb height')
        for k,side in enumerate([-1,1]):
            centers=[]
            for sections in [source,target]:
                q=np.concatenate(sections);extreme=np.max(q[:,0]*side);part=q[q[:,0]*side>extreme-lateral_band]
                if len(part)<8:raise ValueError('The lateral limb section has insufficient surface support')
                centers.append((part[:,:2].min(0)+part[:,:2].max(0))*.5)
            delta=centers[0]-centers[1]
            if np.linalg.norm(delta)>maximum_offset:raise ValueError('The observed limb offset exceeds the reviewed movement limit')
            offsets[k,i]=delta;report.append(dict(height=float(z),side=side,offset_mm=(delta*1000).tolist()))
    return offsets,report
