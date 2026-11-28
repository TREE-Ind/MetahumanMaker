"""Local photo-observed lid contour transport, preserving globe placement."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.interpolate import RBFInterpolator
from .ocular_surface import _aperture_margin


def transport_margin(adjacency, laplacian, count, margin, shift, *, rings=7):
    """Propagate measured aperture displacement through a bounded native collar."""
    selected = np.zeros(count, dtype=bool)
    selected[margin] = True
    for _ in range(rings):
        selected |= adjacency @ selected.astype(float) > 0
    outer = selected & ~np.isin(np.arange(count), margin) & (adjacency @ (~selected).astype(float) > 0)
    fixed = np.union1d(margin, np.flatnonzero(outer))
    free = np.setdiff1d(np.flatnonzero(selected), fixed)
    delta = np.zeros((count, 3))
    delta[margin[:, None], [0, 2]] = shift
    if len(free):
        delta[free] = spsolve(laplacian[free][:, free].tocsc(), -laplacian[free][:, fixed] @ delta[fixed])
    return delta, np.flatnonzero(selected)


def solve(data, observations):
    basis=data['eye_basis'];reference=data['parameter_reference']@basis;current=data['current']@basis
    tolerance=max(np.linalg.norm(np.ptp(reference,axis=0))*1e-6,1e-9)
    _,weld=np.unique(np.rint(reference/tolerance).astype(np.int64),axis=0,return_inverse=True);count=np.bincount(weld)
    def physical(p):return np.column_stack([np.bincount(weld,weights=p[:,i])/count for i in range(3)])
    p=physical(current);anatomy=physical(data['anatomy_reference_head']@basis);faces=weld[data['triangles']]
    edges=np.unique(np.sort(np.vstack((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]])),axis=1),axis=0);edges=edges[edges[:,0]!=edges[:,1]]
    adj=sparse.coo_matrix((np.ones(len(edges)*2),(np.r_[edges[:,0],edges[:,1]],np.r_[edges[:,1],edges[:,0]])),shape=(len(count),len(count))).tocsr();L=sparse.diags(np.asarray(adj.sum(1)).ravel())-adj
    output=p.copy();reports=[];ref=observations['reference'];cur=observations['current'];scale=cur['iris_spacing']/ref['iris_spacing']
    for k in range(2):
        cap=np.unique(weld[data['eye_cap_'+str(k)]]);rim=np.unique(weld[data['eye_rim_'+str(k)]])
        margin,inside,ring,calibration=_aperture_margin(anatomy,faces,adj,cap,rim,data['anatomy_eye_'+str(k)]@basis,data['eye_triangles_'+str(k)])
        src=np.asarray(cur['eyes'][k]['points']);target=np.asarray(ref['eyes'][k]['points'])*scale
        target+=np.asarray(cur['landmarks'])[[468,473][k]]-np.asarray(ref['landmarks'])[[468,473][k]]*scale
        width=np.ptp(p[margin,0]);factor=cur['eyes'][k]['width_pixels']/width
        center=(p[margin][:,[0,2]].min(0)+p[margin][:,[0,2]].max(0))/2;image_center=(src[0]+src[8])/2
        query=(p[margin][:,[0,2]]-center)*[factor,-factor]+image_center
        shift=RBFInterpolator(src, target-src,kernel='thin_plate_spline',smoothing=.1)(query)/[factor,-factor]
        if np.linalg.norm(shift,axis=1).max()>.0035:raise ValueError('Photo lid change exceeds the reviewed 3.5 mm limit')
        delta,ids=transport_margin(adj,L,len(p),margin,shift)
        # This edits observed aperture shape only. Hidden socket clearance is
        # a separate anatomical solve; it must not inflate the visible collar.
        result=p+delta
        if np.linalg.norm(delta[ids],axis=1).max()>.0035:raise ValueError('The photo contour exceeds the bounded local adjustment')
        output[ids]=result[ids]
        reports.append(dict(eye=k,reference_width_over_ipd=ref['eyes'][k]['width_pixels']/ref['iris_spacing'],before_width_over_ipd=cur['eyes'][k]['width_pixels']/cur['iris_spacing'],maximum_change_mm=float(np.linalg.norm(result[ids]-p[ids],axis=1).max()*1000),margin_vertices=len(margin),globe_unchanged=True))
    return (output[weld]@basis.T),reports
