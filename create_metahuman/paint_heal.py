"""Prepare chart-aware color repair references for explicit Smart Paint masks."""
import numpy as np


def heal_uv(pixels,damage,coverage,*,donor_floor=95,radius=5):
    """Continue existing texture pixels without pulling atlas background inward.

    Return a proposal, not a publication. Each damaged UV island supplies its
    own donors. Only the supplied damage mask changes; artist approval or the
    calling agent's visual review still owns applying the result.
    """
    import cv2
    from scipy.ndimage import distance_transform_edt
    pixels=np.asarray(pixels);damage=np.asarray(damage,dtype=bool);coverage=np.asarray(coverage,dtype=bool)
    if pixels.dtype!=np.uint8 or pixels.ndim!=3 or pixels.shape[2]!=3 or damage.shape!=pixels.shape[:2] or coverage.shape!=damage.shape:
        raise ValueError('Use an RGB8 atlas and matching explicit damage/coverage masks')
    damage=damage&coverage;_,labels=cv2.connectedComponents(coverage.astype(np.uint8));result=pixels.copy();charts=0
    for label in np.unique(labels[damage]):
        if label==0:continue
        chart=labels==label;hole=damage&chart;ys,xs=np.where(chart);y0,y1=ys.min(),ys.max()+1;x0,x1=xs.min(),xs.max()+1
        region=chart[y0:y1,x0:x1];patch=pixels[y0:y1,x0:x1].copy();local=hole[y0:y1,x0:x1]
        donors=region&(~local)&(patch.max(2)>=donor_floor)
        if not donors.any():raise ValueError('The affected UV island has no valid color donors')
        _,nearest=distance_transform_edt(~donors,return_indices=True);padding=~region;patch[padding]=patch[nearest[0][padding],nearest[1][padding]]
        filled=cv2.inpaint(patch,local.astype(np.uint8)*255,radius,cv2.INPAINT_TELEA);result[y0:y1,x0:x1][local]=filled[local];charts+=1
    return result,dict(method='SAME_UV_ISLAND_COLOR_CONTINUATION',changed_texels=int(damage.sum()),islands=charts,atlas_background_excluded=True)
