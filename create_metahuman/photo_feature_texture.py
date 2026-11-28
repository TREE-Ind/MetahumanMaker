"""Bounded reference-image color transfer for a selected native facial feature."""
import numpy as np
from scipy.interpolate import RBFInterpolator
from PIL import Image,ImageDraw,ImageFilter
from .photo_color_core import raster,sample

MOUTH=[61,146,91,181,84,17,314,405,321,375,291,409,270,269,267,0,37,39,40,185,
       78,95,88,178,87,14,317,402,318,324,308,415,310,311,312,13,82,81,80,191]


def lips(data, observations, photo, base, *, camera_y=-1.45,camera_z=1.65,
         focal_mm=100.,sensor_mm=30.,render_size=1024):
    """Project observed lip detail; keep geometry and unrelated atlas pixels."""
    p=data['points'];tri=data['faces'];uv=data['uv'];weights=data['weights'];h,w=base.shape[:2]
    reference=np.asarray(observations['reference']['landmarks']);current=np.asarray(observations['current']['landmarks'])
    warp=RBFInterpolator(current[MOUTH],reference[MOUTH],kernel='thin_plate_spline',smoothing=.25)
    f=render_size*focal_mm/sensor_mm;depth=p[:,1]-camera_y
    screen=np.column_stack((render_size*.5+p[:,0]*f/depth,render_size*.5-(p[:,2]-camera_z)*f/depth))
    mask=Image.new('L',(photo.shape[1],photo.shape[0]));ImageDraw.Draw(mask).polygon([tuple(x) for x in reference[MOUTH[:20]]],fill=255)
    mask=np.asarray(mask.filter(ImageFilter.GaussianBlur(1.2)),np.float32)/255
    output=base.copy();influence=np.zeros((h,w),np.float32)
    normals=np.cross(p[tri[:,1]]-p[tri[:,0]],p[tri[:,2]]-p[tri[:,0]])
    selected=np.flatnonzero((weights[tri].max(1)>.02)&(normals[:,1]<0))
    for i in selected:
        ids=tri[i];pixels=raster(uv[i],w,h)
        if pixels is None:continue
        y,x,bary=pixels;image_points=bary@screen[ids];mapped=warp(image_points);coord=mapped/[photo.shape[1],photo.shape[0]]
        amount=np.clip(bary@weights[ids]*3,0,1)*sample(mask,coord)*.9
        rgb=sample(photo.astype(np.float32)/255,coord)
        valid=(mapped[:,0]>=0)&(mapped[:,0]<photo.shape[1])&(mapped[:,1]>=0)&(mapped[:,1]<photo.shape[0]);amount*=valid
        use=amount>influence[y,x];y,x,amount,rgb=y[use],x[use],amount[use],rgb[use]
        output[y,x,:3]=base[y,x,:3]*(1-amount[:,None])+rgb*amount[:,None];influence[y,x]=amount
    return output,influence,dict(method='PHOTO_OBSERVED_LIP_COLOR',changed_texels=int(np.count_nonzero(influence)),geometry_changed=False)


def eyelids(data,observations,photo,base,*,camera_y=-1.45,camera_z=1.65,
            focal_mm=100.,sensor_mm=30.,render_size=1024):
    """Continue observed lid skin over previously unobserved lid texels.

    Reference sclera/iris pixels are excluded from the skin transfer. Hidden
    skin uses the nearest upper/lower lid strip, without altering the globe.
    """
    p=data['points'];tri=data['faces'];uv=data['uv'];weights=np.asarray(data['eye_weights']);h,w=base.shape[:2]
    # Native L/R is anatomical; observations use image-left/image-right.
    # Determine correspondence from the actual spatial support, never labels.
    weights=weights[np.argsort([np.average(p[:,0],weights=row) for row in weights])]
    factor=render_size*focal_mm/sensor_mm/(p[:,1]-camera_y);screen=np.c_[render_size*.5+p[:,0]*factor,render_size*.5-(p[:,2]-camera_z)*factor]
    ref=observations['reference'];cur=observations['current'];scale=cur['iris_spacing']/ref['iris_spacing']
    output=base.copy();influence=np.zeros((h,w),np.float32);unobserved=np.zeros((h,w),np.float32)
    normals=np.cross(p[tri[:,1]]-p[tri[:,0]],p[tri[:,2]]-p[tri[:,0]])
    for k in range(2):
        target=np.asarray(ref['eyes'][k]['points']);anchor=np.asarray(cur['landmarks'])[[468,473][k]]-np.asarray(ref['landmarks'])[[468,473][k]]*scale
        estimated=target*scale+anchor;warp=RBFInterpolator(estimated,target,kernel='thin_plate_spline',smoothing=.1)
        top=target[:9];bottom=np.vstack((target[8:],target[:1]));top=top[np.argsort(top[:,0])];bottom=bottom[np.argsort(bottom[:,0])]
        selected=np.flatnonzero((weights[k][tri].max(1)>.03)&(normals[:,1]<0))
        for i in selected:
            ids=tri[i];pixels=raster(uv[i],w,h)
            if pixels is None:continue
            y,x,bary=pixels;mapped=warp(bary@screen[ids]);upper=np.interp(mapped[:,0],top[:,0],top[:,1]);lower=np.interp(mapped[:,0],bottom[:,0],bottom[:,1])
            inside=(mapped[:,0]>top[0,0])&(mapped[:,0]<top[-1,0])&(mapped[:,1]>upper)&(mapped[:,1]<lower)
            above=mapped[:,1]<(upper+lower)*.5
            mapped[inside&above,1]=upper[inside&above]-2.5;mapped[inside&~above,1]=lower[inside&~above]+2.5
            amount=np.clip(bary@weights[k][ids]*3,0,1)*.9;rgb=sample(photo.astype(np.float32)/255,mapped/[photo.shape[1],photo.shape[0]])
            keep=amount>influence[y,x];yy,xx,a=y[keep],x[keep],amount[keep]
            output[yy,xx,:3]=base[yy,xx,:3]*(1-a[:,None])+rgb[keep]*a[:,None];influence[yy,xx]=a
            np.maximum.at(unobserved,(y,x),inside.astype(float)*amount)
    return output,influence,unobserved,dict(method='OBSERVED_LID_SKIN_CONTINUATION',changed_texels=int(np.count_nonzero(influence)),hidden_skin_texels=int(np.count_nonzero(unobserved)),eye_image_pixels_excluded=True)
