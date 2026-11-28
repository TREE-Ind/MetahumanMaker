"""Pose-space blending of local arm morphs, independent of clip time."""

import math


def _unit(quaternion):
    if len(quaternion)!=4 or not all(math.isfinite(value) for value in quaternion):
        raise ValueError('Use finite XYZW joint rotations')
    length=math.sqrt(sum(value*value for value in quaternion))
    if length<1e-8:
        raise ValueError('A joint rotation is degenerate')
    return tuple(value/length for value in quaternion)


def relative(parent, child):
    """Child rotation in its parent's coordinate frame, in XYZW order."""
    ax,ay,az,aw=_unit(parent)
    bx,by,bz,bw=_unit(child)
    return (aw*bx-ax*bw-ay*bz+az*by,
            aw*by+ax*bz-ay*bw-az*bx,
            aw*bz-ax*by+ay*bx-az*bw,
            aw*bw+ax*bx+ay*by+az*bz)


def signature(rotations, side):
    upper,lower,hand=(rotations[name+'_'+side] for name in ('upperarm','lowerarm','hand'))
    return relative(upper,lower),relative(lower,hand)


def _distance(a,b):
    def angle(first,second):
        dot=abs(sum(x*y for x,y in zip(_unit(first),_unit(second))))
        return math.degrees(2*math.acos(min(1.,dot)))
    elbow=angle(a[0],b[0])
    wrist=angle(a[1],b[1])
    return math.hypot(elbow,.65*wrist)


def weights(pose, neutral, samples, *, radius_degrees=50.):
    """Assign one arm's weights using compact support and an exact neutral gate."""
    if not math.isfinite(radius_degrees) or radius_degrees<=0 or not samples:
        raise ValueError('Supply calibrated samples and a positive support radius')
    separation=min(_distance(neutral,example) for example in samples.values())
    if separation<1.:
        raise ValueError('Corrective pose samples must differ from neutral')
    distance_to_neutral=_distance(pose,neutral)
    gate=min(1.,max(0.,(distance_to_neutral-.35*separation)/(.45*separation)))
    gate=gate*gate*(3-2*gate)
    if gate<=0:
        return {name:0. for name in samples}
    distances={name:_distance(pose,example) for name,example in samples.items()}
    closest=min(distances,key=distances.get)
    if distances[closest]<.001:
        return {name:gate if name==closest else 0. for name in samples}
    kernels={}
    for name,distance in distances.items():
        ratio=min(distance/radius_degrees,1.)
        kernels[name]=(1-ratio)**4*(1+4*ratio)
    values={name:kernels[name]/max(distance**2,1e-6) for name,distance in distances.items()}
    total=sum(values.values())
    strength=gate*max(kernels.values())
    return {name:strength*value/total if total else 0. for name,value in values.items()}
