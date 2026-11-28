"""Masked frontal depth fitting with visibility and protected-coordinate guards."""
import numpy as np
from .ocular_surface import FrontSurface


def fit(points,triangles,source_points,source_faces,weights,*,maximum_mm=5.,visibility_tolerance_mm=.2):
    points=np.asarray(points,float);weights=np.asarray(weights,float)
    if weights.shape!=(len(points),) or not np.isfinite(weights).all() or weights.min()<0 or weights.max()>1:raise ValueError('Supply an explicit bounded per-vertex feature mask')
    if not 0<maximum_mm<=10:raise ValueError('Use a local depth correction of at most ten millimeters')
    ids=np.flatnonzero(weights>0);query=points[ids][:,[0,2]]
    current_depth=FrontSurface(points,triangles)(query)
    visible=abs(current_depth-points[ids,1])<=visibility_tolerance_mm/1000
    ids=ids[visible];query=query[visible]
    source_depth=FrontSurface(source_points,source_faces)(query);delta=(source_depth-points[ids,1])*weights[ids]
    target=points.copy();target[ids,1]+=np.clip(delta,-maximum_mm/1000,maximum_mm/1000)
    return target,dict(method='MASKED_VISIBLE_SOURCE_DEPTH',vertices=len(ids),maximum_change_mm=float(np.max(abs(target[:,1]-points[:,1]))*1000),before_rms_mm=float(np.sqrt(np.mean((source_depth-points[ids,1])**2))*1000),after_rms_mm=float(np.sqrt(np.mean((source_depth-target[ids,1])**2))*1000),lateral_and_vertical_coordinates_preserved=True)


def fit_dual_reference_profiles(data, *, throat_only=False):
    """Conform the skull and upper throat while attaching to the fitted body."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    from scipy.spatial import cKDTree
    from .collar_fit_core import ramp, section_radii
    from .surface_contacts import crossings
    from .surface_fairing import fair

    p, scan, body = (data[name] for name in ('points', 'detail_source', 'source'))
    full, skin_scan, body_faces = (data[name] for name in ('triangles', 'detail_faces', 'source_faces'))
    exterior, families = data['exterior'], data['weld']
    split = int(data['split'])
    skin = full[exterior[full].all(1)]
    width = np.linspace(-.095, .095, 99)
    heights = np.linspace(-.224, .125, 190)
    grid_x, grid_z = np.meshgrid(width, heights)
    unit = float(data['scale']) * 1000.

    def sample_depth(positions, faces, front):
        origin = .24 if front else -.38
        direction = -1. if front else 1.
        starts = np.column_stack((width, np.full(len(width), origin)))
        rays = np.broadcast_to((0., direction), starts.shape)
        return origin + direction * section_radii(positions, faces, starts, heights, rays)

    def field(front):
        native = sample_depth(p, skin, front)
        detailed = sample_depth(scan, skin_scan, front)
        torso = sample_depth(body, body_faces, front)
        if front:
            # The upper two scans have different throat placement. Truncate
            # their curves at the jaw turn and use only the lower branch.
            def turns(depth):
                change = np.diff(depth, axis=0)
                select = (heights[1:, None] > -.152) & (heights[1:, None] < -.070)
                change = np.where(select & np.isfinite(change) & (depth[1:] > -.065), change, -np.inf)
                rows = np.argmax(change, axis=0)
                return heights[rows + 1], change[rows, np.arange(len(rows))] > .020
            tn, sn = turns(native)
            td, sd = turns(detailed)
            good = sn & sd & (abs(width) < .066)
            if good.sum() < 20:
                raise ValueError('Both aligned scans need a visible jaw-to-throat transition')
            turn = np.interp(width, width[good], np.minimum(tn[good], td[good]))
            trusted = grid_z < turn[None] - .005
            detailed_share = ramp(grid_z, -.196, -.129) * (1-ramp(abs(grid_x), .042, .066))
            target = torso + (detailed-torso)*detailed_share
            valid = (trusted & np.isfinite(native) & np.isfinite(target) & (abs(grid_x)<.067)
                     & (abs(target-native)<.039) & (grid_z>-.201))
            authority = (ramp(grid_z, -.199, -.166) * (1-ramp(abs(grid_x), .044, .066))
                         * (1-ramp(grid_z, turn[None]-.017, turn[None]-.004)))
        else:
            detail_share = ramp(grid_z, -.172, -.078)
            target = torso + (detailed-torso)*detail_share
            # At the crown the body scan is taller. The high-detail head
            # defines the supported upper surface even at missing body rays.
            target = np.where((detail_share > .999) & np.isfinite(detailed), detailed, target)
            valid = (np.isfinite(native) & np.isfinite(target) & (grid_z>-.184)
                     & (abs(target-native)<.053) & (native<-.115))
            authority = ramp(grid_z, -.182, -.150) * (1-ramp(abs(grid_x), .074, .094))
        kernel = (5., 5.5) if front else (6.0, 8.0)
        mass = gaussian_filter(valid.astype(float), kernel)
        measured = gaussian_filter(np.where(valid,target-native,0.), kernel)
        change = measured/np.maximum(mass,1e-9) * authority
        return native, target, valid, mass, change

    rear, front = field(False), field(True)
    count = np.bincount(families)
    def average(points):
        return np.column_stack([np.bincount(families, weights=dim)/count for dim in points.T])
    centers = average(p)
    x,y,z=p.T
    indices = ((z-heights[0])/(heights[1]-heights[0]), (x-width[0])/(width[1]-width[0]))
    def sample(values):
        return map_coordinates(values, indices, order=1, mode='nearest')
    rear_drop = np.clip(sample(rear[4]), -.028, .030)
    # One monotone depth mapping across the back of the skull. The ear,
    # cheek and front of the head remain on their existing coordinates.
    anchor = -.076 - .023 * ramp(abs(x), .038, .078)
    back_blend = ramp(anchor-y, .005, .078) * ramp(sample(rear[3]), .23, .78)
    # At the nape the two sides of a cross section largely agree on depth
    # translation. Carry the whole section so the side wall follows it.
    central = abs(width) < .025
    neck_values = rear[4][:,central] * rear[3][:,central]
    neck_move = np.sum(neck_values, axis=1) / np.maximum(rear[3][:,central].sum(1), 1e-9)
    neck_move = np.interp(z, heights, neck_move)
    neck_band = (1-ramp(z, -.100, -.056)) * (1-ramp(abs(x), .078, .100))
    jaw_boundary = -.006 - .051 * ramp(z, -.133, -.096)
    neck_front = 1-ramp(y, jaw_boundary-.048, jaw_boundary)
    neck_shift = np.clip(neck_move, -.013, .024) * neck_front
    shift = rear_drop * back_blend * (1-neck_band) + neck_shift * neck_band
    if throat_only:
        # Continue only the lower anterior branch after the neck and skull
        # are seated. Leave the visible mandible on the accepted scan fit.
        front_surface = sample(np.where(front[2], front[0], -.063))
        anterior = (ramp(y, front_surface-.048, front_surface-.014)
                    * (1-ramp(y, front_surface+.006, front_surface+.026)))
        support = (ramp(sample(front[3]), .12, .65) * ramp(z, -.197, -.149)
                   * (1-ramp(z, -.116, -.093)) * (1-ramp(y, -.036, -.017))
                   * (1-ramp(abs(x), .039, .063)))
        valid = front[2]
        denominator = gaussian_filter(valid.astype(float), (7., 5.))
        numerator = gaussian_filter(np.where(valid, front[1]-front[0], 0.), (7., 5.))
        throat_depth = numerator/np.maximum(denominator, 1e-9)
        shift = np.clip(sample(throat_depth), -.008, .0085) * anterior * support
    shift[split:] = 0.
    locked = np.union1d(families[data['head_seam']], families[split:])
    shift[np.isin(families,locked)] = 0.
    shift = (np.bincount(families,weights=shift)/count)[families]
    active=(abs(shift)>1e-10)[skin].any(1)
    tol=float(np.linalg.norm(np.ptp(p[:split],axis=0))*1e-6)
    allowed=crossings(p,skin,families,pairs=True,tolerance=tol,active_faces=active)

    occiput = rear[2] & (abs(grid_x)<.061) & (grid_z>-.074) & (grid_z<.082)
    nape = rear[2] & (abs(grid_x)<.058) & (grid_z>-.157) & (grid_z<-.082)
    throat = front[2] & (abs(grid_x)<.041) & (grid_z>-.163) & (grid_z<-.118)

    def measure(points):
        measured=(sample_depth(points,skin,False),sample_depth(points,skin,True))
        stats={}
        for name,idx,witness in (('rear skull',0,occiput),('upper nape',0,nape),('under-chin throat',1,throat)):
            target=(rear,front)[idx][1]
            actual=measured[idx][witness]
            delta=np.where(np.isfinite(actual), actual-target[witness], .045)
            stats[name]=float(np.sqrt(np.mean(delta**2))*unit)
        return stats

    if min(occiput.sum(),nape.sum(),throat.sum())<40:
        return p.copy(), {'accepted':False}
    before=measure(p)
    report=dict(accepted=False,before=before,trials=[])
    blocked=np.empty(0,int)
    best=None
    gains = (.63, .52, .42) if throat_only else (1., .88, .73, .57, .43)
    for gain in gains:
        weight=1.
        if len(blocked):
            distance=cKDTree(centers[blocked]).query(centers)[0]
            weight=ramp(distance[families],.005,.018)
        q=p.copy()
        q[:,1]+=shift*gain*weight
        new=crossings(q,skin,families,pairs=True,tolerance=tol,active_faces=active)-allowed
        if new:
            blocked=np.union1d(blocked,families[skin[np.asarray(sorted(new),dtype=int)]])
            report['trials'].append(dict(gain=gain,new_crossings=len(new)))
            continue
        stats=measure(q)
        report['trials'].append(dict(gain=gain,**stats))
        score=sum(stats.values())
        progress = stats['under-chin throat'] < .90 * before['under-chin throat'] if throat_only else score<.88*sum(before.values())
        if max(stats[k]-before[k] for k in before)>.15 or not progress:
            continue
        if best is None or score<best[0]:
            best=score,q,stats,gain
    if best is not None:
        _,q,after,gain=best
        lateral_neck = (ramp(z, -.179, -.145) * (1-ramp(z, -.044, -.006))
                        * (1-ramp(y, -.100, -.073)) * ramp(y, -.192, -.164)
                        * ramp(abs(x), .020, .038) * (1-ramp(abs(x), .080, .097)) * exterior)
        underside = (ramp(z, -.164, -.138) * (1-ramp(z, -.108, -.084))
                     * ramp(y, -.102, -.077) * (1-ramp(y, -.028, -.012))
                     * (1-ramp(abs(x), .048, .069)) * exterior)
        lateral_neck = underside * .87 if throat_only else np.maximum(lateral_neck, underside * .87)
        lateral_neck[np.isin(families,locked)] = 0.
        regional = np.ones(len(count))
        np.minimum.at(regional,families,lateral_neck)
        lateral_neck = regional[families]
        moving = (lateral_neck > .004)[skin].any(1) | active
        base_contacts = crossings(p,skin,families,pairs=True,tolerance=tol,active_faces=moving)
        for strength in (38., 14.):
            polished,_ = fair(p,skin,q,.24+1.3*(1-lateral_neck),lateral_neck<=.004,strength,
                              reference=q,retention=.18,edge_length_weighted=True)
            adjustment = (polished-q)*lateral_neck[:,None]
            adjusted = q + average(adjustment)[families]
            if crossings(adjusted,skin,families,pairs=True,tolerance=tol,active_faces=moving)-base_contacts:
                continue
            check=measure(adjusted)
            if sum(check.values())<=sum(after.values())+.65:
                q,after=adjusted,check
                report['side_fairing']=strength
                break
        report.update(accepted=True,after=after,gain=gain)
        return q,report
    return p.copy(),report



def fit_side_profile_planes(data):
    """Repair side head and neck planes with scan sections and fixed anatomy."""
    from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
    from scipy.spatial import cKDTree
    from .collar_fit_core import ramp, section_radii
    from .head_volume_fit import surface_normals
    from .surface_contacts import crossings
    from .surface_fairing import fair

    original, scan, body = (data[k] for k in ('points', 'detail_source', 'source'))
    full, sf, bf = (data[k] for k in ('triangles', 'detail_faces', 'source_faces'))
    split, weld = int(data['split']), data['weld']
    skin = full[data['exterior'][full].all(1)]
    p = original
    height = np.linspace(-.180, .067, 132)
    depth = np.linspace(-.199, -.012, 114)
    y_grid, z_grid = np.meshgrid(depth, height)
    starts = np.column_stack((depth, np.full(len(depth), -.17)))
    inward = np.broadcast_to((0., 1.), starts.shape)

    def side(points, faces, sign):
        yz_x = points[:, (1, 0, 2)].copy()
        yz_x[:, 1] *= sign
        return section_radii(yz_x, faces, starts, height, inward)

    origin = np.array([[0., -.39]])
    direction = np.array([[0., 1.]])
    def rear(points, faces):
        return section_radii(points,faces,origin,height,direction)[:,0]

    native_stations = rear(p,skin)
    def register_neck(points, faces):
        measured = rear(points,faces)
        good = np.isfinite(measured) & np.isfinite(native_stations)
        good &= (height > -.173) & (height < -.068)
        if good.sum() < 15:
            raise ValueError('The side fit needs two scans with an observed upper neck')
        residual = np.interp(height,height[good],native_stations[good]-measured[good])
        smooth = gaussian_filter1d(residual,4.1)
        result = points.copy()
        result[:,1] += np.interp(points[:,2],height,smooth)
        return result

    neck_source = register_neck(scan,sf)
    neck_body = register_neck(body,bf)
    x,y,z = p.T
    # Leave the ear, inner lids and chin on their fitted positions. The
    # temple and neck use different scan authority at the occupied plane.
    temple_support = (ramp(z,-.033,-.018)*(1-ramp(z,.045,.062))*ramp(y,-.083,-.066)
                      *(1-ramp(y,-.027,-.013))*ramp(abs(x),.039,.058)
                      *(1-ramp(abs(x),.088,.098)))
    collar_support = (ramp(z,-.174,-.147)*(1-ramp(z,-.079,-.054))*ramp(y,-.173,-.150)
                      *(1-ramp(y,-.062,-.044))*ramp(abs(x),.022,.039)
                      *(1-ramp(abs(x),.079,.099)))
    weight = np.maximum(temple_support,collar_support) * data['exterior']
    weight[split:] = 0.
    weight[data['head_seam']] = 0.
    count = np.bincount(weld)
    shared = np.ones(len(count))
    np.minimum.at(shared,weld,weight)
    weight=shared[weld]
    move = np.zeros(len(p))
    normal = surface_normals(p,skin)[1]
    watched=[]
    for sign in (-1.,1.):
        baseline=side(p,skin,sign)
        temple=side(scan,sf,sign)
        upper=side(neck_source,sf,sign)
        lower=side(neck_body,bf,sign)
        mix=ramp(z_grid,-.154,-.094)
        neck=lower+(upper-lower)*mix
        side_width=.17-baseline
        t = ((z_grid>-.030)&(z_grid<.054)&(y_grid>-.079)&(y_grid<-.018)&
             (side_width>.043)&(side_width<.091))
        n = ((z_grid>-.166)&(z_grid<-.066)&(y_grid>-.164)&(y_grid<-.054)&
             (side_width>.030)&(side_width<.087))
        ids=np.flatnonzero((sign*x<0)&(weight>.002))
        ranges=((z[ids]-height[0])/(height[1]-height[0]),(y[ids]-depth[0])/(depth[1]-depth[0]))
        def read(field):
            return map_coordinates(field,ranges,order=1,mode='nearest')
        for name,station,target,mobility,kernel in (
                ('temple',t,temple,temple_support,(2.45,2.2)),
                ('side neck',n,neck,collar_support,(4.,4.1))):
            trusted=station&np.isfinite(target)&np.isfinite(baseline)&(abs(target-baseline)<.023)
            known=gaussian_filter(trusted.astype(float),kernel)
            filtered=gaussian_filter(np.where(trusted,target,0.),kernel)/np.maximum(known,1e-9)
            sampled_depth=.17+sign*x[ids]
            gap=abs(read(np.where(trusted,baseline,0.))-sampled_depth)
            support=(ramp(read(known),.31,.82)*(1-ramp(gap,.0018,.012))
                     *ramp(-sign*normal[ids,0],.02,.42)*np.minimum(mobility[ids],weight[ids]))
            motion=read(filtered)-sampled_depth
            move[ids]+=sign*np.clip(motion,-.007,.007)*support
            core = trusted & (((z_grid>-.018)&(z_grid<.043)&(y_grid>-.069)&(y_grid<-.028))
                              if name=='temple' else ((z_grid>-.147)&(z_grid<-.086)&(y_grid>-.149)&(y_grid<-.066)))
            watched.append((name,sign,target,core))
    if any(w[3].sum()<35 for w in watched):
        return p.copy(),{'accepted':False}
    move=(np.bincount(weld,weights=move)/count)[weld]
    centers=np.column_stack([np.bincount(weld,weights=v)/count for v in p.T])
    mask=(abs(move)>1e-10)[skin].any(1)
    tolerance=np.linalg.norm(np.ptp(p[:split],axis=0))*1e-6
    options=dict(pairs=True,tolerance=tolerance,active_faces=mask)
    previous=crossings(p,skin,weld,**options)
    unit=float(data['scale'])*1000

    def measure(points):
        metrics={}
        for sign in (-1.,1.):
            measured=side(points,skin,sign)
            for label,section,reference,observed in watched:
                if section==sign:
                    diff=measured[observed]-reference[observed]
                    diff=np.where(np.isfinite(diff),diff,.021)
                    metrics.setdefault(label,[]).append(float(np.sqrt(np.mean(diff**2))*unit))
        return metrics

    before=measure(p)
    report=dict(accepted=False,before=before,trials=[])
    blocked=np.empty(0,int)
    for gain in (1.,.85,.68,.55,.42):
        retention=1.
        if len(blocked):
            gap=cKDTree(centers[blocked]).query(centers)[0]
            retention=ramp(gap[weld],.003,.012)
        q=p.copy()
        q[:,0]+=move*gain*retention
        hits=crossings(q,skin,weld,**options)-previous
        if hits:
            blocked=np.union1d(blocked,weld[skin[np.asarray(sorted(hits),dtype=int)]])
            report['trials'].append(dict(gain=gain,crossings=len(hits)))
            continue
        after=measure(q)
        report['trials'].append(dict(gain=gain,regions=after))
        if all(sum(after[name])<=sum(initial)*.93 and max(a-b for a,b in zip(after[name],initial))<.12
               for name,initial in before.items()):
            # Reconstruct the short sharp transitions between observed rays
            # in the temporal surface, keeping the in-plane anatomy exact.
            soft = np.minimum(temple_support,weight)
            unlocked = soft > .015
            inspected = unlocked[skin].any(1) | mask
            allowed = crossings(p,skin,weld,pairs=True,tolerance=tolerance,active_faces=inspected)
            for strength in (44.,18.):
                balanced,_ = fair(p,skin,q,1.2-.75*soft,~unlocked,strength,reference=q,
                                  retention=.15,edge_length_weighted=True)
                refined=q.copy()
                patch=(balanced[:,0]-q[:,0])*soft*.50
                refined[:,0]+=(np.bincount(weld,weights=patch)/count)[weld]
                hit=crossings(refined,skin,weld,pairs=True,tolerance=tolerance,active_faces=inspected)-allowed
                if hit:
                    continue
                stats=measure(refined)
                if sum(stats['temple']) <= sum(after['temple'])+.30:
                    q,after=refined,stats
                    report['temple_fairing']=strength
                    break
            if 'template' in data:
                side_sign = (-1., 1.)[int(np.argmax(after['temple']))]
                rebuilt, rebuild_report = _rebuild_temporal_crease(data,p,q,skin,side_sign)
                if rebuild_report:
                    q,after = rebuilt,measure(rebuilt)
                    report['crease_rebuild'] = rebuild_report
            report.update(accepted=True,gain=gain,after=after)
            return q,report
    return p.copy(),report


def _rebuild_temporal_crease(data, original, fitted, skin, sign):
    """Rebalance the sampled temple strip using the native rest surface."""
    from .collar_fit_core import ramp, section_radii
    from .head_volume_fit import rebuild_crossing_patch
    from .surface_contacts import crossings

    split, weld = int(data['split']), data['weld']
    head_skin = skin[(skin < split).all(1)]
    x,y,z = fitted[:split].T
    # The temporal band runs from the lateral zygoma toward the forehead.
    guide = -.0435-.43*z
    seed = np.flatnonzero((sign*x<-.055)&(sign*x>-.087)&(z>-.007)&(z<.035)&(abs(y-guide)<.0046))
    if len(seed)<12:
        return fitted,None
    region = ((sign*x<-.047)&(sign*x>-.088)&(y>-.073)&(y<-.021)&(z>-.028)&(z<.051)
              & data['exterior'][:split])
    seed=seed[region[seed]]
    if len(seed)<12:
        return fitted,None
    try:
        target,_=rebuild_crossing_patch(fitted[:split],data['template'],head_skin,weld[:split],
                                        seed,~region,radius=.016)
    except ValueError:
        return fitted,None
    authority=ramp(z,-.028,-.012)*(1-ramp(z,.037,.051))*ramp(y,-.073,-.064)*(1-ramp(y,-.031,-.021))
    count=np.bincount(weld[:split])
    motion=(target-fitted[:split])*authority[:,None]
    motion=np.column_stack([np.bincount(weld[:split],weights=v)/np.maximum(count,1) for v in motion.T])[weld[:split]]
    touched=np.r_[(abs(motion)>1e-10).any(1), np.zeros(len(fitted)-split,bool)]
    tol=np.linalg.norm(np.ptp(original[:split],axis=0))*1e-6
    options=dict(pairs=True,tolerance=tol,active_faces=touched[skin].any(1))
    baseline=crossings(original,skin,weld,**options)

    depths=np.linspace(-.071,-.024,80)
    heights=np.linspace(-.024,.044,100)
    samples=np.column_stack((depths,np.full(len(depths),-.17)))
    directions=np.broadcast_to((0.,1.),samples.shape)
    def trace(points,faces):
        aligned=points[:,(1,0,2)].copy()
        aligned[:,1]*=sign
        return section_radii(aligned,faces,samples,heights,directions)
    reference=trace(data['detail_source'],data['detail_faces'])
    y_grid,z_grid=np.meshgrid(depths[1:-1],heights)
    band=(abs(y_grid-(-.0435-.43*z_grid))<.005)&(z_grid>-.007)&(z_grid<.035)
    unit=float(data['scale'])*1000
    def measure(points):
        depth=trace(points,head_skin)
        error=(depth-reference)[:,1:-1]
        bend=np.diff(depth-reference,2,axis=1)
        keep=band&np.isfinite(error)&np.isfinite(bend)
        if keep.sum()<35:
            return float('inf'),float('inf')
        return float(np.sqrt(np.mean(error[keep]**2))*unit),float(np.sqrt(np.mean(bend[keep]**2))*unit)

    width,bend=measure(fitted)
    for gain in (.62,.42):
        q=fitted.copy()
        q[:split]+=motion*gain
        if crossings(q,skin,weld,**options)-baseline:
            continue
        depth,crease=measure(q)
        if crease < bend*.76 and depth<=width+.86:
            return q,dict(side=sign,gain=gain,depth_rms_before_mm=width,depth_rms_after_mm=depth,
                          bend_rms_before_mm=bend,bend_rms_after_mm=crease)
    return fitted,None



def transfer_neck_scan_relief(data, *, fit_form=False):
    """Transfer neck scan sections while preserving the fitted collar."""
    from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
    from scipy.spatial import cKDTree

    from .collar_fit_core import ramp, section_radii
    from .surface_contacts import crossings

    p, dense, scan, body = (data[k] for k in ('points', 'dense', 'detail_source', 'source'))
    all_faces, df, sf, bf = (data[k] for k in ('triangles', 'dense_faces', 'detail_faces', 'source_faces'))
    ext, weld, split = data['exterior'], data['weld'], int(data['split'])
    skin = all_faces[ext[all_faces].all(1)]
    heights = np.linspace(-.249, -.083, 151) if fit_form else np.linspace(-.207, -.083, 116)
    phase = np.linspace(0, 2*np.pi, 144, endpoint=False)
    rays = np.column_stack((np.cos(phase), np.sin(phase)))
    axis = np.array([0., -.105])
    frame = np.array([[0., -.385], [0., .225]])
    along = np.array([[0., 1.], [0., -1.]])

    def place(points,faces):
        bounds=section_radii(points,faces,frame,heights,along)
        back,front=bounds[:,0]-.385,.225-bounds[:,1]
        safe=np.isfinite(back)&np.isfinite(front)&(heights>-.203)&(heights<-.131)
        safe&=(front-back>.044)&(front-back<.159)
        if safe.sum()<18:
            raise ValueError('The scan needs a continuous neck silhouette below the jaw')
        measured=(front+back)*.5
        origin=np.interp(heights,heights[safe],measured[safe])
        # Extrapolate the upper center from the rear outline so the jaw
        # cannot become the front endpoint of the neck chart.
        last=np.flatnonzero(safe)[-1]
        extending=np.arange(len(heights))>last
        origin[extending]=origin[last]+.72*np.where(np.isfinite(back[extending]),back[extending]-back[last],0.)
        return gaussian_filter1d(origin,5.)

    def chart(points,faces,origin):
        registered=points.copy()
        registered[:,1]+=axis[1]-np.interp(points[:,2],heights,origin)
        radius=section_radii(registered,faces,axis,heights,rays)
        # Outside this window rays can escape a partial scan or catch the jaw.
        trusted=np.isfinite(radius)&(radius>.020)&(radius<(.147 if fit_form else .103))
        return radius,trusted

    def filtered(samples,good,kernel):
        weights=gaussian_filter(good.astype(float),kernel,mode=('nearest','wrap'))
        values=gaussian_filter(np.where(good,samples,0.),kernel,mode=('nearest','wrap'))
        return values/np.maximum(weights,1e-9),weights

    def relief(samples,valid):
        small,mass=filtered(samples,valid,(.95,1.2))
        wide,outer=filtered(samples,valid,(7.4,8.5))
        return small-wide,np.minimum(mass,outer)

    def target(points,faces,center):
        return relief(*chart(points,faces,center))

    origin=place(p,skin)
    head_center=place(scan,sf)
    if fit_form:
        hd,hs=filtered(*chart(scan,sf,head_center),(3.0,3.2))
        accepted,bs=filtered(*chart(p,skin,origin),(2.,2.2))
        blend=ramp(heights,-.219,-.132)[:,None]
        reference=(1-blend)*accepted+blend*hd
        target_center=origin+blend[:,0]*(head_center-origin)
    else:
        body_center=place(body,bf)
        hd,hs=target(scan,sf,head_center)
        bd,bs=target(body,bf,body_center)
        blend=ramp(heights,-.169,-.113)[:,None]
        reference=(1-blend)*bd+blend*hd
        target_center=origin
    support=(1-blend)*bs+blend*hs
    # Front-facing stations must remain below the jaw shelf.
    upward_fan=ramp(rays[:,1],.05,.79)[None,:]
    upper=-.095-.031*upward_fan if fit_form else -.095-.034*upward_fan
    lower=ramp(heights[:,None],-.238,-.174) if fit_form else ramp(heights[:,None],-.195,-.167)
    high=upper-.026 if fit_form else upper-.012
    chart_mask=(lower*(1-ramp(heights[:,None],high,upper))
                *ramp(support,.62,.93))
    judge=chart_mask>.55
    if judge.sum()<200:
        return p.copy(),dense.copy(),{'accepted':False}

    body_mesh=skin[(skin>=split).all(1)]-split+len(dense)

    def observed_mesh(points,faces,torso=None):
        if fit_form and len(points)==len(dense):
            return np.vstack((points,p[split:] if torso is None else torso)),np.vstack((faces,body_mesh))
        return points,faces

    def native_delta(points,faces,strength):
        current,valid=chart(*observed_mesh(points,faces),origin)
        actual,confidence=filtered(current,valid,(2.,2.2)) if fit_form else relief(current,valid)
        maximum=.012 if fit_form else .0042
        residual=np.clip(reference-actual,-maximum,maximum)
        x,y,z=points.T
        yc=y-np.interp(z,heights,origin)
        radius=np.hypot(x,yc)
        angle=np.mod(np.arctan2(yc,x),2*np.pi)*(len(phase)/(2*np.pi))
        rows=(z-heights[0])/(heights[1]-heights[0])
        coordinates=(rows,angle)
        def sample(values):
            return map_coordinates(np.column_stack((values,values[:,0])),coordinates,order=1,mode='nearest')
        selected=(z>heights[0])&(z<heights[-1])
        authority=sample(chart_mask)*selected
        gap=abs(sample(np.where(valid,current,0.))-radius)
        authority*=ramp(sample(confidence),.63,.92)
        # Match the side walls and muscle bands. Preserve the front and rear
        # silhouettes by giving those extreme directions a lower gain.
        lateral=abs(x)/np.maximum(radius,1e-9)
        if fit_form:
            authority*=(1-ramp(gap,.016,.037))*(1-ramp(abs(x),.095,.145))
        else:
            authority*=(1-ramp(gap,.002,.011))*(.32+.68*ramp(lateral,.16,.66))
        motion=np.column_stack((x,yc,np.zeros(len(x))))/np.maximum(radius[:,None],1e-9)
        motion*=sample(residual)[:,None]
        if fit_form:
            motion[:,1]+=np.clip(np.interp(z,heights,target_center-origin),-.012,.012)
        return motion*(authority*strength)[:,None]

    shift=native_delta(p,skin,1.04)
    sculpt_motion=None
    if fit_form:
        from .head_volume_fit import deformation

        # A common spatial field carries the head and dense collar across the
        # same transition into the torso. This removes ring-to-ring steps
        # that can survive an independent fit of each scan section.
        def volume_mask(points):
            x,y,z=points.T
            return (ramp(z,-.239,-.199)*(1-ramp(z,-.098,-.079))
                    *(1-ramp(abs(x),.109,.151))*ramp(y,-.248,-.226)
                    *(1-ramp(y,-.035,-.010)))

        weight=volume_mask(p)
        sculpt_weight=volume_mask(dense)
        native_ids=np.flatnonzero(weight>.001)
        dense_ids=np.flatnonzero(sculpt_weight>.001)
        points=np.vstack((p[native_ids],dense[dense_ids]))
        guide=p[native_ids]+shift[native_ids]
        authority=np.r_[weight[native_ids],sculpt_weight[dense_ids]][:,None]
        fitted=points.copy()
        for spacing,stiffness in ((.019,2.3),(.017,2.0)):
            samples=fitted[:len(native_ids)]
            field,_=deformation(fitted,samples,.25+.60*weight[native_ids],guide,spacing,smoothness=stiffness)
            fitted+=field*authority
        field=fitted-points
        shift=np.zeros_like(p)
        shift[native_ids]=field[:len(native_ids)]
        sculpt_motion=np.zeros_like(dense)
        sculpt_motion[dense_ids]=field[len(native_ids):]
    shift[~ext]=0.
    if not fit_form:
        shift[split:]=0.
        locked=np.union1d(weld[data['head_seam']],weld[split:])
        shift[np.isin(weld,locked)]=0.
    count=np.bincount(weld)
    shift=np.column_stack([np.bincount(weld,weights=a)/count for a in shift.T])[weld]
    allowed_faces=(np.linalg.norm(shift,axis=1)>1e-10)[skin].any(1)
    tol=float(np.linalg.norm(np.ptp(p[:split],axis=0))*1e-6)
    allowed=crossings(p,skin,weld,pairs=True,tolerance=tol,active_faces=allowed_faces)
    centers=np.column_stack([np.bincount(weld,weights=a)/count for a in p.T])
    blocked=np.empty(0,int)
    native=None
    for gain in (1.,.82,.65,.48,.34):
        retention=1.
        if len(blocked):
            distance=cKDTree(centers[blocked]).query(centers)[0]
            retention=ramp(distance[weld],.0024,.009)[:,None]
        proposed=p+shift*gain*retention
        hits=crossings(proposed,skin,weld,pairs=True,tolerance=tol,active_faces=allowed_faces)-allowed
        if not hits:
            native=proposed
            break
        blocked=np.union1d(blocked,weld[skin[np.asarray(sorted(hits),dtype=int)]])
    if native is None:
        return p.copy(),dense.copy(),{'accepted':False}
    if sculpt_motion is None:
        sculpt_motion=native_delta(dense,df,1.20)
    sculpt=dense+sculpt_motion
    # The dense layer has its own surface and must be collision-checked even
    # when the native template is valid.
    x,y,z=dense.T
    patch=((z>-.256)&(z<-.070)&(abs(x)<.158)&(y<-.015)&(y>-.265) if fit_form
           else (z>-.216)&(z<-.070)&(abs(x)<.130)&(y<-.015)&(y>-.238))
    from .neck_polish import guard_dense_patch
    sculpt,safety=guard_dense_patch(data,sculpt,region=patch)
    if sculpt is None:
        return p.copy(),dense.copy(),dict(accepted=False,dense_safety=safety)
    unit=float(data['scale'])*1000
    def measure(points,faces,torso=None):
        residual,seen=(filtered(*chart(*observed_mesh(points,faces,torso),target_center),(2.,2.2)) if fit_form
                       else target(points,faces,origin))
        mask=judge & (seen>.75)
        if mask.sum()<200:
            return {'rms_mm':float('inf'),'coverage':0.}
        error=residual[mask]-reference[mask]
        return dict(rms_mm=float(np.sqrt(np.mean(error**2))*unit),coverage=float(mask.sum()/judge.sum()))
    before=dict(native=measure(p,skin),sculpt=measure(dense,df))
    after=dict(native=measure(native,skin),sculpt=measure(sculpt,df,native[split:]))
    report=dict(accepted=all(after[k]['rms_mm'] < .97 * before[k]['rms_mm']
                             and after[k]['coverage'] >= before[k]['coverage']-.01 for k in before),
                before=before,after=after,dense_safety=safety,stations=int(judge.sum()),native_gain=gain,
                upper_body_maximum_movement_mm=float(np.linalg.norm(native[split:]-p[split:],axis=1).max(initial=0)*unit))
    return (native,sculpt,report) if report['accepted'] else (p.copy(),dense.copy(),report)



def fit_neck_anatomy(data):
    """Fit oriented neck surfaces to the detailed scan and continue into the collar."""
    import igl
    from .collar_fit_core import ramp
    from .head_volume_fit import deformation, fit_surface_patch, surface_normals
    from .neck_polish import guard_dense_patch
    from .surface_contacts import ContactStepGuard

    p,dense,source=(data[k] for k in ('points','dense','detail_source'))
    t,df,source_faces=(data[k] for k in ('triangles','dense_faces','detail_faces'))
    split,weld,exterior=int(data['split']),data['weld'],data['exterior']
    skin=t[exterior[t].all(1)]

    def mobility(points):
        x,y,z=points.T
        top=-.091-.042*ramp(y,-.173,-.062)
        return ((1-ramp(z,top-.016,top+.010))*ramp(z,-.193,-.165)
                *(1-ramp(abs(x),.078,.105))*ramp(y,-.200,-.181)*(1-ramp(y,-.030,-.011)))

    center=source[source_faces].mean(1)
    crop=(mobility(center)>.045)&(center[:,2]>-.184)&(abs(center[:,0])<.092)
    source_faces=source_faces[crop]
    weights=mobility(p)*exterior
    if len(source_faces)<80 or np.count_nonzero(weights>.1)<80:
        return p.copy(),dense.copy(),{'accepted':False}
    tol=float(np.linalg.norm(np.ptp(p[:split],axis=0))*1e-6)
    guard=ContactStepGuard(p,skin,weld=weld,movable=weights>1e-3,tolerance=tol)
    q,solver=fit_surface_patch(p,t,source,source_faces,exterior,weights,weld,
                               radii=(.028,.023,.017,.010),smoothness=.50,guard=guard)

    x,y,z=dense.T
    support=(ramp(z,-.204,-.169)*(1-ramp(z,-.086,-.067))*ramp(y,-.214,-.193)
             *(1-ramp(y,-.017,.012))*(1-ramp(abs(x),.083,.118)))
    xs,ys,zs=p.T
    core=(zs>-.203)&(zs<-.070)&(abs(xs)<.126)&(ys>-.226)&(ys<.015)
    ids=np.flatnonzero(support>.001)
    if len(ids)<150:
        return p.copy(),dense.copy(),{'accepted':False}
    pre,dst=p[core],q[core]
    magnitude=np.linalg.norm(dst-pre,axis=1)
    move,_=deformation(dense[ids],pre,.30+.45*ramp(magnitude,.0005,.0044),dst,.0125,smoothness=1.2)
    sculpt=dense.copy()
    sculpt[ids]+=move*support[ids,None]

    # Resolve any remaining source-normal mismatch in the sculpt at the
    # same attachment height. This keeps displaced skin from following a
    # neighboring shoulder or the underside of the jaw.
    scan_tree=igl.AABB()
    scan_tree.init(source,source_faces)
    scan_facing=surface_normals(source,source_faces)[0]
    shape_weight=mobility(dense)
    eligible=shape_weight>.19
    dense_patch=df[eligible[df].any(1)]
    area=dense[np.flatnonzero(eligible)]
    _,even=np.unique(np.floor(area/.0025).astype(int),axis=0,return_index=True)
    samples=np.flatnonzero(eligible)[even]
    native_ids=weights>.64
    sculpt_ids=samples[shape_weight[samples]>.64]
    if np.count_nonzero(native_ids)<20 or len(sculpt_ids)<20:
        return p.copy(),dense.copy(),{'accepted':False,'reason':'Insufficient scan coverage in the neck fit region'}
    for radius in (.012,.008):
        _, directions=surface_normals(sculpt,dense_patch)
        distance, match, closest=scan_tree.squared_distance(source,source_faces,sculpt[samples])
        reference=scan_facing[match]
        cosine=np.sum(reference*directions[samples],axis=1)
        observed=(distance<radius**2)&(cosine>.55)
        if observed.sum()<55:
            break
        selected=samples[observed]
        vectors=closest[observed]-sculpt[selected]
        directed=np.clip(np.einsum('ij,ij->i',vectors,reference[observed]),-.0030,.0030)
        correction=directed[:,None]*reference[observed]
        displacement,_=deformation(sculpt[ids],sculpt[selected],
                                   cosine[observed]**2 * shape_weight[selected],
                                   sculpt[selected]+correction,.0095,smoothness=1.5)
        sculpt[ids]+=displacement*(shape_weight[ids]*.70)[:,None]
    patch=(z>-.211)&(z<-.063)&(abs(x)<.131)&(y>-.237)&(y<.024)
    sculpt,receipt=guard_dense_patch(data,sculpt,region=patch)
    if sculpt is None:
        return p.copy(),dense.copy(),{'accepted':False,'dense_safety':receipt}

    unit=float(data['scale'])*1000.
    def measure(native,detail):
        def metric(points):
            squared=scan_tree.squared_distance(source,source_faces,points)[0]
            return float(np.sqrt(squared.mean())*unit)
        return dict(native_rms_mm=metric(native[native_ids]),sculpt_rms_mm=metric(detail[sculpt_ids]))

    before,after=measure(p,dense),measure(q,sculpt)
    report=dict(accepted=all(after[k]<.94*before[k] for k in before),before=before,after=after,
                solver=solver,dense_safety=receipt,
                upper_body_maximum_movement_mm=float(np.linalg.norm(q[split:]-p[split:],axis=1).max()*unit))
    return (q,sculpt,report) if report['accepted'] else (p.copy(),dense.copy(),report)


def fit_neck_continuity(data):
    """Fit a full neck section field between the detailed head and body scans."""
    from scipy.ndimage import gaussian_filter, map_coordinates

    from .collar_fit_core import ramp, section_radii
    from .neck_polish import guard_dense_patch
    from .surface_contacts import crossings
    from .surface_fairing import fair
    from .head_volume_fit import deformation, surface_normals

    points, dense, head, body = (data[k] for k in ('points', 'dense', 'detail_source', 'source'))
    faces, dense_faces, head_faces, body_faces = (
        data[k] for k in ('triangles', 'dense_faces', 'detail_faces', 'source_faces'))
    exterior, weld, split = data['exterior'], data['weld'], int(data['split'])
    skin = faces[exterior[faces].all(1)]
    torso = skin[(skin >= split).all(1)] - split + len(dense)
    heights = np.linspace(-.255, -.075, 121)
    angles = np.arange(144) * (2*np.pi/144)
    rays = np.column_stack((np.cos(angles), np.sin(angles)))
    center = np.array([0., -.102])
    zs = heights[:, None]
    anterior = ramp(rays[:, 1], .22, .68)
    upper = -.080 - .036*anterior
    lower = -.237 + .012*anterior
    patch = ramp(zs, lower, lower+.027)*(1-ramp(zs, upper-.013, upper))

    def section(p, t):
        limits = p[t, 2]
        relevant = (limits.max(1)>heights[0]) & (limits.min(1)<heights[-1])
        return section_radii(p, t[relevant], center, heights, rays)

    def filter_sections(radius, valid, sigma):
        weight = gaussian_filter(valid.astype(float), sigma, mode=('nearest', 'wrap'))
        radius = gaussian_filter(np.where(valid, radius, 0.), sigma, mode=('nearest', 'wrap'))
        return radius/np.maximum(weight, 1e-9), weight

    a, b = section(head, head_faces), section(body, body_faces)
    old = section(points, skin)
    # The truncated head scan can expose the opposite wall. Require its
    # radius to agree with adjacent sections and with the incoming neck.
    candidate = np.isfinite(a)&(a>.023)&(a<.127)&(abs(a-old)<.038)
    ah, ac = filter_sections(a, candidate, (1.05, 1.55))
    bh, bc = filter_sections(b, np.isfinite(b)&(b>.023)&(b<.19), (2.1, 2.1))
    head_weight = ramp(zs, -.226, -.163)*ramp(ac, .55, .87)
    body_weight = (1-head_weight)*ramp(bc, .68, .95)
    evidence = head_weight+body_weight
    target = (head_weight*ah+body_weight*bh)/np.maximum(evidence, 1e-9)
    smooth, confidence = filter_sections(target, evidence>.85, (5.5, 3.6))
    blend = (1-ramp(zs, -.175, -.152))*ramp(confidence, .60, .92)
    target += (smooth-target)*blend
    good = (evidence>.85)&np.isfinite(old)&(patch>.30)&(target>.023)
    if good.sum()<200:
        return points.copy(), dense.copy(), {'accepted': False, 'reason': 'Insufficient neck section coverage'}

    def move(p, radius):
        observed, coverage = filter_sections(radius, np.isfinite(radius), (.65, .80))
        xy = p[:, :2]-center
        length = np.linalg.norm(xy, axis=1)
        phase = np.mod(np.arctan2(xy[:, 1], xy[:, 0]), 2*np.pi)*len(angles)/(2*np.pi)
        row = (p[:, 2]-heights[0])*(len(heights)-1)/(heights[-1]-heights[0])

        def sample(a):
            return map_coordinates(np.column_stack((a, a[:, 0])), (row, phase), order=1, mode='nearest')

        valid = sample(patch)*ramp(sample(coverage*evidence), .70, .94)
        valid *= (1-ramp(abs(p[:, 0]), .105, .142))*(1-ramp(abs(length-sample(observed)), .006, .024))
        residual = np.clip(sample(target)-length, -.026, .026)
        out = np.zeros_like(p)
        out[:, :2] = xy/np.maximum(length[:, None], 1e-9)*(residual*valid)[:, None]
        return out

    delta = move(points, old)
    x, y, z = points.T
    collar = (ramp(z, -.247, -.195)*(1-ramp(z, -.135, -.112))
              *(1-ramp(abs(x), .099, .146))*exterior)
    smooth_shape, _ = fair(points, skin, points+delta, np.ones(len(points)),
                           collar<.004, 19., edge_length_weighted=True)
    delta += (smooth_shape-points-delta)*collar[:, None]
    family_pin = np.zeros(weld.max()+1, dtype=bool)
    np.logical_or.at(family_pin, weld, ~exterior | ~np.any(delta, axis=1))
    size = np.bincount(weld)
    family_delta = np.column_stack([np.bincount(weld, weights=c)/size for c in delta.T])
    family_delta[family_pin] = 0.
    active = np.any(family_delta[weld][skin], axis=(1, 2))
    tolerance = np.linalg.norm(np.ptp(points[:split], axis=0))*1e-6
    options = dict(pairs=True, active_faces=active, tolerance=tolerance)
    before_contacts = crossings(points, skin, weld, **options)
    detail_tri = np.vstack((dense_faces, torso))
    detail_before = section(np.vstack((dense, points[split:])), detail_tri)
    dx, _, dz = dense.T
    detail_support = ramp(dz, -.253, -.229)*(1-ramp(dz, -.113, -.083))*(1-ramp(abs(dx), .112, .154))
    dense_ids = np.flatnonzero(detail_support>.001)
    anchors = (collar>.004) | (np.any(delta, axis=1) & exterior)
    rim = data['head_seam']
    seam = points[rim]
    rear = seam[:, 1]<-.123
    head_skin = skin[(skin<split).all(1)]
    body_skin = skin[(skin>=split).all(1)]

    def seam_angle(p):
        a = surface_normals(p, head_skin)[1][rim][rear]
        b = surface_normals(p, body_skin)[1][split+data['body_seam']][rear]
        return float(np.quantile(np.degrees(np.arccos(np.clip(np.sum(a*b, axis=1), -1, 1))), .95))

    def error(radius):
        valid = good & np.isfinite(radius)
        if valid.sum() < .98*good.sum():
            return float('inf')
        return float(np.sqrt(np.mean((radius[valid]-target[valid])**2))*float(data['scale'])*1000)

    before = dict(native=error(old), sculpt=error(detail_before))
    seam_before = seam_angle(points) if rear.any() else 0.
    for gain in (1., .8, .6):
        native = points+gain*family_delta[weld]
        if crossings(native, skin, weld, **options)-before_contacts:
            continue
        spread, _ = deformation(dense[dense_ids], points[anchors], np.ones(anchors.sum()),
                                native[anchors], .016, smoothness=1.4)
        proposed = dense.copy()
        proposed[dense_ids] += spread*detail_support[dense_ids, None]
        sculpt, safety = guard_dense_patch(data, proposed,
                                          region=(dz>-.255)&(dz<-.071)&(abs(dx)<.157))
        if sculpt is None:
            continue
        after = dict(native=error(section(native, skin)),
                     sculpt=error(section(np.vstack((sculpt, native[split:])), detail_tri)))
        seam_after = seam_angle(native) if rear.any() else 0.
        if all(after[k]<.95*before[k] for k in before) and seam_after<=seam_before:
            report = dict(accepted=True, before_rms_mm=before, after_rms_mm=after,
                          stations=int(good.sum()), dense_safety=safety, gain=gain,
                          rear_seam_p95_deg={'before': seam_before, 'after': seam_after},
                          upper_body_maximum_movement_mm=float(
                              np.linalg.norm(native[split:]-points[split:],axis=1).max()*float(data['scale'])*1000))
            return native, sculpt, report
    return points.copy(), dense.copy(), {'accepted': False, 'before_rms_mm': before}

def fit_trapezius_shape(data):
    """Fit the shoulder saddle and neck walls from directional scan sections."""
    from scipy.ndimage import gaussian_filter, map_coordinates

    from .collar_fit_core import ramp, section_radii
    from .head_volume_fit import deformation, surface_normals
    from .neck_polish import guard_dense_patch
    from .surface_contacts import ContactStepGuard, crossings
    from .surface_fairing import fair

    p, dense, head, body = (data[k] for k in ('points', 'dense', 'detail_source', 'source'))
    triangles, dense_faces, hf, bf = (data[k] for k in ('triangles', 'dense_faces', 'detail_faces', 'source_faces'))
    exterior, weld, split = data['exterior'], data['weld'], int(data['split'])
    skin = triangles[exterior[triangles].all(1)]

    def read_surface(v, f, horizontal, rows, *, across, origin):
        # Rotate the sampling plane so the existing section intersector
        # traces either down onto the shoulders or forwards into the nape.
        v = v[:, across]
        bounds = v[f, 2]
        f = f[(bounds.max(1)>rows[0]) & (bounds.min(1)<rows[-1])]
        direction = -np.sign(origin)
        rays = np.broadcast_to((0., direction), (len(horizontal), 2))
        starts = np.column_stack((horizontal, np.full(len(horizontal), origin)))
        return origin+direction*section_radii(v, f, starts, rows, rays)

    def filtered(values, valid, sigma):
        weight = gaussian_filter(valid.astype(float), sigma)
        values = gaussian_filter(np.where(valid, values, 0.), sigma)
        return values/np.maximum(weight, 1e-10), weight

    def sample(grid, horizontal, rows, x, y):
        coords = ((y-rows[0])*(len(rows)-1)/(rows[-1]-rows[0]),
                  (x-horizontal[0])*(len(horizontal)-1)/(horizontal[-1]-horizontal[0]))
        return map_coordinates(grid, coords, order=1, mode='nearest')

    xs = np.linspace(-.237, .237, 159)
    ys = np.linspace(-.244, -.043, 113)
    height_fields = [read_surface(v, f, xs, ys, across=(0,2,1), origin=.115)
                     for v, f in ((p, skin), (head,hf), (body,bf))]
    prior, hd, bd = height_fields
    xx, yy = np.meshgrid(xs, ys)
    top = -.112 - .060*ramp(abs(xx), .077, .164)
    body_valid = np.isfinite(bd)&(bd<top+.018)&(bd>-.282)
    head_valid = (np.isfinite(hd)&(hd<top+.018)&(hd>-.261)
                  & (~body_valid | (hd>bd-.020)) & (hd<prior+.055))
    head_height, head_support = filtered(hd, head_valid, (2.6, 3.2))
    body_height, body_support = filtered(bd, body_valid, (2.4, 2.8))
    head_weight = (ramp(head_support, .63, .96)*ramp(yy, -.186, -.155)
                   *(1-ramp(abs(xx), .164, .221)))
    body_weight = (1-head_weight)*ramp(body_support, .68, .96)
    coverage = head_weight+body_weight
    shoulder = (head_weight*head_height+body_weight*body_height)/np.maximum(coverage, 1e-8)
    shoulder, shoulder_confidence = filtered(shoulder, coverage>.80, (2.0, 2.4))

    nx = np.linspace(-.130, .130, 97)
    nz = np.linspace(-.262, -.086, 108)
    old_back, head_back, body_back = [
        read_surface(v, f, nx, nz, across=(0,1,2), origin=-.41)
        for v, f in ((p,skin), (head,hf), (body,bf))]
    h_prior, h_support = filtered(head_back, np.isfinite(head_back)&(head_back<-.12)&(abs(head_back-old_back)<.04), (2.3, 2.4))
    b_prior, b_support = filtered(body_back, np.isfinite(body_back)&(body_back<-.130), (2.3, 2.4))
    choose = ramp(nz[:,None], -.226, -.153)*ramp(h_support, .60, .95)
    witness = choose + (1-choose)*ramp(b_support, .68, .96)
    nape = (choose*h_prior+(witness-choose)*b_prior)/np.maximum(witness, 1e-8)
    nape, nape_confidence = filtered(nape, witness>.82, (3.6, 2.4))

    front_x = np.linspace(-.087, .087, 89)
    front_z = np.linspace(-.214, -.104, 94)
    original_front = read_surface(p,skin,front_x,front_z,across=(0,1,2),origin=.14)
    detailed_front = read_surface(head,hf,front_x,front_z,across=(0,1,2),origin=.14)
    # Use the outside of the throat and drop rays that terminate on the
    # mandible or on the end of the cropped bust.
    observed_front = (np.isfinite(detailed_front)&(detailed_front<-.021)&(detailed_front>-.110)
                      &(abs(detailed_front-original_front)<.029))
    throat, throat_confidence = filtered(detailed_front,observed_front,(1.55,1.85))

    x,y,z = p.T
    observed, _ = filtered(prior, np.isfinite(prior)&(prior<-.09), (.85,.90))
    base_back, _ = filtered(old_back, np.isfinite(old_back), (.85,.90))
    normals = surface_normals(p, skin)[1]
    trap_weight = (ramp(abs(x), .057, .077)*(1-ramp(abs(x), .197, .233))
                   *ramp(y, -.239, -.216)*(1-ramp(y, -.067, -.046))
                   *ramp(z, -.318, -.263)*(1-ramp(z, -.129, -.098))
                   *ramp(normals[:,2], .19, .55)*ramp(sample(shoulder_confidence,xs,ys,x,y), .61,.91)
                   *(1-ramp(abs(z-sample(observed,xs,ys,x,y)), .006,.029)))
    nape_weight = ((1-ramp(abs(x), .082, .123))*ramp(z, -.257, -.207)
                   *(1-ramp(z, -.111, -.087))*ramp(-normals[:,1],.29,.70)
                   *ramp(sample(nape_confidence,nx,nz,x,z), .61,.91)
                   *(1-ramp(abs(y-sample(base_back,nx,nz,x,z)), .006,.026)))
    throat_weight = (ramp(z,-.194,-.176)*(1-ramp(z,-.134,-.119))
                     *(1-ramp(abs(x),.060,.084))*ramp(normals[:,1],.29,.65)
                     *ramp(sample(throat_confidence,front_x,front_z,x,z),.66,.95)
                     *(1-ramp(abs(y-sample(original_front,front_x,front_z,x,z)),.004,.015)))
    throat_weight = np.nan_to_num(throat_weight)
    goal = p.copy()
    goal[:,2] += np.clip(sample(shoulder,xs,ys,x,y)-z,-.034,.034)*trap_weight
    goal[:,1] += np.clip(sample(nape,nx,nz,x,z)-y,-.028,.028)*nape_weight
    goal[:,1] += np.clip(sample(throat,front_x,front_z,x,z)-y,-.019,.019)*throat_weight
    patch = (exterior*ramp(z,-.367,-.276)*(1-ramp(z,-.115,-.084))
             *(1-ramp(abs(x),.199,.264))*ramp(y,-.280,-.222)*(1-ramp(y,-.051,.031)))
    if np.count_nonzero(trap_weight>.5)<50 or np.count_nonzero(nape_weight>.5)<30:
        return p.copy(), dense.copy(), {'accepted': False, 'reason': 'Insufficient observed shoulder or nape surface'}

    support = np.maximum.reduce((trap_weight,nape_weight,throat_weight))
    fitted, _ = fair(p, skin, goal, .13+2.4*support, patch<.003, 21.,
                     reference=p, retention=.13, fairness_weights=patch, edge_length_weighted=True)
    delta = (fitted-p)*patch[:,None]
    count = np.bincount(weld)
    family_pin = np.zeros(len(count),bool)
    np.logical_or.at(family_pin,weld,patch<.003)
    family_delta = np.column_stack([np.bincount(weld,weights=axis)/count for axis in delta.T])
    family_delta[family_pin] = 0.
    delta = family_delta[weld]
    movable = ~family_pin[weld]
    active = movable[skin].any(1)
    tolerance = np.linalg.norm(np.ptp(p[:split],axis=0))*1e-6
    check = dict(pairs=True,active_faces=active,tolerance=tolerance)
    guard = ContactStepGuard(p,skin,weld=weld,movable=movable,tolerance=tolerance)
    dx,dy,dz = dense.T
    move_detail = (ramp(dz,-.338,-.245)*(1-ramp(dz,-.100,-.082))
                   *(1-ramp(abs(dx),.192,.263))*(1-ramp(dy,-.046,.024)))
    ids = np.flatnonzero(move_detail>.001)

    head_skin = skin[(skin<split).all(1)]
    body_skin = skin[(skin>=split).all(1)]
    def collar_angle(q):
        a = surface_normals(q,head_skin)[1][data['head_seam']]
        b = surface_normals(q,body_skin)[1][split+data['body_seam']]
        return np.degrees(np.arccos(np.clip(np.sum(a*b,axis=1),-1,1)))

    unit = float(data['scale'])*1000
    def metrics(q):
        values = {}
        for name, weight, axis in (('shoulder', trap_weight,2),('nape',nape_weight,1)):
            target = (sample(shoulder,xs,ys,q[:,0],q[:,1]) if axis==2 else
                      sample(nape,nx,nz,q[:,0],q[:,2]))
            watched = weight>.60
            values[name] = float(np.sqrt(np.mean((q[watched,axis]-target[watched])**2))*unit)
        watched = throat_weight>.55
        if watched.sum()>=24:
            residual = q[watched,1]-sample(throat,front_x,front_z,q[watched,0],q[watched,2])
            values['throat'] = float(np.sqrt(np.mean(residual**2))*unit)
        return values

    before = metrics(p)
    seam_before = collar_angle(p)
    trials = []
    for gain in (1.,.88,.76,.64):
        native = p+gain*delta
        # A trap height correction also changes where the nape meets that
        # height. Follow the rear scan wall as the shoulder rises.
        target_y = sample(nape,nx,nz,native[:,0],native[:,2])
        keep_error = (y-sample(nape,nx,nz,x,z))*.65
        rear_shift = np.clip(target_y+keep_error-native[:,1],-.016,.016)*nape_weight*patch
        rear_shift = np.bincount(weld,weights=rear_shift)/count
        rear_shift[family_pin] = 0.
        native[:,1] += rear_shift[weld]
        native = guard(p,native)
        added = crossings(native,skin,weld,**check)-guard.allowed
        seam_after = collar_angle(native)
        trial = dict(gain=gain, new_crossings=len(added), after_rms_mm=metrics(native),
                     seam_max_deg=float(seam_after.max()))
        trials.append(trial)
        if added:
            continue
        after = trial['after_rms_mm']
        if (np.any(seam_after>np.maximum(18.,seam_before+5.))
                or after['shoulder']>=.96*before['shoulder'] or after['nape']>before['nape']+.20
                or ('throat' in before and after['throat']>before['throat']+.30)):
            continue
        anchors = patch>.003
        flow, _ = deformation(dense[ids],p[anchors], .32+.62*support[anchors],
                              native[anchors], .017,smoothness=1.15)
        sculpt = dense.copy()
        sculpt[ids] += flow*move_detail[ids,None]
        sculpt, safety = guard_dense_patch(data,sculpt,region=(dz>-.344)&(dz<-.078)&(abs(dx)<.269))
        trial['dense_safety'] = safety
        if sculpt is not None:
            report = dict(accepted=True, before_rms_mm=before,after_rms_mm=after,gain=gain,
                          shoulder_samples=int(np.count_nonzero(trap_weight>.60)),dense_safety=safety,
                          native_restricted_vertices=int(np.count_nonzero(movable & np.all(native==p,axis=1))),
                          collar_max_angle_deg=dict(before=float(seam_before.max()),after=float(seam_after.max())),
                          maximum_shift_mm=float(np.linalg.norm(native-p,axis=1).max()*unit))
            return native,sculpt,report
    return p.copy(),dense.copy(),{'accepted':False,'before_rms_mm':before,'trials':trials}

def restore_collar_landmarks(data):
    """Restore body-scan clavicles and detailed-scan neck contours in one collar."""
    import igl
    from .collar_fit_core import ramp, refine_submental_profile
    from .collar_regions import collar_head_authority
    from .head_volume_fit import deformation, fit_surface_patch, surface_normals
    from .neck_polish import guard_dense_patch
    from .surface_contacts import ContactStepGuard

    p, detail, head, body = (data[k] for k in ('points', 'dense', 'detail_source', 'source'))
    triangles, df, hf, bf = (data[k] for k in ('triangles', 'dense_faces', 'detail_faces', 'source_faces'))
    ext, weld, split = data['exterior'], data['weld'], int(data['split'])
    skin = triangles[ext[triangles].all(1)]

    def shoulder(v):
        x,y,z = v.T
        lateral = ramp(abs(x),.052,.104)
        center = 1-ramp(z,-.228,-.197)
        top = -.149-.036*ramp(abs(x),.095,.193)
        return (np.maximum(lateral,center)*ramp(z,-.355,-.275)
                *(1-ramp(z,top-.028,top+.008))*(1-ramp(abs(x),.194,.254))
                *ramp(y,-.265,-.226)*(1-ramp(y,-.036,.009)))

    def throat(v):
        x,y,z = v.T
        top = -.094-.021*ramp(y,-.148,-.055)
        lower = -.202+.016*ramp(abs(x),.030,.077)
        return (ramp(z,lower,lower+.020)*(1-ramp(z,top-.013,top))*collar_head_authority(v)
                *(1-ramp(abs(x),.067,.098))*ramp(y,-.183,-.160)*(1-ramp(y,-.030,-.018)))

    tolerance = np.linalg.norm(np.ptp(p[:split],axis=0))*1e-6
    checks = []
    q = p.copy()
    for label, source, faces, support, radii in (
        ('clavicle and shoulder',body,bf,shoulder,(.032,.024,.017,.010)),
        ('neck contours',head,hf,throat,(.021,.015,.010,.006)),
    ):
        observed = faces[support(source[faces].mean(1))>.075]
        weights = support(p)*ext
        focus = weights>.57
        if len(observed)<80 or focus.sum()<40:
            return p.copy(),detail.copy(),{'accepted':False,'reason':f'Insufficient scan coverage for {label}'}
        tree = igl.AABB()
        tree.init(source,observed)
        checks.append((label,source,observed,tree,focus))
        guard = ContactStepGuard(q,skin,weld=weld,movable=weights>1e-3,tolerance=tolerance)
        q,_ = fit_surface_patch(q,triangles,source,observed,ext,weights,weld,radii=radii,
                                smoothness=1.1 if label=='clavicle and shoulder' else .72,guard=guard)

    # Trace the neck-to-jaw turn on the detailed scan. The shoulder scan
    # is useful below this region but has a different jaw and neck pitch.
    try:
        fitted_throat, throat_review = refine_submental_profile(
            q,triangles,head,hf,weld,ext,split=split,head_seam=data['head_seam'],tolerance=tolerance)
    except ValueError as exc:
        throat_review = {'accepted':False,'reason':str(exc)}
    if throat_review['accepted']:
        authority = collar_head_authority(p)
        family_authority = np.ones(int(weld.max())+1)
        np.minimum.at(family_authority,weld,authority)
        q += (fitted_throat-q)*family_authority[weld,None]

    h, b = data['head_seam'], data['body_seam']+split
    hfaces = skin[(skin<split).all(1)]
    bfaces = skin[(skin>=split).all(1)]

    def seam(v):
        a = surface_normals(v,hfaces)[1][h]
        bnormal = surface_normals(v,bfaces)[1][b]
        return np.degrees(np.arccos(np.clip(np.sum(a*bnormal,axis=1),-1,1)))

    unit = float(data['scale'])*1000
    def errors(v):
        return {key: float(np.sqrt(tree.squared_distance(source,obs,v[focus])[0].mean())*unit)
                for key,source,obs,tree,focus in checks}

    before = errors(p)
    seam_before = seam(p)
    support = np.maximum(shoulder(p),throat(p))*ext
    anchors = (support>.001) | np.any(q!=p,axis=1)
    dx,dy,dz = detail.T
    dense_weight = (ramp(dz,-.367,-.266)*(1-ramp(dz,-.105,-.081))
                    *(1-ramp(abs(dx),.202,.257))*ramp(dy,-.280,-.223)*(1-ramp(dy,-.015,.027)))
    dense_weight *= collar_head_authority(detail)
    ids = np.flatnonzero(dense_weight>.001)
    combined = ContactStepGuard(p,skin,weld=weld,movable=anchors,tolerance=tolerance)
    trials = []
    for gain in (1.,.85,.7,.55):
        native = combined(p,p+gain*(q-p))
        measured = errors(native)
        seam_after = seam(native)
        trial = dict(gain=gain,after_rms_mm=measured,seam_max_deg=float(seam_after.max()))
        trials.append(trial)
        if (any(measured[k]>=.985*before[k] for k in before)
                or np.any(seam_after>np.maximum(18.,seam_before+4.))):
            continue
        motion,_ = deformation(detail[ids],p[anchors],.3+.65*support[anchors],
                               native[anchors],.015,smoothness=1.38)
        dense = detail.copy()
        dense[ids] += motion*dense_weight[ids,None]
        dense,safety = guard_dense_patch(data,dense,region=(dz>-.37)&(dz<-.078)&(abs(dx)<.262))
        trial['dense_safety'] = safety
        if dense is not None:
            return native,dense,dict(accepted=True,before_rms_mm=before,**trial,
                                     before_seam_max_deg=float(seam_before.max()),
                                     under_jaw=throat_review,trials=trials)
    return p.copy(),detail.copy(),dict(accepted=False,before_rms_mm=before,trials=trials)
