"""Estimate local posed arm corrections in centimeters from paired LOD0 samples."""

import numpy as np


def fit_surface(reference, posed, *, maximum_cm=.85, section_halfwidth_cm=2.2):
    """Recover transverse volume while preserving section centers and limb length.

    Reference and posed must be vertex-corresponding arrays. The upright neutral
    mesh identifies the arm regions; the posed mesh supplies their moving frames.
    This returns a posed-space sculpt for review, suitable as input to inverse
    skinning, rather than a rest-space morph or a runtime driver.
    """
    reference, posed = (np.asarray(points, dtype=float) for points in (reference, posed))
    if (reference.shape != posed.shape or reference.ndim != 2 or reference.shape[1] != 3
            or not np.isfinite(reference).all() or not np.isfinite(posed).all()):
        raise ValueError('Supply matched finite neutral and posed vertex samples')
    if not 0 < maximum_cm <= 2 or not 1 <= section_halfwidth_cm <= 4:
        raise ValueError('Choose bounded arm compensation in centimeters')

    output = posed.copy()
    report = {}
    heights = np.arange(91., 121.01, 1.)
    z = reference[:, 2]
    for sign, name in ((1, 'left'), (-1, 'right')):
        on_arm = sign * reference[:, 0] > 28.
        ids = np.flatnonzero(on_arm & (z > 91.) & (z < 121.))
        sections = []
        for height in heights:
            members = on_arm & (abs(z - height) < section_halfwidth_cm)
            if members.sum() < 30:
                raise ValueError(f'The {name} arm is missing a section at {height:g} cm')
            p, q = reference[members], posed[members]
            w = (1 - (abs(z[members] - height) / section_halfwidth_cm)**2)**2
            center = np.average(q, axis=0, weights=w)
            centered = p - np.average(p, axis=0, weights=w)
            linear = np.linalg.lstsq(centered * w[:, None]**.5, (q-center)*w[:, None]**.5, rcond=None)[0]
            # Use the neutral arm slope along Z to infer the local posed axis.
            slope = np.linalg.lstsq(centered[:, 2:3] * w[:, None]**.5, centered * w[:, None]**.5, rcond=None)[0][0]
            axis = slope @ linear
            axis_length = np.linalg.norm(axis)
            if axis_length < 1e-8:
                raise ValueError(f'The posed {name} arm section is degenerate at {height:g} cm')
            axis /= axis_length
            _, _, basis = np.linalg.svd(axis[None, :], full_matrices=True)
            plane = basis[1:].T
            # Compare the transverse singular values against the rotational
            # part of the fitted deformation. Correct compression only.
            neutral_axis = slope / np.linalg.norm(slope)
            _, _, neutral_basis = np.linalg.svd(neutral_axis[None, :], full_matrices=True)
            projected = neutral_basis[1:] @ linear @ plane
            _, stretch, frame = np.linalg.svd(projected)
            gain = np.clip(1 / np.maximum(stretch, .65) - 1, 0, .45)
            correction = plane @ frame.T @ np.diag(gain) @ frame @ plane.T
            sections.append((center, correction))
        centers, fields = (np.stack(items) for items in zip(*sections))
        for _ in range(3):
            fields[1:-1] = .25*fields[:-2]+.50*fields[1:-1]+.25*fields[2:]
        index = np.clip(np.searchsorted(heights, z[ids], side='right')-1, 0, len(heights)-2)
        alpha = z[ids]-heights[index]
        def blend(values):
            shape = (-1,) + (1,) * (values.ndim-1)
            a = alpha.reshape(shape)
            return values[index]*(1-a)+values[index+1]*a
        delta = np.einsum('ni,nij->nj', posed[ids]-blend(centers), blend(fields))
        weight = np.minimum(np.clip((z[ids]-91.)/3.5,0,1), np.clip((121.-z[ids])/4.,0,1))
        weight *= np.clip((sign*reference[ids,0]-28.)/3.,0,1)
        weight = weight*weight*(3-2*weight)
        delta *= weight[:, None]
        length = np.linalg.norm(delta,axis=1)
        delta *= np.minimum(1,maximum_cm/np.maximum(length,1e-12))[:,None]
        output[ids] += delta
        report[name] = dict(vertices=len(ids), maximum_cm=float(np.linalg.norm(delta,axis=1).max()))
    return output, report
