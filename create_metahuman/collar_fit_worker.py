"""Run a two-source fit without importing Blender or blocking its UI."""
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np


def main(folder, mode):
    root = Path(__file__).resolve().parent
    package = ModuleType('create_metahuman')
    package.__path__ = [str(root)]
    sys.modules['create_metahuman'] = package
    from create_metahuman.collar_fit_core import audit_body, solve

    with np.load(folder / 'input.npz', allow_pickle=False) as archive:
        data = dict(archive)
    if mode == 'jaw_review':
        from create_metahuman.neck_polish import polish_jaw_pose
        points, result = polish_jaw_pose(data, data['points'][:int(data['split'])], data['posed'])
        result.update(mode=mode, preview_only=True)
        if result['accepted']:
            np.save(folder / 'points.npy', points, allow_pickle=False)
    elif mode == 'audit':
        result = {'accepted': False, 'mode': 'audit', 'body_before': audit_body(data, data['points'])}
    elif mode in ('profile', 'profile_throat'):
        from create_metahuman.source_profile_fit import fit_dual_reference_profiles
        points, result = fit_dual_reference_profiles(data, throat_only=mode == 'profile_throat')
        result['mode'] = mode
        if result['accepted']:
            np.save(folder / 'points.npy', points, allow_pickle=False)
    elif mode == 'profile_sides':
        from create_metahuman.source_profile_fit import fit_side_profile_planes
        points, result = fit_side_profile_planes(data)
        result['mode'] = mode
        if result['accepted']:
            np.save(folder / 'points.npy', points, allow_pickle=False)
    elif mode in ('neck_relief', 'neck_form', 'neck_anatomy', 'neck_transition', 'trapezius', 'collar_landmarks'):
        from create_metahuman.source_profile_fit import (
            fit_neck_anatomy, fit_neck_continuity, fit_trapezius_shape, restore_collar_landmarks, transfer_neck_scan_relief)
        if mode == 'collar_landmarks':
            points, dense, result = restore_collar_landmarks(data)
        elif mode == 'trapezius':
            points, dense, result = fit_trapezius_shape(data)
        elif mode == 'neck_transition':
            points, dense, result = fit_neck_continuity(data)
        elif mode == 'neck_anatomy':
            points, dense, result = fit_neck_anatomy(data)
        else:
            points, dense, result = transfer_neck_scan_relief(data, fit_form=mode == 'neck_form')
        result['mode'] = mode
        if result['accepted']:
            np.save(folder / 'points.npy', points, allow_pickle=False)
            np.save(folder / 'dense.npy', dense, allow_pickle=False)
    elif mode in ('jaw_contour', 'jaw_corners', 'jaw_surface'):
        from create_metahuman.neck_polish import finish_mandible_surface, fit_mandible_contour, polish_mandible_corners
        solve_jaw = {'jaw_contour': fit_mandible_contour, 'jaw_corners': polish_mandible_corners,
                     'jaw_surface': finish_mandible_surface}[mode]
        points, dense, result = solve_jaw(data)
        result['mode'] = mode
        if result['accepted']:
            np.save(folder / 'points.npy', points, allow_pickle=False)
            np.save(folder / 'dense.npy', dense, allow_pickle=False)
    else:
        progress = lambda row: print(json.dumps(row), flush=True)
        if mode in ('hands', 'feet'):
            from create_metahuman.extremity_pose_fit import solve as solve_extremity
            points, result = solve_extremity(data, part='hand' if mode == 'hands' else 'foot', progress=progress)
        elif mode == 'throat':
            from create_metahuman.collar_fit_core import refine_submental_profile
            split = int(data['split'])
            points, result = refine_submental_profile(
                data['points'], data['triangles'], data['source'], data['source_faces'], data['weld'],
                data['exterior'], split=split, head_seam=data['head_seam'], progress=progress,
                tolerance=float(np.linalg.norm(np.ptp(data['points'][:split], axis=0)) * 1e-6))
        elif mode == 'continuity':
            from create_metahuman.collar_fit_core import refine_collar_surface
            points, result = refine_collar_surface(data, progress=progress)
        elif mode == 'lateral':
            from create_metahuman.neck_polish import polish_lateral_neck
            points, result = polish_lateral_neck(data)
        elif mode == 'mandible':
            from create_metahuman.neck_polish import polish_mandible
            points, result = polish_mandible(data)
        else:
            points, result = solve(data, progress=progress)
        result['mode'] = mode
        result['body_before'] = audit_body(data, data['points'])
        if result['accepted']:
            result['body_after'] = audit_body(data, points)
            np.save(folder / 'points.npy', points, allow_pickle=False)
    (folder / 'report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2])
