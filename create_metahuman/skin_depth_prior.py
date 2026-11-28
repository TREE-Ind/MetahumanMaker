"""Local depth-conditioned color proposals projected through the fitted skin."""
from pathlib import Path
import json

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

from photo_color_core import raster
from texture_seams import samples as seam_samples


RESOLUTION = 512
PROMPTS = {
    'BRUISE': 'subtle mottled violet and reddish-brown bruise below the skin, diffuse fading edge',
    'SCAR': 'subtle healed skin scar following existing scar, fine skin pigment variation',
    'CUT': 'fine superficial linear costume makeup cut, small tapered shape and muted red pigment',
    'BLEMISH': 'sparse natural skin blemishes, subtle uneven pigment',
    'FRECKLE': 'small sparse brown freckles with organic irregular pigment',
    'GRAIN': 'fine irregular skin pore and pigment detail, matching the surrounding skin',
}


def unit(value):
    return value / max(float(np.linalg.norm(value)), 1.e-10)


def lookup(image, uv):
    h, w = image.shape[:2]
    x = np.clip(uv[:, 0] * w - .5, 0, w - 1)
    y = np.clip((1 - uv[:, 1]) * h - .5, 0, h - 1)
    return np.column_stack([map_coordinates(image[..., i], [y, x], order=1, mode='nearest')
                            for i in range(image.shape[2])])


def frame(mark, triangles, points, angle):
    anchor_points = points[triangles[mark.settings['faces']]]
    normals = np.cross(anchor_points[:, 1] - anchor_points[:, 0],
                       anchor_points[:, 2] - anchor_points[:, 0])
    front = unit(normals.sum(0))
    if np.linalg.norm(front) < .5:
        raise ValueError('Place the mark on skin with a consistent exterior direction')
    up = np.array([0., 0., 1.])
    if abs(front @ up) > .94:
        up = np.array([0., 1., 0.])
    horizontal = unit(np.cross(up, front))
    normal = np.cos(angle) * front + np.sin(angle) * horizontal
    right = unit(np.cross(up, normal))
    vertical = unit(np.cross(normal, right))
    span = max(mark.radius * 5., np.linalg.norm(np.ptp(mark.path, axis=0)) + mark.radius * 4.)
    return mark.path.mean(0), np.column_stack((right, -vertical, normal)), span


def render_view(mark, points, triangles, uv, image, angle):
    origin, orientation, span = frame(mark, triangles, points, angle)
    projected = (points - origin) @ orientation
    projected = projected[triangles]
    screen = projected[..., :2] / span + .5
    selected = ((screen.min(1) <= 1.) & (screen.max(1) >= 0.)).all(1)
    depth = np.full((RESOLUTION, RESOLUTION), -np.inf, dtype=np.float32)
    chart = np.zeros((*depth.shape, 2), dtype=np.float32)
    face = np.full(depth.shape, -1, dtype=np.int32)
    for face_index in np.flatnonzero(selected):
        cell = raster(screen[face_index], RESOLUTION, RESOLUTION)
        if cell is None:
            continue
        row, col, bary = cell
        z = bary @ projected[face_index, :, 2]
        front = z > depth[row, col]
        row, col, bary, z = row[front], col[front], bary[front], z[front]
        depth[row, col] = z
        chart[row, col] = bary @ uv[face_index]
        face[row, col] = face_index
    coverage = face >= 0
    if not coverage.any():
        raise ValueError('The fitted surface is outside the skin layer camera')
    # Fill background with a nearby color for inference context. The mask and
    # visible-surface checks prevent it entering any published UV texel.
    rgb = np.zeros((*depth.shape, 3), dtype=np.uint8)
    rgb[coverage] = lookup(image[..., :3], chart[coverage])
    missing = ~coverage
    if coverage.any() and missing.any():
        nearest = distance_transform_edt(missing, return_distances=False, return_indices=True)
        rgb[missing] = rgb[nearest[0][missing], nearest[1][missing]]
    near = np.zeros(depth.shape, dtype=np.uint8)
    mask = np.zeros(depth.shape, dtype=np.float32)
    lo, hi = np.percentile(depth[coverage], [4, 98])
    near[coverage] = np.rint((.10 + .90 * np.clip((depth[coverage] - lo) / max(hi - lo, 1.e-8), 0., 1.)) * 255)
    row, col = np.where(coverage)
    xy = np.column_stack((col, row))
    position = np.column_stack((((xy + .5) / RESOLUTION - .5) * span, depth[coverage]))
    xyz = position @ orientation.T + origin
    edge = mark.fields(xyz)[0]
    if mark.mask is not None:
        edge *= lookup(mark.mask[..., None], chart[coverage]).ravel() / 255.
    mask[coverage] = edge * mark.localized[face[coverage]]
    return dict(rgb=rgb, condition=near, mask=mask, depth=depth, origin=origin,
                orientation=orientation, span=span)


class DepthPrior:
    def __init__(self, settings):
        import torch
        from diffusers import (ControlNetModel, DDIMScheduler,
                               StableDiffusionControlNetInpaintPipeline)

        if not torch.cuda.is_available():
            raise ValueError('Depth inpainting requires a CUDA-enabled diffusion Python')
        control = ControlNetModel.from_pretrained(settings['control'], variant='fp16',
            torch_dtype=torch.float16, local_files_only=True, use_safetensors=True)
        self.pipe = StableDiffusionControlNetInpaintPipeline.from_pretrained(
            settings['base'], controlnet=control, variant='fp16', torch_dtype=torch.float16,
            local_files_only=True, use_safetensors=True, safety_checker=None, feature_extractor=None,
            requires_safety_checker=False)
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.enable_model_cpu_offload()
        self.pipe.enable_vae_slicing()
        self.pipe.set_progress_bar_config(disable=True)
        self.torch = torch

    def propose(self, view, mark, folder, view_number):
        rgb, depth, mask = (view[k] for k in ('rgb', 'condition', 'mask'))
        edit = mask > .08
        if np.count_nonzero(edit) < 24:
            return None
        folder.mkdir(parents=True, exist_ok=True)
        condition = Image.fromarray(depth).convert('RGB')
        source = Image.fromarray(rgb)
        selection = Image.fromarray(np.uint8(edit) * 255)
        for name, image in (('albedo', source), ('depth', condition), ('mask', selection)):
            image.save(folder / f'{name}.png')
        brief = mark.settings['brief'].strip() or PROMPTS[mark.kind]
        prefix = ('texture of the same human skin, game character material, flat albedo color, '
                  'neutral diffuse illumination, natural skin detail, localized ')
        print(f'Generating depth-conditioned draft {folder.name}', flush=True)
        result = self.pipe(prompt=prefix + brief,
            negative_prompt=('lighting gradient, reflection, harsh shadow, makeup paint, text, '
                             'eyeball, mouth, extra features, geometry change, plastic texture'),
            image=source, mask_image=selection, control_image=condition,
            strength=.53 + .16 * mark.settings['invention'], controlnet_conditioning_scale=.82,
            width=RESOLUTION, height=RESOLUTION, num_inference_steps=20, guidance_scale=6.,
            generator=self.torch.Generator(device='cpu').manual_seed(mark.settings['seed'] + view_number),
        ).images[0]
        result.save(folder / 'proposal.png')
        raw = np.asarray(result, dtype=np.float32) - rgb
        # Softly contract the binary model mask to eliminate boundary bleed.
        # Limit large-area pigment changes and allow finer variation.
        safe = gaussian_filter(edit.astype(np.float32), 1.4) * (edit & (mask > .10))
        light = gaussian_filter(raw, (11, 11, 0))
        signal = np.clip(light, -19., 19.) + np.clip(raw - light, -22., 22.)
        view['residual'] = signal * safe[..., None]
        return view


def sample_view(view, xyz):
    projection = (xyz - view['origin']) @ view['orientation']
    xy = (projection[:, :2] / view['span'] + .5) * RESOLUTION - .5
    x, y = xy.T
    w = (x >= 0) & (x < RESOLUTION - 1) & (y >= 0) & (y < RESOLUTION - 1)
    nearest = np.rint(np.clip(xy, 0, RESOLUTION - 1)).astype(int)
    depth = view['depth'][nearest[:, 1], nearest[:, 0]]
    agreement = np.clip(1. - np.abs(depth - projection[:, 2]) / (view['span'] * .008), 0., 1.)
    agreement[~w] = 0.
    visible = agreement > 0.
    change = np.zeros((len(xyz), 3), dtype=np.float32)
    if visible.any():
        res = view['residual']
        change[visible] = np.column_stack([map_coordinates(res[..., c], [y[visible], x[visible]],
            order=1, mode='nearest') for c in range(3)])
    return change, agreement


def seam_color(image, pairs):
    xy = pairs.reshape(-1, 2)
    rgb = np.column_stack([map_coordinates(image[..., i], [xy[:, 1], xy[:, 0]],
        order=1, mode='nearest', output=np.float32) for i in range(3)])
    return rgb.reshape(-1, 2, 3)


def enhance(image, mark, prior, points, triangles, uv, folder, seams):
    """Fuse visible model residuals and retain all texels outside the layer."""
    views = []
    for index, angle in enumerate((0., .44)):
        view = render_view(mark, points, triangles, uv, image, angle)
        result = prior.propose(view, mark, folder / f'view-{index + 1}', index)
        if result is not None:
            views.append(result)
    if not views:
        raise ValueError('The skin layer has too little visible coverage for a depth proposal')
    h, w = image.shape[:2]
    pairs = seam_samples(*seams, (w, h))
    before = seam_color(image, pairs)
    world_tri = points[triangles]
    low = mark.path.min(0) - mark.radius * 1.4
    high = mark.path.max(0) + mark.radius * 1.4
    candidates = mark.localized & (world_tri.min(1) <= high).all(1) & (world_tri.max(1) >= low).all(1)
    changed = 0
    peak = 0.
    for index in np.flatnonzero(candidates):
        cell = raster(uv[index], w, h)
        if cell is None:
            continue
        row, col, bary = cell
        row = h - 1 - row
        xyz = bary @ world_tri[index]
        strength = mark.fields(xyz)[0] * mark.settings['strength'] * mark.settings['invention']
        if mark.mask is not None:
            weights = lookup(mark.mask[..., None], bary @ uv[index]).ravel() / 255.
            strength *= weights
        sums = np.zeros((len(row), 3), np.float32)
        counts = np.zeros(len(row), np.float32)
        for view in views:
            delta, agreement = sample_view(view, xyz)
            sums += delta * agreement[:, None]
            counts += agreement
        change = sums / np.maximum(counts, .4)[:, None] * strength[:, None]
        old = image[row, col, :3]
        new = np.uint8(np.clip(np.rint(old + change), 0, 255))
        changed += int(np.count_nonzero(np.any(new != old, axis=1)))
        peak = max(peak, float(np.abs(change).max(initial=0)))
        image[row, col, :3] = new
    after = seam_color(image, pairs)
    difference = after - before
    introduced = np.abs(difference[:, 0] - difference[:, 1]).mean(1)
    edited = np.any(np.abs(difference) > .5, axis=(1, 2))
    maximum = float(introduced[edited].max(initial=0.))
    p95 = float(np.percentile(introduced[edited], 95)) if edited.any() else 0.
    if maximum > 10. or p95 > 4.:
        raise ValueError('The depth proposal introduced a UV seam. Reduce invention or refine the layer mask.')
    receipt = {'method': 'DEPTH_CONTROLNET_INPAINT', 'views': len(views),
               'texels': changed, 'max_channel_delta': peak, 'maps': ['ALBEDO']}
    receipt['seam_probe'] = dict(pairs=len(pairs), affected=int(edited.sum()), max_code_value=maximum,
                                p95_code_value=p95)
    (folder / 'receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    return receipt
