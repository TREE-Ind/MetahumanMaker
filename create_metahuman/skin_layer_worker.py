"""Bake editable skin marks in the character's neutral surface coordinates."""
from pathlib import Path
import hashlib
import json
import shutil
import sys
import traceback

import numpy as np
from PIL import Image
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra

from photo_color_core import raster
from surface_maps import reorient_normals


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def smooth(value):
    t = np.clip(value, 0, 1)
    return t * t * (3 - 2 * t)


class Mark:
    def __init__(self, settings, triangles, points, graph, weld, components):
        self.settings = settings
        self.path = np.einsum('ni,nij->nj', settings['weights'], points[triangles[settings['faces']]])
        self.kind = settings['kind']
        self.radius = settings['radius']
        source = np.random.default_rng(settings['seed'])
        self.phase = source.uniform(-np.pi, np.pi, 6)
        self.directions = source.normal(size=(3, 6))
        self.directions /= np.maximum(np.linalg.norm(self.directions, axis=0), 1.e-8)
        self.directions *= np.array([3., 5., 11., 19., 41., 87.]) / self.radius
        self.mask = self.image(settings.get('mask'), 'L')
        self.guide = self.image(settings.get('guide'), 'RGB')
        anchors = weld[triangles[settings['faces']]].ravel()
        if len(np.unique(components[anchors])) != 1:
            raise ValueError('Place all stroke points on the same connected skin surface')
        lengths = dijkstra(graph, indices=np.unique(anchors), min_only=True, limit=self.radius * 3.)
        self.localized = np.isfinite(lengths[weld[triangles]]).any(1)

    @staticmethod
    def image(record, mode):
        if record is None:
            return None
        file = Path(record['file'])
        if digest(file) != record['sha256']:
            raise ValueError('A skin layer image changed during the bake')
        with Image.open(file) as image:
            if max(image.size) > 8192:
                raise ValueError('Skin layer inputs support up to 8K')
            return np.array(image.convert(mode))

    def distance(self, points):
        relative = points - self.path[0]
        if len(self.path) == 1:
            return np.linalg.norm(relative, axis=1) / self.radius, np.full(len(points), .5)
        distance = np.full(len(points), np.inf)
        fraction = np.zeros(len(points))
        for index, (start, end) in enumerate(zip(self.path, self.path[1:])):
            direction = end - start
            p = points - start
            t = np.clip(p @ direction / max(float(direction @ direction), 1.e-12), 0, 1)
            d = np.linalg.norm(p - t[:, None] * direction, axis=1) / self.radius
            use = d < distance
            distance[use] = d[use]
            fraction[use] = (index + t[use]) / (len(self.path) - 1)
        return distance, fraction

    def fields(self, points):
        d, t = self.distance(points)
        strength = self.settings['strength']
        invention = self.settings['invention']
        noise = np.sin((points - self.path[0]) @ self.directions + self.phase)
        d = np.maximum(d + invention * (.13 * noise[:, 0] + .08 * noise[:, 1]), 0)
        edge = 1 - smooth((d - .52) / .48)
        if self.kind in {'BRUISE', 'SCAR', 'CUT'}:
            taper = .50 + .50 * np.sin(np.pi * t)
            broad = edge * taper
            core = broad * (1 - smooth(d / (.75 if self.kind == 'BRUISE' else .48)))
            if self.kind == 'BRUISE':
                color = broad * (.68 + .19 * noise[:, 2] * invention)
                height = core * .00010
                rough = broad * .012
            else:
                color = .36 * broad + .64 * core
                height = (core * .00030 if self.kind == 'SCAR'
                          else (.28 * broad - .88 * core) * .00030)
                rough = (broad * .034 if self.kind == 'SCAR' else -core * .11)
        else:
            grain = noise[:, 3:6].mean(1)
            if self.kind == 'GRAIN':
                color = edge * grain * .30
                height = edge * grain * .000022
                rough = edge * grain * .043
            else:
                color = edge * smooth((grain - .35) * 3.5)
                height = color * .00010 if self.kind == 'BLEMISH' else color * 0.
                rough = color * .045 if self.kind == 'BLEMISH' else color * 0.
        # Invention governs how much new appearance can be introduced. The
        # restore preset keeps the existing mark visible at low budgets.
        amount = strength * invention
        if self.settings['operation'] == 'ENHANCE':
            color *= .42
        return edge, color * amount, height * amount, rough * amount


def sample(image, row, col, size):
    h, w = size
    y = np.minimum(((row + .5) / h * image.shape[0]).astype(int), image.shape[0] - 1)
    x = np.minimum(((col + .5) / w * image.shape[1]).astype(int), image.shape[1] - 1)
    return image[y, x].astype(np.float32) / 255


def apply_mark(image, kind, mark, points, tris, uv):
    size = image.shape[:2]
    polygon_points = points[tris]
    allowed = mark.localized.copy()
    low = mark.path.min(0) - mark.radius * 1.4
    high = mark.path.max(0) + mark.radius * 1.4
    allowed &= (polygon_points.min(1) <= high).all(1) & (polygon_points.max(1) >= low).all(1)
    touched = 0
    for index in np.flatnonzero(allowed):
        coords = uv[index]
        region = raster(coords, size[1], size[0])
        if region is None:
            continue
        rows, cols, bary = region
        rows = size[0] - 1 - rows
        world = bary @ polygon_points[index]
        _, color, height, rough = mark.fields(world)
        mask = 1. if mark.mask is None else sample(mark.mask, rows, cols, size)
        old = image[rows, cols]
        values = old.astype(np.float32) / 255
        if kind == 'ALBEDO':
            tint = np.asarray(mark.settings['tint'], dtype=np.float32)
            base = values[:, :3]
            if mark.kind == 'GRAIN':
                base += color[:, None] * mask_column(mask) * .10
            elif mark.settings['operation'] == 'ENHANCE':
                guide = sample(mark.guide, rows, cols, size) if mark.guide is not None else base * tint
                base += np.clip(guide - base, -.25, .25) * color[:, None] * mask_column(mask)
            else:
                guide = sample(mark.guide, rows, cols, size) if mark.guide is not None else base * tint
                base += (guide - base) * color[:, None] * mask_column(mask)
        elif kind == 'ROUGHNESS':
            values[:, 0] += rough * mask
        elif kind == 'CAVITY':
            sign = -np.clip(height / .00030, -.25, .25)
            values[:, 0] += sign * mask
        elif kind == 'NORMAL' and np.any(height):
            # Different atlas islands evaluate the same Mark in physical
            # coordinates. Measure the local UV tangents per triangle.
            duv = coords[1:] - coords[0]
            if abs(np.linalg.det(duv)) < 1.e-12:
                continue
            tangents = np.linalg.solve(duv, polygon_points[index, 1:] - polygon_points[index, :1])
            tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1.e-8)
            step = min(mark.radius / 30., .000035)
            vectors = []
            for tangent in tangents:
                a = mark.fields(world + tangent * step)[2]
                b = mark.fields(world - tangent * step)[2]
                vectors.append(np.clip((a-b) / (2*step) * mask, -.45, .45))
            detail = np.column_stack((-vectors[0], vectors[1], np.ones(len(rows))))
            detail /= np.linalg.norm(detail, axis=1, keepdims=True)
            changed = np.any(np.column_stack(vectors) != 0, axis=1)
            if changed.any():
                values[changed, :3] = reorient_normals(np.ascontiguousarray(values[changed, :3]),
                    np.ascontiguousarray(detail[changed] * .5 + .5, dtype=np.float32))
        new = np.rint(np.clip(values, 0, 1) * 255).astype(np.uint8)
        touched += int(np.count_nonzero(np.any(old != new, axis=1)))
        image[rows, cols] = new
    return touched


def mask_column(mask):
    return np.asarray(mask)[..., None]


def load_map(path):
    with Image.open(path) as image:
        if max(image.size) > 8192 or image.mode not in {'RGB', 'RGBA', 'L'}:
            raise ValueError('Skin layers require PNG maps through 8K with RGB, RGBA or scalar channels')
        return np.array(image.convert('RGBA' if image.mode == 'RGBA' else 'RGB')), image.mode


def save_map(values, mode, path):
    Image.fromarray(values if mode != 'L' else values[..., 0]).save(path, compress_level=4)


def expression_maps(request, output, files):
    """Rebase full expression maps while retaining their signed contributions."""
    from native_animated_worker import run as encode
    inputs = request['maps']
    pairs = {'CM': 'ALBEDO', 'WM': 'NORMAL'}
    for prefix, kind in pairs.items():
        for code in (prefix + '1', prefix + '2', prefix + '3'):
            if code not in inputs or kind not in files:
                continue
            record = inputs[code]
            existing = record['file']
            with Image.open(existing) as image:
                size = image.size
                full = np.array(image.convert('RGB'))
            def neutral(path):
                with Image.open(path) as image:
                    return np.array(image.convert('RGB').resize(size, Image.Resampling.BILINEAR))
            old = neutral(inputs.get('WRINKLE_BASE', inputs[kind])['file'] if prefix == 'WM' else inputs[kind]['file'])
            new = neutral(output / files[kind]['name'])
            result = full.copy()
            mask = np.any(old != new, axis=2)
            if prefix == 'CM':
                change = new[mask].astype(np.int16) - old[mask]
                result[mask] = np.clip(full[mask].astype(np.int16) + change, 0, 255)
            else:
                # Full normals carry the old expression residual onto the
                # new base in unit-vector space before native delta encoding.
                def direction(values):
                    v = values[mask].astype(np.float32) * (2 / 255) - 1
                    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1.e-8)
                vectors = direction(new) + direction(full) - direction(old)
                vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1.e-8)
                result[mask] = np.rint(np.clip(vectors * .5 + .5, 0, 1) * 255).astype(np.uint8)
            name = record['name']
            save_map(result, 'RGB', output / name)
            files[code] = {'name': name, 'sha256': digest(output / name), 'size': list(size)}
    rows = []
    for code, result in files.items():
        if code[:2] in pairs:
            base = files[pairs[code[:2]]]
            rows.append(dict(kind=code, source=str(output / result['name']), sha256=result['sha256'],
                             base=str(output / base['name']), base_sha256=base['sha256']))
    return encode(dict(items=rows, output=str(output / 'NativeDelta')))['maps'] if rows else {}


def bake(request):
    folder = Path(request['folder'])
    with np.load(folder / 'surface.npz') as data:
        points, tri, uv = (data[key] for key in ('points', 'triangles', 'uv'))
    maps = request['maps']
    for item in maps.values():
        if digest(item['file']) != item['sha256']:
            raise ValueError('The accepted skin-layer base changed')
    # Split UV vertices share physical graph edges at an atlas seam.
    precision = max(float(np.linalg.norm(np.ptp(points, axis=0))) * 1.e-7, 1.e-9)
    _, representatives, weld = np.unique(np.rint(points / precision).astype(np.int64), axis=0,
                                          return_index=True, return_inverse=True)
    canonical = weld[tri]
    edges = np.unique(np.sort(np.vstack((canonical[:, [0, 1]], canonical[:, [1, 2]], canonical[:, [2, 0]])), axis=1), axis=0)
    a, b = edges[edges[:, 0] != edges[:, 1]].T
    distance = np.linalg.norm(points[representatives[a]] - points[representatives[b]], axis=1)
    count = len(representatives)
    graph = sparse.coo_matrix((np.r_[distance, distance], (np.r_[a, b], np.r_[b, a])), shape=(count, count)).tocsr()
    _, components = connected_components(graph, directed=False)
    layers = [Mark(mark, tri, points, graph, weld, components)
              for mark in request['layers'] if mark['strength'] and mark['invention']]
    output = folder / 'Maps'
    output.mkdir()
    files = {}
    learned = []
    prior = None
    seams = None
    for kind in ('ALBEDO', 'NORMAL', 'CAVITY', 'ROUGHNESS'):
        if kind not in maps:
            continue
        entry = maps[kind]
        rgb, mode = load_map(entry['file'])
        touched = []
        for index, layer in enumerate(layers):
            touched.append(apply_mark(rgb, kind, layer, points, tri, uv))
            if kind == 'ALBEDO' and layer.settings.get('generator') == 'DEPTH':
                from skin_depth_prior import DepthPrior, enhance
                if prior is None:
                    from skin_uv import native_layout
                    layout = native_layout(points[representatives], canonical.ravel(), uv.reshape(-1, 2),
                                           np.arange(canonical.size).reshape(-1, 3))
                    seams = (layout['seam_edges'], layout['seam_centers'])
                    prior = DepthPrior(request['depth'])
                evidence = enhance(rgb, layer, prior, points, tri, uv, folder/f'Depth-{index + 1:02d}', seams)
                touched[-1] += evidence['texels']
                learned.append(dict(layer=layer.settings['label'], **evidence))
        name = entry['name']
        if any(touched):
            save_map(rgb, mode, output / name)
        else:
            shutil.copyfile(entry['file'], output / name)
        files[kind] = {'name': name, 'sha256': digest(output / name), 'texels_per_layer': touched,
                       'size': [rgb.shape[1], rgb.shape[0]]}
    native = expression_maps(request, output, files)
    return dict(status='complete', files=files, native=native, depth=learned,
                engine='DEPTH_CONTROLNET_INPAINT' if learned else 'SURFACE_PROCEDURAL')


if __name__ == '__main__':
    path = Path(sys.argv[1])
    try:
        result = bake(json.loads(path.read_text(encoding='utf-8')))
    except Exception:
        result = dict(status='failed', error=traceback.format_exc())
    (path.parent / 'receipt.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    sys.exit(result['status'] != 'complete')
