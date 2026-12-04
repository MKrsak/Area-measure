#!/usr/bin/env python3
"""Synthetic test photos with exactly known object area.

A pinhole "phone camera" looks down at a table. Every flat layer (table,
ruler top, object top) is a texture in millimetres that is mapped into the
photo with the exact homography of its height, so the effect of each error
source can be switched on alone: camera tilt, object thickness (the ruler
lies lower than the measured surface), shadows, blur, noise, JPEG.

Usage: python3 bench/synth.py [out_dir]   → <name>.jpg + cases-synth.json
"""
import json, math, os, sys
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
T = 16          # texture resolution, px per mm
SS = 2          # supersampling of the rendered photo


def font(px):
    try:
        return ImageFont.truetype(FONT, max(6, int(px)))
    except OSError:
        return ImageFont.load_default()


# ---------------------------------------------------------------- camera
class Camera:
    """Camera above (cx, cy) at height D (mm), pitch/roll in degrees.
    World: X right, Y down (as seen from above), Z up."""

    def __init__(self, W, H, fov_deg, zoom, D, cx, cy, pitch=0, roll=0):
        self.W, self.H = W, H
        self.f = (max(W, H) / 2) / math.tan(math.radians(fov_deg) / 2) * zoom
        self.C = np.array([cx, cy, D], float)
        a, b = math.radians(pitch), math.radians(roll)
        Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
        Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
        self.R = Rx @ Ry @ np.diag([1, 1, -1])     # world → camera (z forward = down)
        # aim: move the camera so that its optical axis still hits (cx, cy) on the table
        axis = self.R.T @ np.array([0, 0, 1.0])
        self.C = np.array([cx, cy, 0.0]) - axis * D

    def project(self, P):
        P = np.atleast_2d(np.asarray(P, float))
        if P.shape[1] == 2:
            P = np.hstack([P, np.zeros((len(P), 1))])
        c = (self.R @ (P - self.C).T).T
        return np.stack([self.f * c[:, 0] / c[:, 2] + self.W / 2,
                         self.f * c[:, 1] / c[:, 2] + self.H / 2], 1)

    def scale_at(self, X, Y, Z, d):
        """photo px per mm along direction d at a world point"""
        d = np.array(d, float) / np.hypot(*d)
        p = self.project([[X - d[0] * 0.5, Y - d[1] * 0.5, Z], [X + d[0] * 0.5, Y + d[1] * 0.5, Z]])
        return float(np.hypot(*(p[1] - p[0])))


# ---------------------------------------------------------------- compositing
def warp_layer(img, rgba, x0, y0, z, cam, scale):
    """composite texture rgba (covers world x0.., y0.. at T px/mm, height z) into img"""
    h, w = rgba.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    world = [[x0, y0, z], [x0 + w / T, y0, z], [x0 + w / T, y0 + h / T, z], [x0, y0 + h / T, z]]
    dst = np.float32(cam.project(world) * scale)
    M = cv2.getPerspectiveTransform(src, dst)
    H, W = img.shape[:2]
    warped = cv2.warpPerspective(rgba, M, (W, H), flags=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    a = warped[:, :, 3:4].astype(np.float32) / 255
    img[:] = img * (1 - a) + warped[:, :, :3].astype(np.float32) * a


def fill_poly(img, pts, color, scale, alpha=1.0):
    pts = np.round(np.asarray(pts) * scale * 16).astype(np.int32)
    layer = img.copy()
    cv2.fillPoly(layer, [pts], color, lineType=cv2.LINE_AA, shift=4)
    img[:] = img * (1 - alpha) + layer * alpha


# ---------------------------------------------------------------- textures
rng = np.random.default_rng(1)


def smooth_noise(h, w, cell, rng):
    small = rng.random((max(2, h // cell + 2), max(2, w // cell + 2))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)[:h, :w]


def table_texture(kind, wmm, hmm, rng):
    t = 4                                   # table needs less detail: 4 px/mm
    h, w = int(hmm * t), int(wmm * t)
    if kind == 'cloth':                     # light tablecloth with low-contrast embossed motifs
        base = np.array([222, 214, 196], np.float32)
        img = np.ones((h, w, 3), np.float32) * base
        yy, xx = np.mgrid[0:h, 0:w] / t
        motif = (np.sin(xx * 2 * np.pi / 40) * np.sin(yy * 2 * np.pi / 40) > 0.6) * 1.0
        motif += 0.6 * ((np.abs(((xx + yy) % 25) - 12.5) < 1.2) * 1.0)
        img += (motif[..., None] * 10 - 5) + (smooth_noise(h, w, 8, rng)[..., None] - 0.5) * 12
        img += (rng.random((h, w, 1)) - 0.5) * 10
    elif kind == 'wood':
        yy, xx = np.mgrid[0:h, 0:w] / t
        g = np.sin(yy * 0.35 + 3 * smooth_noise(h, w, 120, rng)) * 0.5 + 0.5
        img = np.stack([150 + 40 * g, 100 + 30 * g, 60 + 20 * g], -1).astype(np.float32)
        img += (rng.random((h, w, 1)) - 0.5) * 12
    elif kind == 'carpet':                  # beige carpet with dark curly marks
        img = np.ones((h, w, 3), np.float32) * np.array([196, 170, 128], np.float32)
        img += (rng.random((h, w, 1)) - 0.5) * 40
        im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(im)
        for _ in range(int(wmm * hmm / 1200)):
            x, y, a = rng.random() * w, rng.random() * h, rng.random() * 6.3
            L = (10 + rng.random() * 15) * t
            d.line([(x, y), (x + L * math.cos(a), y + L * math.sin(a))], fill=(110, 85, 60), width=int(1.2 * t))
        img = np.asarray(im).astype(np.float32)
    else:                                   # 'paper': plain white sheet / desk
        img = np.ones((h, w, 3), np.float32) * np.array([236, 236, 232], np.float32)
        img += (rng.random((h, w, 1)) - 0.5) * 6
    return np.clip(img, 0, 255), t


def ruler_texture(style, length_mm, rng):
    """ruler seen from above, 0 mark 6 mm from the left end; returns RGBA at T px/mm"""
    width = {'tape': 19, 'steel': 18}.get(style, 30)
    total = length_mm + 12
    w, h = int(total * T), int(width * T)
    body = {'wood': (226, 200, 120), 'white': (245, 245, 240), 'tape': (245, 205, 40), 'steel': (180, 182, 186)}[style]
    im = Image.new('RGBA', (w, h), body + (255,))
    d = ImageDraw.Draw(im)
    tick_w = 0.18 if style != 'steel' else 0.14
    f = font(4.2 * T if style != 'tape' else 5 * T)
    for i in range(0, length_mm + 1):
        x = (6 + i) * T
        L = 6.5 if i % 10 == 0 else 4.5 if i % 5 == 0 else 3
        if style == 'tape':
            L = 5 if i % 10 == 0 else 3.5 if i % 5 == 0 else 2.5
        col = (20, 20, 20) if not (style == 'tape' and i % 10 == 0) else (200, 20, 20)
        d.rectangle([x - tick_w * T / 2, 0, x + tick_w * T / 2, L * T], fill=col + (255,))
        if i % 10 == 0 and 0 < i < length_mm:
            d.text((x, (L + 1) * T), str(i // 10), font=f, fill=col + (255,), anchor='mt')
    arr = np.asarray(im).astype(np.float32)
    arr[:, :, :3] += (rng.random((h, w, 1)) - 0.5) * 8
    arr[:, :, 3] = 255
    return np.clip(arr, 0, 255).astype(np.uint8)


def object_shape(kind, size):
    """outline polygon in mm (centred at 0,0) and its exact area in mm²"""
    a, b = size
    if kind == 'rect':
        p = np.array([[-a / 2, -b / 2], [a / 2, -b / 2], [a / 2, b / 2], [-a / 2, b / 2]])
        return p, a * b
    if kind == 'ellipse':
        t = np.linspace(0, 2 * np.pi, 720, endpoint=False)
        p = np.stack([a / 2 * np.cos(t), b / 2 * np.sin(t)], 1)
    else:                                   # 'leaf': pointed tip, rounded base, small petiole notch
        t = np.linspace(0, 2 * np.pi, 720, endpoint=False)
        r = 1 - 0.18 * np.cos(t) ** 2
        x = a / 2 * np.cos(t)
        y = b / 2 * np.sin(t) * r * (1 - 0.35 * (np.cos(t) + 1) / 2) ** 0.8
        y *= 1 + 0.04 * np.sin(9 * t)
        p = np.stack([x, y], 1)
    x, y = p[:, 0], p[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))  # exact for the polygon used
    return p, area


def object_texture(kind, poly, print_kind, rng):
    """RGBA texture of the object's top face; poly in mm (centred)"""
    x0, y0 = poly.min(0) - 1
    x1, y1 = poly.max(0) + 1
    w, h = int((x1 - x0) * T), int((y1 - y0) * T)
    if print_kind == 'photo':               # book cover: colourful picture + dark title band
        img = np.zeros((h, w, 3), np.float32)
        for c, (lo, hi) in enumerate([(20, 200), (50, 170), (90, 230)]):
            img[:, :, c] = lo + (hi - lo) * (0.6 * smooth_noise(h, w, 30 * T, rng) + 0.4 * smooth_noise(h, w, 6 * T, rng))
        img[int(h * 0.78):, :, :] = (30, 38, 48)
        im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
        ImageDraw.Draw(im).text((w * 0.3, h * 0.82), 'MOUNTAINS', font=font(h * 0.07), fill=(235, 235, 235))
        img = np.asarray(im).astype(np.float32)
    elif print_kind == 'pink':              # sweets box: pink with flowers
        img = np.ones((h, w, 3), np.float32) * np.array([238, 170, 185], np.float32)
        im = Image.fromarray(img.astype(np.uint8)); d = ImageDraw.Draw(im)
        for _ in range(60):
            cx, cy, r = rng.random() * w, rng.random() * h, (2 + rng.random() * 6) * T
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(250, 235, 240) if rng.random() < .6 else (150, 60, 90))
        img = np.asarray(im).astype(np.float32)
    elif print_kind == 'leaf':
        img = np.ones((h, w, 3), np.float32) * np.array([70, 125, 45], np.float32)
        img += (smooth_noise(h, w, 10 * T, rng)[..., None] - 0.5) * 30
        im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
        cy = (0 - y0) * T
        d.line([(0, cy), (w, cy)], fill=(140, 180, 90), width=int(0.8 * T))
        for k in range(1, 8):
            x = w * k / 8
            d.line([(x, cy), (x + w * 0.08, cy - h * 0.35)], fill=(120, 165, 80), width=int(0.4 * T))
            d.line([(x, cy), (x + w * 0.08, cy + h * 0.35)], fill=(120, 165, 80), width=int(0.4 * T))
        img = np.asarray(im).astype(np.float32)
    elif print_kind == 'beige':             # low contrast: beige card on a beige cloth
        img = np.ones((h, w, 3), np.float32) * np.array([232, 220, 196], np.float32)
        img += (smooth_noise(h, w, 20 * T, rng)[..., None] - 0.5) * 6
    else:                                   # 'white' sheet of paper
        img = np.ones((h, w, 3), np.float32) * np.array([248, 248, 246], np.float32)
    mask = Image.new('L', (w, h), 0)
    ImageDraw.Draw(mask).polygon([((x - x0) * T, (y - y0) * T) for x, y in poly], fill=255)
    rgba = np.dstack([np.clip(img, 0, 255), np.asarray(mask, np.float32)]).astype(np.uint8)
    return rgba, x0, y0


# ---------------------------------------------------------------- scene
def render(sc, out_dir):
    r = np.random.default_rng(sc.get('seed', 7))
    W, H = sc.get('res', (3024, 4032))
    cam = Camera(W, H, 69, sc.get('zoom', 2), sc.get('D', 560), 0, 0, sc.get('pitch', 0), sc.get('roll', 0))
    s = SS
    img = np.zeros((H * s, W * s, 3), np.float32)
    # table: wide enough to fill the view
    tw, th = sc.get('table_mm', (420, 520))
    tex, t = table_texture(sc.get('table', 'cloth'), tw, th, r)
    # baked shadow of a thick object (light from upper left)
    obj_kind, size, h_obj = sc['obj'], sc['size'], sc.get('height', 0.3)
    poly, area = object_shape(obj_kind, size)
    ang = math.radians(sc.get('obj_angle', 0))
    rot = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    ox, oy = sc.get('obj_pos', (0, -20))
    world_poly = poly @ rot.T + [ox, oy]
    if sc.get('shadow', 0) and h_obj > 1:
        sh = np.zeros(tex.shape[:2], np.float32)
        off = np.array([0.5, 0.35]) * h_obj * sc['shadow']
        pts = ((world_poly + off + [tw / 2, th / 2]) * t).astype(np.int32)
        cv2.fillPoly(sh, [pts], 1.0)
        sh = cv2.GaussianBlur(sh, (0, 0), h_obj * 0.25 * t + 1)
        tex *= (1 - 0.45 * sh)[..., None]
    rgba = np.dstack([tex, np.full(tex.shape[:2], 255, np.float32)]).astype(np.uint8)
    # table texture is at t px/mm: build its homography directly
    src = np.float32([[0, 0], [rgba.shape[1], 0], [rgba.shape[1], rgba.shape[0]], [0, rgba.shape[0]]])
    world = [[-tw / 2, -th / 2, 0], [tw / 2, -th / 2, 0], [tw / 2, th / 2, 0], [-tw / 2, th / 2, 0]]
    M = cv2.getPerspectiveTransform(src, np.float32(cam.project(world) * s))
    img[:] = cv2.warpPerspective(rgba, M, (W * s, H * s), flags=cv2.INTER_LINEAR)[:, :, :3]

    def draw_ruler(z):
        rt = ruler_texture(sc.get('ruler', 'wood'), sc.get('ruler_len', 200), r)
        rh, rw = rt.shape[:2]
        rx, ry = sc.get('ruler_pos', (-100, 110))
        rang = math.radians(sc.get('ruler_angle', 0))
        # texture → world: rotate around (rx, ry)
        corners_t = np.float32([[0, 0], [rw, 0], [rw, rh], [0, rh]])
        c = np.array([[0, 0], [rw / T, 0], [rw / T, rh / T], [0, rh / T]]) - [6, 0]
        R2 = np.array([[math.cos(rang), -math.sin(rang)], [math.sin(rang), math.cos(rang)]])
        wc = c @ R2.T + [rx, ry]
        M = cv2.getPerspectiveTransform(corners_t, np.float32(cam.project(np.hstack([wc, np.full((4, 1), z)])) * s))
        warped = cv2.warpPerspective(rt, M, (W * s, H * s), flags=cv2.INTER_LINEAR)
        a = warped[:, :, 3:4].astype(np.float32) / 255
        img[:] = img * (1 - a) + warped[:, :, :3] * a
        d = (math.cos(rang), math.sin(rang))
        mid = sc.get('ruler_len', 200) / 2
        X, Y = rx + d[0] * mid, ry + d[1] * mid
        return cam.scale_at(X, Y, z, d)

    ruler_thick = sc.get('ruler_thick', 1.5)
    ruler_scale = None
    if not sc.get('ruler_on_object'):
        ruler_scale = draw_ruler(ruler_thick)
    # object: visible side faces (thick objects), then the top face
    if h_obj > 1:
        n = len(world_poly)
        side_col = np.array(sc.get('side_color', (205, 205, 200)), np.float32)
        top3 = np.hstack([world_poly, np.full((n, 1), h_obj)])
        bot3 = np.hstack([world_poly, np.zeros((n, 1))])
        for i in range(n):
            j = (i + 1) % n
            quad = cam.project([bot3[i], bot3[j], top3[j], top3[i]])
            shade = 0.8 + 0.2 * math.cos(math.atan2(*(world_poly[j] - world_poly[i])[::-1]))
            fill_poly(img, quad, tuple(float(v) for v in side_col * shade), s)
    ot, tx0, ty0 = object_texture(obj_kind, poly, sc.get('print', 'photo'), r)
    # place texture: rotate around the object centre
    oh, ow = ot.shape[:2]
    c = np.array([[tx0, ty0], [tx0 + ow / T, ty0], [tx0 + ow / T, ty0 + oh / T], [tx0, ty0 + oh / T]])
    wc = c @ rot.T + [ox, oy]
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [ow, 0], [ow, oh], [0, oh]]),
                                    np.float32(cam.project(np.hstack([wc, np.full((4, 1), h_obj)])) * s))
    warped = cv2.warpPerspective(ot, M, (W * s, H * s), flags=cv2.INTER_LINEAR)
    a = warped[:, :, 3:4].astype(np.float32) / 255
    img[:] = img * (1 - a) + warped[:, :, :3] * a
    if sc.get('ruler_on_object'):
        ruler_scale = draw_ruler(h_obj + ruler_thick)

    # photo: light falloff, optics blur, downsample, noise, jpeg
    yy, xx = np.mgrid[0:H * s, 0:W * s].astype(np.float32)
    g = sc.get('light', 0.12)
    light = 1 - g * ((xx / (W * s) - 0.2) ** 2 + (yy / (H * s) - 0.1) ** 2)
    img *= light[..., None]
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    if sc.get('blur', 0.7):
        img = cv2.GaussianBlur(img, (0, 0), sc.get('blur', 0.7))
    img += r.normal(0, sc.get('noise', 2.5), img.shape).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    path = os.path.join(out_dir, sc['name'] + '.jpg')
    cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, sc.get('jpeg', 90)])

    top_img = cam.project(np.hstack([world_poly, np.full((len(world_poly), 1), h_obj)]))
    x0, y0 = top_img.min(0); x1, y1 = top_img.max(0)
    m = 0.08 * max(x1 - x0, y1 - y0)
    return {
        'file': os.path.basename(path), 'truth_cm2': round(area / 100, 4),
        'box': [round(float(v), 1) for v in (x0 - m, y0 - m, x1 + m, y1 + m)],
        'outline': [[round(float(x), 1), round(float(y), 1)] for x, y in top_img[::max(1, len(top_img) // 180)]],
        'ruler_px_per_mm': round(ruler_scale, 4),
        'object_px_per_mm': round(cam.scale_at(ox, oy, h_obj, (1, 0)), 4),
        'note': sc.get('note', ''), 'synthetic': True,
    }


# a scale of 1:1 for comparison: book 24 x 17 cm, ruler 20 cm
SCENES = [
    dict(name='s01-ideal-card', obj='rect', size=(150, 100), print='pink', table='paper', height=0.3,
         note='flat card, straight down, sharp: ruler reading + outline only'),
    dict(name='s02-book-cloth', obj='rect', size=(240, 170), print='photo', table='cloth', height=0.5,
         note='thin book cover on patterned tablecloth'),
    dict(name='s03-leaf', obj='leaf', size=(140, 70), print='leaf', table='paper', height=0.3, obj_angle=20,
         note='leaf on white paper'),
    dict(name='s04-ellipse-wood', obj='ellipse', size=(160, 110), print='white', table='wood', height=0.3,
         note='white oval on wood'),
    dict(name='s05-beige-low-contrast', obj='rect', size=(180, 120), print='beige', table='cloth', height=0.3,
         note='beige card on beige cloth (low contrast)'),
    dict(name='s06-small-coin', obj='ellipse', size=(25.75, 25.75), print='white', table='wood', height=0.3,
         obj_pos=(20, 40), ruler_pos=(-75, 70), ruler_len=150, D=420, note='coin-size object: few pixels on the outline'),
    dict(name='s07-tilt5', obj='rect', size=(240, 170), print='photo', table='paper', height=0.5, pitch=5,
         note='phone tilted 5 deg forward'),
    dict(name='s08-tilt10-roll', obj='rect', size=(240, 170), print='photo', table='paper', height=0.5, pitch=8, roll=6,
         note='phone tilted 10 deg'),
    dict(name='s09-box30-ruler-beside', obj='rect', size=(200, 150), print='pink', table='cloth', height=30, shadow=1,
         note='3 cm thick box, ruler on the table beside it (expected bias)'),
    dict(name='s10-box30-ruler-on-top', obj='rect', size=(200, 150), print='pink', table='cloth', height=30, shadow=1,
         ruler_on_object=True, ruler_pos=(-85, 10), ruler_len=150, note='3 cm thick box, ruler lying on top (fully on it)'),
    dict(name='s11-tape-carpet', obj='rect', size=(150, 150), print='pink', table='carpet', height=0.3, ruler='tape',
         ruler_angle=-90, ruler_pos=(-110, 95), note='tape measure, vertical, on carpet'),
    dict(name='s12-noisy-blurry', obj='rect', size=(240, 170), print='photo', table='cloth', height=0.5, blur=1.6, noise=7,
         jpeg=75, note='low light: blur, noise, strong JPEG'),
    dict(name='s13-ruler-diagonal', obj='ellipse', size=(150, 100), print='pink', table='paper', height=0.3,
         ruler_angle=-25, ruler_pos=(-95, 130), note='ruler at an angle'),
    dict(name='s14-shadow-flat', obj='rect', size=(200, 140), print='white', table='wood', height=8, shadow=2.5,
         note='white board 8 mm thick with a long shadow (ruler beside)'),
    dict(name='s15-close-1x', obj='rect', size=(200, 140), print='photo', table='cloth', height=0.5, zoom=1, D=330,
         note='close-up without zoom (wide angle)'),
    dict(name='s16-steel-ruler', obj='leaf', size=(120, 60), print='leaf', table='paper', height=0.3, ruler='steel',
         note='steel ruler'),
]


if __name__ == '__main__':
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), 'synth')
    os.makedirs(out, exist_ok=True)
    only = set(sys.argv[2:])
    cases = []
    for sc in SCENES:
        if only and sc['name'] not in only:
            continue
        c = render(sc, out)
        print(c['file'], c['truth_cm2'], 'ruler', c['ruler_px_per_mm'], 'object', c['object_px_per_mm'])
        cases.append(c)
    with open(os.path.join(out, 'cases-synth.json'), 'w') as f:
        json.dump(cases, f, indent=1)
