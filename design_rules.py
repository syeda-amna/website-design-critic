"""
Design critique rules - copied from section 10 of the Colab notebook.

measure()  -> 8 simple image measurements (no AI, every number can be explained)
critique() -> compares them with the range of well-rated websites (critique_reference.json)
              and writes critique points (issues) and strengths
"""

import numpy as np
from PIL import Image

W, H = 1024, 768          # every screenshot is measured at the same size as the dataset images
BLOCK = 16                # the page is split into 16x16-pixel blocks (64 x 48 = 3,072 blocks)


def prepare(img):
    """Top screen only (4:3), resized to 1024x768, as floats in 0..1."""
    img = img.convert("RGB")
    w, h = img.size
    if h > w * 0.75:
        img = img.crop((0, 0, w, int(w * 0.75)))
    return np.asarray(img.resize((W, H), Image.BILINEAR), dtype=np.float32) / 255.0


def luminance(rgb):
    """WCAG relative luminance (0 = black, 1 = white)."""
    c = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return 0.2126 * c[..., 0] + 0.7152 * c[..., 1] + 0.0722 * c[..., 2]


def gradient(gray):
    """Edge strength of every pixel (how fast brightness changes)."""
    gx = np.zeros_like(gray); gy = np.zeros_like(gray)
    gx[:, 1:-1] = gray[:, 2:] - gray[:, :-2]
    gy[1:-1, :] = gray[2:, :] - gray[:-2, :]
    return np.hypot(gx, gy)


def blocks(a):
    """Reshape an H x W array into (rows, cols, BLOCK*BLOCK) blocks."""
    h, w = a.shape
    return a.reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).swapaxes(1, 2).reshape(h // BLOCK, w // BLOCK, -1)


def measure(img, with_maps=False):
    rgb = prepare(img)
    L = luminance(rgb)
    gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    g = gradient(gray)
    edges = g > 0.10                                   # pixels on a clear edge (text, borders, icons)

    gb, Lb, eb = blocks(g), blocks(L), blocks(edges.astype(np.float32))
    detail = eb.mean(-1)                               # share of edge pixels in each block

    # "text-like" blocks are mostly two tones; "image-like" blocks have many colours
    qb = blocks(((rgb * 7.999).astype(np.int32) @ np.array([64, 8, 1])).astype(np.float32))
    n_colours = np.array([[len(np.unique(b)) for b in row] for row in qb])
    busy = detail > 0.08
    lo, hi = np.percentile(Lb, 5, axis=-1), np.percentile(Lb, 95, axis=-1)
    near = (np.abs(Lb - lo[..., None]) < 0.06) | (np.abs(Lb - hi[..., None]) < 0.06)
    two_tone = near.mean(-1) > 0.75
    text_like = busy & two_tone & (n_colours <= 12)
    flat_block = (detail < 0.01) & (Lb.std(-1) < 0.02)
    image_like = ((n_colours > 16) | (Lb.std(-1) > 0.08)) & ~text_like & ~flat_block

    # 1) Text contrast (WCAG ratio between dark and light tone of text-like blocks)
    ratios = ((hi + 0.05) / (lo + 0.05))[text_like]
    text_contrast = float(np.median(ratios)) if ratios.size else float("nan")
    low_contrast_share = float((ratios < 4.5).mean()) if ratios.size else float("nan")
    text_share = float(text_like.mean())
    imagery = float(image_like.mean())

    # 2) Colourfulness (Hasler & Suesstrunk 2003)
    R, G, B = (rgb[..., i] * 255 for i in range(3))
    rg, yb = R - G, 0.5 * (R + G) - B
    colourfulness = float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean()))

    # 3) Palette size: colours rounded to 8 levels per channel, covering >= 1% of the page
    q = (rgb * 7.999).astype(np.int32)
    codes = q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]
    share = np.bincount(codes.ravel(), minlength=512) / codes.size
    palette_size = int((share >= 0.01).sum())

    # 4) Clutter: share of the page that is edges
    clutter = float(edges.mean())

    # 5) White space: share of flat blocks
    flat = (detail < 0.01) & (Lb.std(-1) < 0.02)
    white_space = float(flat.mean())

    # 6) Balance: left/right difference in visual weight (0 = balanced)
    left, right = edges[:, : W // 2].sum(), edges[:, W // 2 :].sum()
    balance = float(abs(left - right) / max(left + right, 1))

    # 7) Brightness: average luminance
    brightness = float(L.mean())

    out = dict(text_contrast=text_contrast, low_contrast_share=low_contrast_share,
               text_share=text_share, imagery=imagery,
               colourfulness=colourfulness, palette_size=palette_size, clutter=clutter,
               white_space=white_space, balance=balance, brightness=brightness)
    if with_maps:
        ratio_map = (hi + 0.05) / (lo + 0.05)
        out["_maps"] = dict(rgb=rgb, text_like=text_like, ratio=ratio_map, detail=detail)
    return out


def where(mask):
    """Name the part of the page (3 x 3 grid) where a block mask is most concentrated."""
    if not mask.any():
        return "the page"
    h, w = mask.shape
    grid = np.zeros((3, 3))
    for (y, x) in zip(*np.nonzero(mask)):
        grid[min(3 * y // h, 2), min(3 * x // w, 2)] += 1
    r, c = np.unravel_index(grid.argmax(), grid.shape)
    rows, cols = ["top", "middle", "bottom"], ["left", "centre", "right"]
    return "the centre" if (r, c) == (1, 1) else f"the {rows[r]}-{cols[c]}"


def critique(m, ref):
    """Turn measurements into (issues, strengths). Each issue: (severity, message)."""
    maps = m.get("_maps")
    issues, good = [], []

    def out_of_band(value, bound, width):
        return abs(value - bound) / max(width, 1e-6)

    # WCAG: normal text needs 4.5:1. Below 3:1 = clear problem, 3-4.5:1 = warning.
    tc = m["text_contrast"]
    loc = where(maps["text_like"] & (maps["ratio"] < 4.5)) if maps else "the page"
    if tc < 3.0:
        issues.append((1.5 + (3.0 - tc),
            f"Low text contrast (typical {tc:.1f}:1, mostly in {loc}). WCAG recommends at least "
            "4.5:1 for normal text: use darker text or a lighter background."))
    elif tc < 4.5 and m["low_contrast_share"] > 0.5:
        issues.append((0.5,
            f"Some text may be hard to read (typical contrast {tc:.1f}:1, mostly in {loc}; "
            "WCAG recommends 4.5:1). Check light-grey or coloured text."))
    elif np.isfinite(tc):
        good.append(f"Text contrast is readable (typical {tc:.1f}:1).")

    lo, hi = ref["clutter"]
    if m["clutter"] > hi:
        loc = where(maps["detail"] > np.percentile(maps["detail"], 90)) if maps else "the page"
        issues.append((1 + out_of_band(m["clutter"], hi, hi - lo),
            f"The page looks busy ({m['clutter']:.0%} of pixels are edges; well-rated sites: "
            f"{lo:.0%}-{hi:.0%}). The busiest area is {loc}: group items, remove decoration or add spacing."))
    else:
        good.append("Visual complexity is in the range of well-rated sites.")

    lo, hi = ref["text_share"]
    if m["text_share"] > hi:
        issues.append((1 + out_of_band(m["text_share"], hi, hi - lo),
            f"Text-heavy first screen ({m['text_share']:.0%} of the page is text; well-rated sites: up to {hi:.0%}). "
            "Shorten text above the fold, or break it up with headings, images and spacing."))

    lo, hi = ref["palette_size"]
    if m["palette_size"] < lo:
        issues.append((1 + out_of_band(m["palette_size"], lo, hi - lo),
            f"Very limited colour palette ({m['palette_size']} main colours; well-rated sites: {lo:.0f}-{hi:.0f}). "
            "The page may look plain: add an accent colour, coloured sections or imagery."))
    elif m["palette_size"] > hi:
        issues.append((0.8 + out_of_band(m["palette_size"], hi, hi - lo),
            f"Many different colours ({m['palette_size']} main colours; well-rated sites: {lo:.0f}-{hi:.0f}). "
            "Limit the palette to a few brand colours."))
    else:
        good.append(f"Number of colours ({m['palette_size']}) is in the range of well-rated sites.")

    lo, hi = ref["balance"]
    if m["balance"] > hi:
        side = "left" if maps is None or maps["detail"][:, : maps["detail"].shape[1] // 2].sum() > \
               maps["detail"][:, maps["detail"].shape[1] // 2 :].sum() else "right"
        issues.append((0.8 + out_of_band(m["balance"], hi, hi - lo),
            f"Layout is unbalanced: most visual weight is on the {side} side. "
            "Spread content more evenly or add a visual element on the other side."))
    else:
        good.append("Layout is balanced between left and right.")

    lo, hi = ref["white_space"]
    if m["white_space"] < lo:
        issues.append((0.8 + out_of_band(m["white_space"], lo, hi - lo),
            f"Little empty space ({m['white_space']:.0%} of the page; well-rated sites: {lo:.0%}-{hi:.0%}). "
            "Elements look crowded: increase margins and padding."))
    elif m["white_space"] > hi:
        issues.append((0.6 + out_of_band(m["white_space"], hi, hi - lo),
            f"Large empty areas ({m['white_space']:.0%} of the page). The first screen may look unfinished: "
            "show key content or a stronger hero section."))
    else:
        good.append("Amount of white space is in the range of well-rated sites.")

    lo, hi = ref["brightness"]
    if m["brightness"] > hi and m["palette_size"] <= ref["palette_size"][0] + 2:
        issues.append((0.6, "Mostly plain white page with little visual variety. "
                            "Coloured backgrounds or images for sections can make it more attractive."))

    issues.sort(key=lambda x: -x[0])
    return issues, good


def problem_overlay(m):
    """Picture of the page: red = low-contrast text, orange frame = busiest area (like section 10.5)."""
    from PIL import ImageDraw
    mp = m["_maps"]
    base = Image.fromarray((mp["rgb"] * 255).astype(np.uint8)).convert("RGBA")
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for y, x in zip(*np.nonzero(mp["text_like"] & (mp["ratio"] < 4.5))):
        d.rectangle([x * BLOCK, y * BLOCK, (x + 1) * BLOCK - 1, (y + 1) * BLOCK - 1], fill=(255, 0, 0, 90))
    det = mp["detail"]; h, w = det.shape
    grid = [[det[r * h // 3:(r + 1) * h // 3, c * w // 3:(c + 1) * w // 3].mean() for c in range(3)] for r in range(3)]
    r, c = np.unravel_index(np.argmax(grid), (3, 3))
    d.rectangle([c * W / 3, r * H / 3, (c + 1) * W / 3 - 1, (r + 1) * H / 3 - 1], outline=(255, 140, 0, 255), width=6)
    return Image.alpha_composite(base, layer).convert("RGB")
