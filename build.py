"""Builds the website from the files in content/ and uploads/ into _site/.
It runs by itself on GitHub every time something is saved. Nothing here needs editing."""
import base64, html, io, json, pathlib, re, shutil, sys, unicodedata
import markdown
import numpy as np
from PIL import Image, ImageCms, ImageFilter, ImageOps

ROOT = pathlib.Path(__file__).parent
OUT = ROOT / "_site"
PREVIEW = "--preview" in sys.argv
Image.MAX_IMAGE_PIXELS = 250_000_000
esc = lambda s: html.escape(str(s if s is not None else "").strip(), quote=True)


def load(name):
    p = ROOT / "content" / f"{name}.json"
    try:
        d = json.loads(p.read_text("utf-8")) if p.exists() else {}
    except ValueError as e:
        sys.exit(f"content/{name}.json could not be read: {e}")
    return d if isinstance(d, dict) else {}


def slug(s, used):
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode().lower()
    s = base = re.sub(r"[^a-z0-9]+", "-", s).strip("-") or "untitled"
    n = 2
    while s in used:
        s, n = f"{base}-{n}", n + 1
    used.add(s)
    return s


def link(u):
    u = str(u or "").strip()
    if not u:
        return ""
    if re.match(r"(https?://|mailto:|#)", u, re.I):
        return u
    return "" if re.match(r"[a-z][a-z0-9+.-]*:", u, re.I) else "https://" + u


def rich(s):
    h = markdown.markdown(str(s or ""), extensions=["sane_lists"])
    h = re.sub(r"(?is)<(script|style|iframe)\b.*?</\1\s*>", "", h)
    return re.sub(r'<a href="(https?://[^"]*)"', r'<a target="_blank" rel="noopener" href="\1"', h)


# ---------- pictures ----------
def picture(path, cache={}):
    """Web-sized copies of an uploaded image, without camera or location data."""
    path = str(path or "").split("?")[0].lstrip("/")
    if not path:
        return None
    if path in cache:
        return cache[path]
    src = (ROOT / path).resolve()
    cache[path] = None
    if ROOT.resolve() not in src.parents or not src.is_file():
        print(f"::warning::Image not found, skipped: {path}")
        return None
    try:
        im = Image.open(src)
        icc = im.info.get("icc_profile")
        im = ImageOps.exif_transpose(im)
        if icc:
            try:
                im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(icc)), ImageCms.createProfile("sRGB"), outputMode="RGB")
            except Exception:
                pass
        if "A" in im.getbands():
            im = im.convert("RGBA")
            bg = Image.new("RGBA", im.size, "#fffff8")
            im = Image.alpha_composite(bg, im)
        im = im.convert("RGB")
    except Exception as e:
        print(f"::warning::Could not read {path}, skipped: {e}")
        return None
    name = slug(src.stem, USED_FILES)
    big = im.copy(); big.thumbnail((2200, 2200), Image.LANCZOS)
    big.save(OUT / "img" / f"{name}.jpg", quality=84, progressive=True)
    mid = im.copy(); mid.thumbnail((1100, 1100), Image.LANCZOS)
    mid.save(OUT / "img" / f"{name}-m.jpg", quality=82, progressive=True)
    cache[path] = {"im": mid, "src": f"img/{name}.jpg", "mid": f"img/{name}-m.jpg", "w": big.width, "h": big.height, "mw": mid.width}
    return cache[path]


USED_FILES = set()


# ---------- ten colours from a painting ----------
def to_lab(rgb):
    c = rgb / 255.0
    c = np.where(c > .04045, ((c + .055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[.4124, .2126, .0193], [.3576, .7152, .1192], [.1805, .0722, .9505]]) / np.array([.9505, 1, 1.089])
    f = np.where(xyz > .008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def ten(images):
    """Ten distinct colours that are really in the picture. Number 1 is the softest good match."""
    px, edge = [], []
    for im in images:
        t = im.resize((120, max(8, round(120 * im.height / im.width))), Image.BOX)
        a = np.asarray(t, float)
        px.append(a.reshape(-1, 3))
        edge += [a[:4].reshape(-1, 3), a[-4:].reshape(-1, 3), a[:, :4].reshape(-1, 3), a[:, -4:].reshape(-1, 3)]
    px, edge = np.concatenate(px), to_lab(np.concatenate(edge))
    lab = to_lab(px)
    k = min(28, len(np.unique(px, axis=0)))
    cen = [lab[np.argmin(np.abs(lab - lab.mean(0)).sum(1))]]
    d = ((lab - cen[0]) ** 2).sum(1)
    while len(cen) < k:
        cen.append(lab[int(d.argmax())])
        d = np.minimum(d, ((lab - cen[-1]) ** 2).sum(1))
    cen = np.array(cen)
    for _ in range(14):
        who = ((lab[:, None] - cen[None]) ** 2).sum(2).argmin(1)
        cen = np.array([lab[who == j].mean(0) if (who == j).any() else cen[j] for j in range(k)])
    cols = []
    for j in range(k):
        m = who == j
        if m.sum() < len(px) * .004:
            continue
        real = px[m][((lab[m] - cen[j]) ** 2).sum(1).argmin()]  # a colour that exists, not an average
        l = to_lab(real[None])[0]
        near = (np.sqrt(((edge - l) ** 2).sum(1)) < 16).mean()
        chroma = np.hypot(l[1], l[2])
        cols.append((-abs(chroma - 22) / 45 - 1.4 * near - abs(l[0] - 80) / 45, l, real))
    if not cols:
        cols = [(0, lab[0], px[0])]
    pick = [max(range(len(cols)), key=lambda i: cols[i][0])]
    while len(pick) < min(10, len(cols)):
        rest = [i for i in range(len(cols)) if i not in pick]
        pick.append(max(rest, key=lambda i: min(np.linalg.norm(cols[i][1] - cols[q][1]) for q in pick) / 30 + .55 * cols[i][0]))
    pick = [pick[0]] + sorted(pick[1:], key=lambda i: -cols[i][0])
    return ["#%02x%02x%02x" % tuple(int(round(v)) for v in cols[i][2]) for i in pick]


def seams(im):
    """Places on the left and right edges (and the lower edge of a landscape painting) where two solid blocks of colour meet (never a pattern).
    Each is [height of the join, angle it has inside the painting, side the line's colour is on, that colour, grade, contrast].
    Grade 1: two solid blocks. 2: a solid block beside something calm. 3: smaller blocks, for paintings that are mostly pattern."""
    W = 640
    H = max(80, round(W * im.height / im.width))
    small = im.resize((W, H), Image.LANCZOS)
    fine = to_lab(np.asarray(small.filter(ImageFilter.GaussianBlur(.8)), float).reshape(-1, 3)).reshape(H, W, 3)
    soft = to_lab(np.asarray(small.filter(ImageFilter.MedianFilter(5)).filter(ImageFilter.GaussianBlur(1)), float).reshape(-1, 3)).reshape(H, W, 3)
    rgb = np.asarray(small, float)
    unit = min(W, H) / 100
    gapof = lambda a, b: np.linalg.norm((a - b) * np.array([.75, 1, 1]), axis=-1)

    def beside(M, y, m, way, near, deep, wide):
        """Pixels in a band beside the join, tilted to follow its slant so it never catches the other colour."""
        x = np.arange(int(wide))
        o = np.arange(int(near), int(deep) + 1) * way
        yy = np.rint(y + m * x[None] + o[:, None] * max(1, (1 + m * m) ** .5)).astype(int)
        xx = np.broadcast_to(x[None], yy.shape)
        ok = (yy >= 0) & (yy < H)
        return M[yy[ok], xx[ok]], yy[ok], xx[ok]

    def block(L, A, y, m, way, loose=False):
        """The solid area just above (-1) or below (+1) a point near the edge, or None if it is patterned or tiny."""
        near, py, px = beside(L, y, m, way, 2, (2 if loose else 3) * unit, 3.4 * unit)
        if len(near) < 4 * unit ** 2:
            return None
        mid = np.median(near, 0)
        if np.percentile(gapof(near, mid), 85) > (17 if loose else 13):
            return None
        # grow it into the painting and see whether it is a real block of colour
        alike = gapof(soft_, mid) < 17
        seed = np.zeros_like(alike)
        seed[py, px] = True
        seed &= alike
        box = (slice(max(0, int(y - 34 * unit)), int(y + 34 * unit)), slice(0, int(34 * unit)))
        grown, room = seed[box], alike[box]
        for _ in range(400):
            g = grown.copy()
            g[1:] |= grown[:-1]; g[:-1] |= grown[1:]; g[:, 1:] |= grown[:, :-1]; g[:, :-1] |= grown[:, 1:]
            g &= room
            if g.sum() == grown.sum():
                break
            grown = g
        area = grown.sum() / unit ** 2
        edge = grown[:, :max(2, int(unit))].any(1).sum() / unit
        # solid means few holes: compare the area with the same area after closing small gaps
        pad = int(1.6 * unit)
        c = np.cumsum(np.cumsum(np.pad(grown.astype(float), ((1, 0), (1, 0))), 0), 1)
        h, w = grown.shape
        yy, xx = np.mgrid[0:h, 0:w]
        y0, y1, x0, x1 = np.clip(yy - pad, 0, h), np.clip(yy + pad + 1, 0, h), np.clip(xx - pad, 0, w), np.clip(xx + pad + 1, 0, w)
        full = (c[y1, x1] - c[y0, x1] - c[y1, x0] + c[y0, x0]) / ((y1 - y0) * (x1 - x0))
        solid = full[grown].mean() if grown.any() else 0
        if area < (14 if loose else 55) or edge < (2.6 if loose else 4.5) or solid < (.5 if loose else .62):
            return None
        p = beside(A, y, m, way, 2, 2.6 * unit, 2 * unit)[0]
        col = p[np.abs(p - np.median(p, 0)).sum(1).argmin()]
        return {"lab": mid, "rgb": col, "area": area, "solid": solid}

    def calm(L, y, m, way):
        """Whether the paint is one plain colour just beside the join, whatever happens further away."""
        p = beside(L, y, m, way, 2, 1.5 * unit, 3 * unit)[0]
        if len(p) < 8:
            return None
        mid = np.median(p, 0)
        return {"lab": mid} if np.percentile(gapof(p, mid), 85) < 16 else None

    out = []
    tall = H
    for where in ("left", "right") + (("bottom",) if im.width > im.height * 1.05 else ()):
        # every edge is turned so that it lies on the left, reading top to bottom (or left to right for the lower edge)
        turn = {"left": lambda m: m, "right": lambda m: m[:, ::-1], "bottom": lambda m: m[::-1].transpose(1, 0, 2)}[where]
        L, soft_, A = [turn(m) for m in (fine, soft, rgb)]
        H = W if where == "bottom" else tall
        side = []
        # every height where the colour changes sharply right at the edge
        strip = np.median(L[:, 1:6], 1)
        k = max(3, int(1.1 * unit))
        jump = np.zeros(H)
        for y in range(k + 1, H - k - 1):
            jump[y] = gapof(np.median(strip[y - k:y], 0), np.median(strip[y + 1:y + k + 1], 0))
        for y in np.argsort(-jump):
            if jump[y] < 22:
                break
            if any(abs(y - t[5]) < 2.4 * unit for t in side):
                continue
            # follow the join inwards column by column, starting from its exact height at the edge
            above, below = np.median(strip[y - k:y], 0), np.median(strip[y + 1:y + k + 1], 0)
            xs, ys, at = [], [], float(y)
            for x in range(0, int(7 * unit)):
                r = 5 if x else k
                lo, hi = max(1, int(round(at)) - r), min(H - 1, int(round(at)) + r + 1)
                if hi - lo < 4:
                    break
                d = gapof(L[lo:hi, x], above) - gapof(L[lo:hi, x], below)
                c = np.concatenate([[0], np.cumsum(d)])
                b = lo + int((2 * c - c[-1]).argmin())
                over, under = L[max(0, b - 5):max(1, b - 1), x], L[b + 1:b + 5, x]
                if len(over) < 1 or len(under) < 1 or x > 2 and (np.median(gapof(over, above)) > 24 or np.median(gapof(under, below)) > 24):
                    break
                xs.append(x); ys.append(b)
                at = b + (np.polyfit(xs[-9:], ys[-9:], 1)[0] if len(xs) > 8 else 0)
            if len(xs) < 1.6 * unit:
                continue
            m, c0 = np.polyfit(xs, ys, 1)
            if np.abs(np.polyval([m, c0], xs) - ys).mean() > .5 * unit or abs(m) > 2.4:
                continue
            edge = float(np.median(ys[:4])) - m * 1.5
            up, dn, grade = block(L, A, edge, m, -1), block(L, A, edge, m, 1), 1
            if not (up and dn):
                grade = 2
                up, dn = up or calm(L, edge, m, -1), dn or calm(L, edge, m, 1)
            if not (up and dn and ("rgb" in up or "rgb" in dn)):
                grade = 3
                up, dn = block(L, A, edge, m, -1, True), block(L, A, edge, m, 1, True)
            if not up or not dn or gapof(up["lab"], dn["lab"]) < 24:
                continue
            # a line can take either colour that is a solid block, and starts on that colour's own side
            for s, own in ((-1, up), (1, dn)):
                # a pattern can pass for a solid colour right at the join, so look further in before taking a colour from it
                if "rgb" in own and (gapof(beside(L, edge, m, s, 2, 7 * unit, 7 * unit)[0], own["lab"]) > 22).mean() < .35:
                    side.append([round(edge / H, 4), round(float(m), 3), s, "#%02x%02x%02x" % tuple(int(round(v)) for v in own["rgb"]), grade, int(y), round(float(gapof(up["lab"], dn["lab"])))])
        # a side with no such meeting at all: use the cleanest end of one solid block, still starting inside its colour
        if not side and where != "bottom":
            plain = np.array([gapof(L[max(0, y - 2):y + 3, 1:int(1.6 * unit)].reshape(-1, 3), strip[y]).mean() < 11 for y in range(H)]) & (jump < 22)
            runs, start = [], None
            for y in range(H + 1):
                if y < H and plain[y]:
                    start = y if start is None else start
                elif start is not None:
                    runs.append((y - start, start, y - 1)); start = None
            size, a, b = max(runs or [(0, 0, 0)])
            if size > 9 * unit:
                ends = [(v, w) for v, w in ((a, 1), (b, -1)) if 3 * unit < v < H - 3 * unit]
                if ends:
                    v, way = ends[0]
                    col = np.median(A[v:v + int(4 * unit), 1:int(3 * unit)] if way > 0 else A[v - int(4 * unit):v, 1:int(3 * unit)], (0, 1))
                    lab, pts, at = to_lab(col.reshape(1, 3))[0], [], v
                    for x in range(1, int(6 * unit)):
                        near = [q for q in range(max(0, at - int(2 * unit)), min(H, at + int(2 * unit))) if gapof(L[q, x], lab) < 24]
                        if not near:
                            break
                        at = min(near) if way > 0 else max(near)
                        pts.append((x, at))
                    if len(pts) > 2 * unit:
                        m, c0 = np.polyfit(*zip(*pts), 1)
                        side.append([round(float(c0) / H, 4), round(float(np.clip(m, -1.4, 1.4)), 3), way, "#%02x%02x%02x" % tuple(int(round(q)) for q in col), 4, int(v), 60])
        # only where the two colours really contrast; a side left with a single join may keep its next strongest pair of blocks
        strong = [t for t in side if t[6] >= 42]
        if len({t[0] for t in strong}) < 2:
            rest = sorted((t for t in side if 30 <= t[6] < 42 and t[4] < 3), key=lambda t: -t[6])
            strong += [t for t in rest if t[0] == rest[0][0]]
        out.append([t[:5] + [t[6]] for t in sorted(strong)])
    return out


def ground(item, pal, where):
    code = str(item.get("background_code") or "").strip().lower()
    if code:
        m = re.fullmatch(r"#?([0-9a-f]{3}|[0-9a-f]{6})", code)
        if m:
            c = m[1]
            return "#" + (c if len(c) == 6 else "".join(v * 2 for v in c)), 0
        print(f"::warning::'{code}' is not a colour code ({where}). Using the chosen number instead.")
    try:
        n = int(str(item.get("background") or 1))
    except ValueError:
        n = 1
    n = n if 1 <= n <= len(pal) else 1
    return pal[n - 1], n


OPEN = '<a class="open hue" href="#{}" aria-label="Enlarge"><svg viewBox="0 0 12 12" width="15" height="15" fill="none" stroke="currentColor" stroke-width="1" aria-hidden="true"><path d="M6.3.6L5.9 11.5M.5 6.2L11.6 5.8"/></svg></a>'
DOWN = ('<button class="down" aria-label="Next painting"><svg viewBox="-2 -2 119 68" width="34" height="19" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">'
        '<path vector-effect="non-scaling-stroke" d="M115 0L52 64L0 13"/></svg><span class="n" title="See all paintings">{} / {}<svg class="grid-ic" viewBox="0 0 11 11" width="11" height="11" aria-hidden="true"><rect x=".5" y=".5" width="4" height="4"/><rect x="6.5" y=".5" width="4" height="4"/><rect x=".5" y="6.5" width="4" height="4"/><rect x="6.5" y="6.5" width="4" height="4"/></svg></span></button>')
LAST = ('<button class="down up" aria-label="Back to the first painting"><svg viewBox="-2 -2 119 68" width="34" height="19" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true">'
        '<path vector-effect="non-scaling-stroke" d="M115 64L52 0L0 51"/></svg><span class="n" title="See all paintings">{} / {}<svg class="grid-ic" viewBox="0 0 11 11" width="11" height="11" aria-hidden="true"><rect x=".5" y=".5" width="4" height="4"/><rect x="6.5" y=".5" width="4" height="4"/><rect x=".5" y="6.5" width="4" height="4"/><rect x="6.5" y="6.5" width="4" height="4"/></svg></span></button>')


def extension(image, i, out):
    """The hand-made transformation for a painting, if it has one, as a small file that loads only when that painting is on screen."""
    every, name = load("extensions"), str(image or "").rsplit("/", 1)[-1]
    f = ROOT / "content" / "extensions" / f"{every.get(name)}.json"
    if not every.get(name) or name in every.get("_preview_only", []) and not PREVIEW or not f.exists():
        return ""
    (out / f"grow-{i}.js").write_text(f'(window.GROW||={{}})["{i}"]={f.read_text("utf-8")}', "utf-8")
    return f"grow-{i}.js"


def num(v):
    try:
        v = float(v)
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None


fmt = lambda v: f"{v:g}"


def thumb(im):
    t = im.resize((110, max(1, round(110 * im.height / im.width))), Image.LANCZOS)
    b = io.BytesIO(); t.save(b, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def img(p, alt, sizes, lazy):
    return (f'<img src="{p["mid"]}" srcset="{p["mid"]} {p["mw"]}w, {p["src"]} {p["w"]}w" sizes="{sizes}" '
            f'width="{p["w"]}" height="{p["h"]}" alt="{alt}"{" loading=lazy" if lazy else ""}>')


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    (OUT / "img").mkdir(parents=True)
    st, about, cv = load("settings"), load("about"), load("cv")
    name = esc(st.get("name") or "Katrina Jurjans")
    grid = st.get("homepage") == "grid"
    data, groups, thumbs, rows, used = {}, [], {}, [], set()

    # paintings
    P = [p for p in load("paintings").get("paintings") or [] if isinstance(p, dict)]
    P = [p for p in P if p.get("first")][::-1] + [p for p in P if not p.get("first")]
    cards, ids = [], []
    byimg = {}
    for p in P:
        pic = picture(p.get("image"))
        if not pic or p.get("hidden"):
            continue
        title = esc(p.get("title")) or "untitled"
        i = "painting-" + slug(p.get("title"), used)
        pal = ten([pic["im"]])
        bg, n = ground(p, pal, title)
        w, h = num(p.get("width")), num(p.get("height"))
        cap = [f"<i>{title}</i>", esc(p.get("medium")), f"{fmt(w)} x {fmt(h)} inches" if w and h else "", esc(p.get("year"))]
        cap = "".join(c if c.startswith("<i>") else f"<span>{c}</span>" for c in cap if c)
        size = w or 30
        cards.append(f'<figure class="work{" wide" if pic["w"] > pic["h"] * 1.05 else ""}" style="--w:{fmt(size)};--r:{pic["w"] / pic["h"]:.4f}"><a href="#{i}" aria-label="Enlarge {title}">'
                     f'{img(pic, title, "(max-width:640px) 100vw, 50vw", len(cards) > 1)}</a><figcaption class="cap">{OPEN.format(i)}{cap}</figcaption>@@</figure>')
        data[i] = {"src": pic["src"], "w": pic["w"], "h": pic["h"], "t": html.unescape(title), "cap": cap, "bg": bg, "back": "paintings", "seams": seams(pic["im"]), "grow": extension(p.get("image"), i, OUT)}
        thumbs[i] = thumb(pic["im"]); ids.append(i); byimg[str(p.get("image") or "").split("?")[0]] = (i, pic, title)
        rows.append((i, title, pic, pal, n, bg))
    groups.append(ids)

    # artistic research
    projs, plist = [], []
    for r in load("research").get("projects") or []:
        if not isinstance(r, dict) or r.get("hidden"):
            continue
        title = esc(r.get("title")) or "untitled"
        s = slug(r.get("title"), used)
        media, ids, pics, pending = [], [], [], []
        for m in r.get("media") or []:
            if not isinstance(m, dict):
                continue
            cls = {"half": "h", "third": "n", "two-thirds": "b"}.get(m.get("size"), "")
            cap = f'<figcaption>{esc(m.get("caption"))}</figcaption>' if esc(m.get("caption")) else ""
            v = re.search(r"vimeo\.com/(?:.*/)?(\d{5,})(?:/([0-9a-f]+)|.*[?&]h=([0-9a-f]+))?", str(m.get("vimeo") or ""))
            if v:
                q = f"?h={v[2] or v[3]}&dnt=1" if v[2] or v[3] else "?dnt=1"
                media.append(f'<figure class="{cls}"><iframe src="https://player.vimeo.com/video/{v[1]}{esc(q)}" title="{title} video" loading="lazy" allow="fullscreen; picture-in-picture" allowfullscreen></iframe>{cap}</figure>')
            elif m.get("vimeo"):
                print(f"::warning::Not a Vimeo link, skipped: {m['vimeo']}")
            pic = picture(m.get("image"))
            if pic:
                pics.append(pic["im"])
                i = f"view-{s}-{len(pics)}"
                alt = esc(m.get("caption")) or title
                media.append(f'<figure class="{cls}"><a href="#{i}" aria-label="Enlarge {alt}">{img(pic, alt, "(max-width:640px) 100vw, 50vw", True)}</a>{cap}</figure>')
                data[i] = {"src": pic["src"], "w": pic["w"], "h": pic["h"], "t": html.unescape(alt), "cap": f'<span>{esc(m.get("caption"))}</span>' if esc(m.get("caption")) else "", "back": "artistic-research"}
                thumbs[i] = thumb(pic["im"]); ids.append(i); pending.append((i, pic))
        if pics:
            pal = ten(pics)
            bg, n = ground(r, pal, title)
            for i in ids:
                data[i]["bg"] = bg
            rows.append((ids[0], title, pending[0][1], pal, n, bg))
            groups.append(ids)
        info = "<br>".join(x for x in [f"<i>{title}</i>", esc(r.get("materials")), esc(r.get("place")), esc(r.get("year"))] if x)
        projs.append(f'<section class="proj" id="project-{s}"><div class="media">{"".join(media)}</div><div class="txt"><div><p>{info}</p>{rich(r.get("text"))}</div></div></section>')
        plist.append(f'<a href="#project-{s}">{title}</a>')

    # each painting says where it is in the row, beside its arrow; the last one has no arrow
    cards = [c.replace("@@", (DOWN if k < len(cards) else LAST).format(k, len(cards))) for k, c in enumerate(cards, 1)]

    body = rich(about.get("text"))
    if not projs and PREVIEW:  # sample layout, shown in the preview only
        ph = lambda c, r, t="image": f'<figure class="{c}"><div class="ph" style="aspect-ratio:{r}">{t}</div></figure>'
        vid = '<figure><div class="ph v" style="aspect-ratio:16/9">Vimeo video</div></figure>'
        for n, t, m in [("one", "sample project one", vid + ph("h", "4/5") + ph("h", "4/5") + ph("", "3/2")),
                        ("two", "sample project two", ph("", "3/2") + ph("n", "3/4") + ph("b", "3/2") + vid)]:
            projs.append(f'<section class="proj" id="project-sample-{n}"><div class="media">{m}</div><div class="txt"><div><p><i>{t}</i><br>materials or medium<br>place<br>year</p><p>Your text about the project goes here. It stays beside the images while they scroll.</p></div></div></section>')
            plist.append(f'<a href="#project-sample-{n}">{t}</a>')
    if not projs:
        projs.append('<section class="proj"><div class="media"><p style="grid-column:span 6">Projects coming soon.</p></div><div class="txt"></div></section>')

    cvh = ""
    for s in cv.get("sections") or []:
        li = "".join(f'<li><span>{esc(e.get("year"))}</span><span>{esc(e.get("text"))}</span></li>' for e in s.get("entries") or [] if isinstance(e, dict) and esc(e.get("text")))
        if li:
            cvh += f'<div><h3>{esc(s.get("heading"))}</h3><ul>{li}</ul></div>'

    nav = ""
    if cvh:
        nav += '<a href="#cv">CV</a>'
    ig = str(st.get("instagram") or "").strip()
    if ig:
        ig = ig if "/" in ig or "." in ig and "instagram" in ig else "https://www.instagram.com/" + ig.lstrip("@") + "/"
        nav += f'<a href="{esc(link(ig))}" target="_blank" rel="noopener">INSTAGRAM</a>'
    nav += '<a href="#contact">CONTACT</a><a class="onlyphone" href="#about">ABOUT</a>'

    sw = "".join(
        f'<div class="crow"><a href="#{i}" data-c="{bg}"><img src="{p["mid"]}" width="{p["w"]}" height="{p["h"]}" alt="{t}" loading="lazy"></a><div><p><i>{t}</i><br>'
        + (f"Using colour {n}" if n else f"Using your own code, {bg}") + '</p><div class="ten">'
        + "".join(f'<a href="#{i}" data-c="{c}" data-n="{k}"{" aria-current=true" if k == n else ""}><b style="background:{c}"></b>{k}</a>' for k, c in enumerate(pal, 1))
        + "</div></div></div>" for i, t, p, pal, n, bg in rows)
    pals = {i: pal for i, _, _, pal, _, _ in rows}
    for g in groups:
        for i in g[1:]:
            if i not in pals and g[0] in pals:
                pals[i] = pals[g[0]]

    js = lambda v: json.dumps(v, ensure_ascii=False).replace("<", "\\u003c")
    # The studio homepage, in the preview only for now: her paintings hung on the walls of a studio built from her own photos
    studio, sd = "", {}
    S = load("studio") if PREVIEW else {}
    room = S.get("room") or "studio-room"
    if PREVIEW and (ROOT / f"assets/{room}.webp").exists():
        rw, rh = S.get("size") or [2400, 1350]
        cl, cr = S.get("column") or [36.25, 45.1]
        (OUT / "assets").mkdir(exist_ok=True)
        for f in (ROOT / "assets").iterdir():
            if f.name.startswith(room) or f.name.startswith("roses") or f.name.startswith("front"):
                shutil.copy(f, OUT / "assets" / f.name)
        hang = ""
        for h in S.get("hang") or []:
            got = byimg.get(str(h.get("image") or "").split("?")[0])
            if not got:
                continue
            i, pic, title = got
            hang += (f'<a class="hang" href="#{i}" aria-label="Enlarge {title}" style="left:{num(h.get("x"))}%;top:{num(h.get("y"))}%;width:{num(h.get("w"))}%;aspect-ratio:{pic["w"]}/{pic["h"]}">'
                     f'{img(pic, title, "(max-width:640px) 50vw, 25vw", True)}</a>')
        menu = nav.replace('<a class="onlyphone" href="#about">ABOUT</a>', "")
        ro = S.get("roses") or {}
        front = ""
        fronts = ro.get("front") or []
        for fr in (fronts if isinstance(fronts, list) else [fronts]):
            front += f'<img class="front" src="{fr["src"]}" alt="" style="left:{fr["x"]/rw*100:.3f}%;top:{fr["y"]/rh*100:.3f}%;width:{fr["w"]/rw*100:.3f}%">'
        grow = f'<canvas class="rose-shade" aria-hidden="true"></canvas><canvas class="roses" aria-hidden="true"></canvas>{front}' if ro else ""
        small = f'<source media="(max-width:640px)" srcset="assets/{room}-s.webp">' if (ROOT / f"assets/{room}-s.webp").exists() else ""
        if S.get("menu") == "list":
            navs, inner = "", f'<nav class="st-menu links" aria-label="Menu"><a href="#paintings">PAINTINGS</a>{menu}</nav>'
        else:
            top = "".join(f'<a class="hue" href="#{k}" style="left:{x}%;--y:{y}%">{t}</a>' for k, t, x, y in (("paintings", "PAINTINGS", 48.3, 0), ("cv", "CV", 65.4, 0), ("contact", "CONTACT", 56.4, 3.6)) if k != "cv" or cvh)
            navs, inner = f'<nav class="st-top" aria-label="Main">{top}</nav><nav class="st-list links" aria-label="Menu"><a href="#paintings">PAINTINGS</a>{menu}</nav>', ""
        studio = (f'<div id="studio" hidden style="--ar:{rw}/{rh};--k:{rh/rw:.5f};--cl:{cl/100:.4f};--cr:{cr/100:.4f}"><div class="room"><picture>{small}<img class="wall" src="assets/{room}.webp" alt="" width="{rw}" height="{rh}"></picture>{hang}{grow}'
                  f'{navs}</div>'
                  f'<div class="st-text"><h1>{name}</h1><div class="rich">{body}</div>{inner}</div></div>')
        sd = {"on": True, "grow": [byimg[g][0] for g in S.get("grow") or [] if g in byimg], "after": num(S.get("grow_after")) or 30,
              "roses": {"after": num(ro.get("after")) or 10, "atlas": ro.get("atlas"), "data": ro.get("data"), "w": rw} if ro else None}
    strip = '<div id="strip">Preview only <a href="#studio">Installation homepage</a><a href="#paintings">Website</a><a href="#colours">Your colour options</a></div>' if PREVIEW else ""
    page = (ROOT / "template.html").read_text("utf-8")
    for k, v in {
        "NAME": name, "DESC": esc(st.get("description")), "NAV": nav, "ABOUT": body, "CV": cvh,
        "LAYOUT": "grid" if grid else "scroll", "WORKS": f'<div class="in">{"".join(cards)}</div>' if grid else "".join(cards),
        "STUDIO": studio, "PLIST": "".join(plist), "PROJECTS": "".join(projs), "COLOURS": sw, "STRIP": strip,
        "OG": f'<meta property="og:image" content="{esc((link(st.get("address")).rstrip("/") + "/") if link(st.get("address")) else "")}{data[groups[0][0]]["src"]}">' if groups[0] else "",
        "DATA": js({"preview": PREVIEW, "studio": sd, "works": data, "groups": groups, "pals": pals, "key": str(st.get("contact_key") or "").strip(), "lines": st.get("coloured_lines", False) is True, "spill": st.get("spill", True) is not False, "auto": st.get("open_by_itself", False) is True, "drift": st.get("moving_headlines", True) is not False, "name": html.unescape(name)}),
    }.items():
        page = page.replace("{{" + k + "}}", v)
    (OUT / "index.html").write_text(page, "utf-8")
    (OUT / "thumbs.js").write_text("window.THUMBS=" + js(thumbs), "utf-8")
    (OUT / ".nojekyll").write_text("")
    print(f"Built {len(groups[0])} paintings and {len(plist)} research projects.")


main()
