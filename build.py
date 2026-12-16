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
    """Where two colours meet on the left and right edges, and the angle that meeting line has inside the painting."""
    W = 420
    H = max(60, round(W * im.height / im.width))
    a = np.asarray(im.resize((W, H), Image.LANCZOS).filter(ImageFilter.MedianFilter(5)).filter(ImageFilter.GaussianBlur(1.2)), float)
    lab = to_lab(a.reshape(-1, 3)).reshape(H, W, 3)
    out = []
    for flip in (False, True):
        L, A = (lab[:, ::-1], a[:, ::-1]) if flip else (lab, a)
        rows = L[:, 1:5].mean(1)
        runs = [[k, k + 1, rows[k].copy()] for k in range(H)]
        while len(runs) > 3:
            cost = [np.linalg.norm(p[2] - q[2]) * ((p[1] - p[0]) * (q[1] - q[0]) / (q[1] - p[0])) ** .5 for p, q in zip(runs, runs[1:])]
            k = int(np.argmin(cost))
            if cost[k] > 48:
                break
            p, q = runs[k], runs.pop(k + 1)
            n, m = p[1] - p[0], q[1] - q[0]
            runs[k] = [p[0], q[1], (p[2] * n + q[2] * m) / (n + m)]
        side = []
        for p, q in zip(runs, runs[1:]):
            y0, r = p[1], 11
            if y0 - r < 2 or y0 + r > H - 2 or np.linalg.norm(p[2] - q[2]) < 17:
                continue
            up, dn = np.median(L[max(p[0], y0 - 12):y0 - 1, 1:6].reshape(-1, 3), 0), np.median(L[y0 + 1:min(q[1], y0 + 12), 1:6].reshape(-1, 3), 0)
            # follow the meeting line inwards, column by column
            xs, ys, y, slope = [], [], float(y0), 0.0
            for x in range(1, 34):
                c = int(round(y + slope))
                lo, hi = max(1, c - r), min(H - 1, c + r)
                if hi - lo < 8:
                    break
                d = np.linalg.norm(L[lo:hi, x] - up, axis=1) - np.linalg.norm(L[lo:hi, x] - dn, axis=1)
                t = np.concatenate([[0], np.cumsum(d)]) - np.arange(hi - lo + 1) * 0
                score = t - (t[-1] - t) + .5 * np.abs(np.arange(lo, hi + 1) - (y + slope)) * np.abs(d).mean()
                b = lo + int(score.argmin())
                wrong = ((d[:b - lo] > 0).sum() + (d[b - lo:] < 0).sum()) / len(d)
                if wrong > .3 or b in (lo, hi):
                    break
                xs.append(x); ys.append(b); y = b
                if len(xs) >= 5:
                    slope = np.polyfit(xs[-8:], ys[-8:], 1)[0]
            if len(xs) < 9:
                continue
            m, c0 = np.polyfit(xs, ys, 1)
            if np.abs(np.polyval([m, c0], xs) - ys).mean() > 2.2 or abs(m) > 2.6:
                continue
            cols = []
            for z in (slice(max(p[0], y0 - 12), y0 - 1), slice(y0 + 1, min(q[1], y0 + 12))):
                v = A[z, 1:8].reshape(-1, 3)
                cols.append("#%02x%02x%02x" % tuple(int(round(t)) for t in v[np.abs(v - np.median(v, 0)).sum(1).argmin()]))
            side.append([round(float(c0) / H, 4), round(float(m), 3)] + cols)
        out.append(side)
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


DOWN = ('<button class="down" aria-label="Next painting"><svg viewBox="-2 -2 119 68" width="34" height="19" fill="none" stroke="currentColor" stroke-width="1" aria-hidden="true">'
        '<path vector-effect="non-scaling-stroke" d="M115 0L52 64L0 13"/></svg></button>')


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
        cards.append(f'<figure class="work{" wide" if pic["w"] > pic["h"] * 1.05 else ""}" style="--w:{fmt(size)}"><a href="#{i}" aria-label="Enlarge {title}">'
                     f'{img(pic, title, "(max-width:640px) 100vw, 50vw", len(cards) > 1)}</a><figcaption class="cap">{cap}{DOWN}</figcaption></figure>')
        data[i] = {"src": pic["src"], "w": pic["w"], "h": pic["h"], "t": html.unescape(title), "cap": cap, "bg": bg, "back": "paintings", "seams": seams(pic["im"])}
        thumbs[i] = thumb(pic["im"]); ids.append(i)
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
    strip = '<div id="strip">Preview only <a href="#paintings">Website</a><a href="#colours">Your colour options</a></div>' if PREVIEW else ""
    page = (ROOT / "template.html").read_text("utf-8")
    for k, v in {
        "NAME": name, "DESC": esc(st.get("description")), "NAV": nav, "ABOUT": body, "CV": cvh,
        "LAYOUT": "grid" if grid else "scroll", "WORKS": f'<div class="in">{"".join(cards)}</div>' if grid else "".join(cards),
        "PLIST": "".join(plist), "PROJECTS": "".join(projs), "COLOURS": sw, "STRIP": strip,
        "OG": f'<meta property="og:image" content="{esc((link(st.get("address")).rstrip("/") + "/") if link(st.get("address")) else "")}{data[groups[0][0]]["src"]}">' if groups[0] else "",
        "DATA": js({"works": data, "groups": groups, "pals": pals, "key": str(st.get("contact_key") or "").strip(), "lines": st.get("coloured_lines", False) is True, "spill": st.get("spill", True) is not False, "drift": st.get("moving_headlines", True) is not False, "name": html.unescape(name)}),
    }.items():
        page = page.replace("{{" + k + "}}", v)
    (OUT / "index.html").write_text(page, "utf-8")
    (OUT / "thumbs.js").write_text("window.THUMBS=" + js(thumbs), "utf-8")
    (OUT / ".nojekyll").write_text("")
    print(f"Built {len(groups[0])} paintings and {len(plist)} research projects.")


main()
