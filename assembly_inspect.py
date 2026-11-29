#!/usr/bin/env python3
"""
Gear-assembly verification (Vinfotech CV case study 1).

Usage
-----
  python assembly_inspect.py --image test_images/test_01.png
  python assembly_inspect.py --folder test_images
  (optional) --refs reference_good  --out outputs  --csv results.csv

NOTE: the file is deliberately NOT called inspect.py. Python puts the script's
folder first on sys.path, so a local inspect.py would shadow the standard
library module `inspect` that numpy/cv2 import, and everything would crash.

Pipeline (classical CV, CPU only, no training):
  1. ALIGN   find the blue base plate, take its min-area rectangle and warp the
             image into a fixed "canonical" 1287x895 frame. This removes the
             shift and the +-5 deg rotation, so every part sits at a fixed place.
  2. NORMALISE  scale brightness so the empty plate has the reference brightness
             (handles slight lighting changes).
  3. CHECK   one rule per required component, in canonical coordinates:
               - colour-class fractions in a ring/sector  (gears, circlips, nut, pinion)
                 -> rotation invariant, because gears may be at any angle
               - masked template match with position tolerance (bolts' hex heads,
                 screws)                                   -> catches missing AND misplaced
               - circle fit with position tolerance        -> catches misplaced gears
               - mask recall against what the references agree on (bearing blocks,
                 motor plate)
             Expected positions/thresholds are learned from the reference_good images.
  4. REPORT  verdict, list of faulty parts, annotated image (green/red), table.
"""
import argparse
import csv
import glob
import os
import sys
import time

import cv2
import numpy as np

CW, CH = 1287, 895                      # canonical frame = plate size in pixels
GREEN, RED = (60, 190, 60), (40, 40, 230)
FRAC_MARGIN = 0.8                       # threshold = 0.8 * weakest reference value

# ----------------------------------------------------------------------------
# Approximate part locations in the canonical frame (seeds; refined from refs).
# ----------------------------------------------------------------------------
BOLTS = {"top-left": (60, 60), "top-right": (1227, 60),
         "bottom-left": (60, 835), "bottom-right": (1227, 835)}
BRASS_C = (343, 547)
NUT_C = (336, 549)
IDLER_C = (690, 548)
COMP_C = (812, 343)
PINION_C = (1045, 280)
CONN_C = (1048, 155)
SCREWS = {                                   # name -> (position, block)
    "Bearing block A screw 1": (710, 185),
    "Bearing block A screw 2": (897, 510),
    "Bearing block B screw 1": (610, 408),
    "Bearing block B screw 2": (770, 683),
    "Motor plate screw 1": (1130, 352),
    "Motor plate screw 2": (923, 225),
}
BLOCKS = {"Bearing block A": ((710, 185), (897, 510)),
          "Bearing block B": ((610, 408), (770, 683))}
MOTOR_POLY = np.array([(915, 205), (1110, 152), (1162, 374), (958, 416)], np.float32)


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
_yy, _xx = np.mgrid[0:CH, 0:CW]


def disc(c, r0, r1=None, a0=None, a1=None):
    """Boolean mask of a disc / annulus / annular sector (angles in deg, y down)."""
    d = np.hypot(_xx - c[0], _yy - c[1])
    m = d <= r0 if r1 is None else (d >= r0) & (d <= r1)
    if a0 is not None:
        a = np.degrees(np.arctan2(_yy - c[1], _xx - c[0])) % 360
        m &= (a >= a0) & (a <= a1)
    return m


def find_plate_quad(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (95, 50, 60), (125, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    hull = cv2.convexHull(max(cs, key=cv2.contourArea))   # hull ignores gear holes/bites
    rect = cv2.minAreaRect(hull)
    w, h = sorted(rect[1])
    if abs(w - 895) > 90 or abs(h - 1287) > 130:          # not the expected plate
        return None
    b = cv2.boxPoints(rect)
    s, d = b.sum(1), np.diff(b, axis=1).ravel()
    return np.array([b[np.argmin(s)], b[np.argmin(d)], b[np.argmax(s)], b[np.argmax(d)]], np.float32)


def align(img):
    q = find_plate_quad(img)
    if q is None:
        return None, None
    M = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [CW, 0], [CW, CH], [0, CH]]))
    return cv2.warpPerspective(img, M, (CW, CH)), M


def plate_gain(canon):
    """Median brightness of an always-empty plate patch (lower right)."""
    v = cv2.cvtColor(canon, cv2.COLOR_BGR2HSV)[..., 2]
    return float(np.median(v[720:880, 700:1200]))


def to_feats(canon, ref_gain):
    g = ref_gain / max(plate_gain(canon), 1.0)
    c = np.clip(canon.astype(np.float32) * g, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    return dict(bgr=c, gray=cv2.cvtColor(c, cv2.COLOR_BGR2GRAY),
                H=hsv[..., 0], S=hsv[..., 1], V=hsv[..., 2])


# ----------------------------------------------------------------------------
# per-feature functions (all operate on canonical-frame feature dict F)
# ----------------------------------------------------------------------------
def f_nonplate(F, c, r):                       # plate is saturated blue, parts are grey
    return float((F["S"] < 45)[disc(c, r)].mean())


def f_gear_grey(F, c, r0, r1, a0, a1):
    m = (F["S"] < 30) & (F["V"] > 120) & (F["V"] < 185)
    return float(m[disc(c, r0, r1, a0, a1)].mean())


def f_ring(F, c):                              # circlip = dark ring around the hub
    return float((F["V"][disc(c, 31, 43)] < 115).mean())


def f_nut(F):                                  # nut/washer = yellow hex around the shaft
    m = (F["H"] >= 22) & (F["H"] <= 40) & (F["S"] > 80)
    return float(m[disc(NUT_C, 24, 48)].mean())


def f_pinion(F):                               # pinion = very dark toothed gear
    m = (F["S"] < 30) & (F["V"] < 100)
    return float(m[disc(PINION_C, 45, 80)].mean())


def fit_circle(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) < 30:
        return None
    (x, y), r = cv2.minEnclosingCircle(np.column_stack([xs, ys]).astype(np.float32))
    return (x, y), r


def f_brass(F):
    m = cv2.inRange(np.dstack([F["H"], F["S"], F["V"]]), (12, 60, 100), (32, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    (x, y), r = cv2.minEnclosingCircle(max(cs, key=cv2.contourArea))
    return (x, y), r


def ring_centre(F, seed):
    fc = fit_circle((F["V"] < 115) & disc(seed, 52))
    return fc[0] if fc else None


def pinion_centre(F):
    fc = fit_circle(((F["S"] < 30) & (F["V"] < 100)) & disc(PINION_C, 95))
    return fc[0] if fc else None


def connector_feats(F):
    white = (F["S"] < 25) & (F["V"] > 185)
    win = np.zeros_like(white)
    win[110:200, 1000:1100] = True
    m = white & win
    area = int(m.sum())
    ys, xs = np.nonzero(m)
    cen = (xs.mean(), ys.mean()) if area else None
    sock = float(((F["V"] < 90) & (F["S"] < 40))[178:196, 1030:1068].mean())
    return area, cen, sock


def match_tpl(F, pos, tpls, R=24, search=30):
    """Masked normalised cross-correlation of a screw/bolt head. -> (score, (dx,dy))"""
    mask = np.zeros((2 * R + 1, 2 * R + 1), np.uint8)
    cv2.circle(mask, (R, R), R, 255, -1)
    x, y = pos
    win = F["gray"][y - R - search:y + R + search + 1, x - R - search:x + R + search + 1]
    best = (-1, (0, 0))
    for t in tpls:
        r = cv2.matchTemplate(win, t, cv2.TM_CCOEFF_NORMED, mask=mask)
        r = np.nan_to_num(r, nan=-1, posinf=-1, neginf=-1)
        _, mx, _, loc = cv2.minMaxLoc(r)
        if mx > best[0]:
            best = (mx, (loc[0] - search, loc[1] - search))
    return best


def block_mask(F):                              # grey-metal colour of a bearing block
    return (F["S"] < 40) & (F["V"] > 45) & (F["V"] < 140)


def seg_dist(P, A, B):
    A, B = np.array(A, np.float32), np.array(B, np.float32)
    AB = B - A
    t = np.clip(((_xx - A[0]) * AB[0] + (_yy - A[1]) * AB[1]) / (AB @ AB), 0, 1)
    return np.hypot(_xx - (A[0] + t * AB[0]), _yy - (A[1] + t * AB[1]))


# ----------------------------------------------------------------------------
# the reference "model" learned from reference_good/
# ----------------------------------------------------------------------------
class Model:
    def __init__(self, ref_dir):
        files = sorted(glob.glob(os.path.join(ref_dir, "*.png")) + glob.glob(os.path.join(ref_dir, "*.jpg")))
        if not files:
            sys.exit(f"No reference images found in {ref_dir}")
        canon = []
        for f in files:
            c, _ = align(cv2.imread(f))
            if c is None:
                sys.exit(f"Could not find plate in reference {f}")
            canon.append(c)
        self.gain = float(np.mean([plate_gain(c) for c in canon]))
        Fs = [to_feats(c, self.gain) for c in canon]

        R = 24
        self.screw_tpl = {n: [F["gray"][y - R:y + R + 1, x - R:x + R + 1] for F in Fs]
                          for n, (x, y) in SCREWS.items()}
        self.bolt_tpl = {n: [F["gray"][y - 40:y + 41, x - 40:x + 41] for F in Fs]
                         for n, (x, y) in BOLTS.items()}

        thr = lambda vals: FRAC_MARGIN * min(vals)
        self.t_bolt = thr([f_nonplate(F, c, 40) for F in Fs for c in BOLTS.values()])
        self.t_idler = thr([f_gear_grey(F, IDLER_C, 70, 140, 30, 150) for F in Fs])
        self.t_comp = thr([f_gear_grey(F, COMP_C, 90, 165, 180, 270) for F in Fs])
        self.t_ring = thr([f_ring(F, c) for F in Fs for c in (IDLER_C, COMP_C)])
        self.t_nut = thr([f_nut(F) for F in Fs])
        self.t_pin = thr([f_pinion(F) for F in Fs])
        self.conn_area = min(connector_feats(F)[0] for F in Fs)
        self.t_sock = thr([connector_feats(F)[2] for F in Fs])
        # expected centres = mean over references
        self.idler_c = np.mean([ring_centre(F, IDLER_C) for F in Fs], 0)
        self.comp_c = np.mean([ring_centre(F, COMP_C) for F in Fs], 0)
        self.pin_c = np.mean([pinion_centre(F) for F in Fs], 0)
        bc = [f_brass(F) for F in Fs]
        self.brass_c = np.mean([b[0] for b in bc], 0)
        self.brass_r = float(np.mean([b[1] for b in bc]))
        self.conn_c = np.mean([connector_feats(F)[1] for F in Fs], 0)

        # pixels that ALL references agree are block-grey -> expected block pixels
        agree = np.all([block_mask(F) for F in Fs], 0)
        self.block_ref = {}
        for n, (a, b) in BLOCKS.items():
            m = agree & (seg_dist(None, a, b) < 60)
            self.block_ref[n] = m
        # motor mounting plate: non-plate pixels all refs agree on, inside its polygon
        poly = np.zeros((CH, CW), np.uint8)
        cv2.fillConvexPoly(poly, MOTOR_POLY.astype(np.int32), 1)
        # right strip only, away from the compound gear / pinion teeth
        strip = poly.astype(bool) & (_xx > 1090)
        self.motor_ref = strip & np.all([F["S"] < 40 for F in Fs], 0)
        self.t_recall = 0.85


# ----------------------------------------------------------------------------
# inspection of one aligned image
# ----------------------------------------------------------------------------
def inspect_features(F, mdl):
    """Return list of dicts: name, ok, detail, shape (canonical coords)."""
    res = []

    def add(name, ok, detail, shape):
        res.append(dict(name=name, ok=bool(ok), detail=detail, shape=shape))

    TOL = 12                                    # px position tolerance (~ few mm)

    # --- corner bolts + washers
    for n, c in BOLTS.items():
        frac = f_nonplate(F, c, 40)
        # centroid of non-plate pixels in a window -> position of the bolt
        win = np.zeros((CH, CW), bool)
        win[max(c[1] - 70, 0):c[1] + 70, max(c[0] - 70, 0):c[0] + 70] = True
        m = (F["S"] < 45) & win & disc(c, 70)
        ys, xs = np.nonzero(m)
        off = np.hypot(xs.mean() - c[0], ys.mean() - c[1]) if len(xs) > 50 else 99.0
        ok = frac >= mdl.t_bolt and off <= TOL
        if frac < mdl.t_bolt:
            why = "misplaced by %.0fpx" % off if len(xs) > 400 else "missing"   # something is there, but not at the corner
        else:
            why = "misplaced by %.0fpx" % off if off > TOL else "ok"
        add(f"Corner bolt + washer ({n})", ok, why, ("circle", c, 44))

    # --- brass output gear
    bc = f_brass(F)
    if bc is None or bc[1] < 0.9 * mdl.brass_r:
        add("Large brass output gear", False, "missing", ("circle", BRASS_C, int(mdl.brass_r)))
    else:
        off = np.hypot(*(np.array(bc[0]) - mdl.brass_c))
        add("Large brass output gear", off <= TOL, "ok" if off <= TOL else "misplaced by %.0fpx" % off,
            ("circle", tuple(map(int, bc[0])), int(bc[1])))

    # --- nut + washer
    nv = f_nut(F)
    add("Washer and nut on output gear", nv >= mdl.t_nut, "ok" if nv >= mdl.t_nut else "missing",
        ("circle", NUT_C, 50))

    # --- idler gear + circlip, compound gear + circlip
    for gname, cname, seed, expc, tg, (r0, r1, a0, a1), grad in [
            ("Middle (idler) gear", "Circlip on idler gear", IDLER_C, mdl.idler_c, mdl.t_idler,
             (70, 140, 30, 150), 152),
            ("Compound gear", "Circlip on compound gear", COMP_C, mdl.comp_c, mdl.t_comp,
             (90, 165, 180, 270), 182)]:
        gv = f_gear_grey(F, seed, r0, r1, a0, a1)
        g_ok = gv >= tg
        rv = f_ring(F, seed) if g_ok else 0.0
        centre = ring_centre(F, seed) if (g_ok and rv >= mdl.t_ring) else None
        # gear position: ring fit if circlip present, otherwise the hub of the gear itself
        if not g_ok:
            add(gname, False, "missing", ("circle", tuple(map(int, expc)), grad))
        else:
            if centre is None:
                add(gname, True, "ok (position unverified: circlip absent)", ("circle", tuple(map(int, expc)), grad))
            else:
                off = float(np.hypot(*(np.array(centre) - expc)))
                add(gname, off <= TOL, "ok" if off <= TOL else "misplaced by %.0fpx" % off,
                    ("circle", tuple(map(int, centre)), grad))
        c_ok = g_ok and rv >= mdl.t_ring
        add(cname, c_ok, "ok" if c_ok else "missing", ("circle", tuple(map(int, expc)), 48))

    # --- bearing blocks (shape recall) and their screws
    for n, (a, b) in BLOCKS.items():
        ref = mdl.block_ref[n]
        recall = float(block_mask(F)[ref].mean()) if ref.sum() else 0
        ok = recall >= mdl.t_recall
        add(n, ok, "ok" if ok else ("missing" if recall < 0.3 else "misplaced/not seated (match %.0f%%)" % (100 * recall)),
            ("block", a, b))
    for n, pos in SCREWS.items():
        sc, (dx, dy) = match_tpl(F, pos, mdl.screw_tpl[n])
        off = float(np.hypot(dx, dy))
        ok = sc >= 0.55 and off <= TOL
        why = "ok" if ok else ("missing" if sc < 0.55 else "misplaced by %.0fpx" % off)
        if n.startswith("Motor"):
            nm = n
        else:
            nm = n.replace("Bearing block", "Screw on bearing block").replace(" screw ", " #")
        add(nm if not n.startswith("Motor") else "Screw on motor mounting plate #" + n[-1],
            ok, why, ("circle", pos, 28))

    # --- motor on its plate, pinion, connector
    rec = float((F["S"] < 40)[mdl.motor_ref].mean()) if mdl.motor_ref.sum() else 0
    add("Motor on mounting plate", rec >= mdl.t_recall, "ok" if rec >= mdl.t_recall else "missing/misplaced",
        ("poly", MOTOR_POLY))
    pv = f_pinion(F)
    pc = pinion_centre(F)
    if pv < mdl.t_pin or pc is None:
        add("Pinion gear on motor", False, "missing", ("circle", tuple(map(int, mdl.pin_c)), 88))
    else:
        off = float(np.hypot(*(np.array(pc) - mdl.pin_c)))
        add("Pinion gear on motor", off <= TOL, "ok" if off <= TOL else "misplaced by %.0fpx" % off,
            ("circle", tuple(map(int, pc)), 88))
    area, cen, sock = connector_feats(F)
    if area < 0.6 * mdl.conn_area or cen is None:
        add("Cable connector in motor socket", False, "missing", ("rect", (1018, 133), (1080, 198)))
    else:
        off = float(np.hypot(*(np.array(cen) - mdl.conn_c)))
        ok = off <= TOL and sock >= mdl.t_sock
        add("Cable connector in motor socket", ok,
            "ok" if ok else ("misplaced by %.0fpx" % off if off > TOL else "not seated in socket"),
            ("rect", (1018, 133), (1080, 198)))
    return res


def base_plate_entry(ok, why):
    return dict(name="Base plate", ok=ok, detail=why, shape=None)


# ----------------------------------------------------------------------------
# drawing
# ----------------------------------------------------------------------------
def pt(M_inv, p):
    v = M_inv @ np.array([p[0], p[1], 1.0])
    return (int(round(v[0] / v[2])), int(round(v[1] / v[2])))


def annotate(img, M, results):
    out = img.copy()
    Mi = np.linalg.inv(M)
    for r in results:
        col = GREEN if r["ok"] else RED
        s = r["shape"]
        th = 3 if r["ok"] else 5
        if s is None:
            continue
        if s[0] == "circle":
            cv2.circle(out, pt(Mi, s[1]), int(s[2]), col, th)
            tag = pt(Mi, (s[1][0], s[1][1] - s[2]))
        elif s[0] == "rect":
            a, b = pt(Mi, s[1]), pt(Mi, s[2])
            cv2.rectangle(out, a, b, col, th)
            tag = a
        elif s[0] == "poly":
            p = np.array([pt(Mi, q) for q in s[1]], np.int32)
            cv2.polylines(out, [p], True, col, th)
            tag = tuple(p[0])
        elif s[0] == "block":
            A, B = np.array(s[1], np.float32), np.array(s[2], np.float32)
            d = (B - A) / np.linalg.norm(B - A)
            n = np.array([-d[1], d[0]])
            L, Wd = 30, 38
            quad = [A - d * L + n * Wd, B + d * L + n * Wd, B + d * L - n * Wd, A - d * L - n * Wd]
            p = np.array([pt(Mi, q) for q in quad], np.int32)
            cv2.polylines(out, [p], True, col, th)
            tag = tuple(p[0])
        if not r["ok"]:                                    # label only the faulty parts
            label = r["name"].replace("Corner bolt + washer ", "Bolt ")
            (tw, thh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            x = int(np.clip(tag[0] - tw // 2, 4, out.shape[1] - tw - 4))
            y = int(np.clip(tag[1] - 8, thh + 4, out.shape[0] - 4))
            cv2.rectangle(out, (x - 3, y - thh - 3), (x + tw + 3, y + 5), (255, 255, 255), -1)
            cv2.putText(out, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, RED, 2, cv2.LINE_AA)
    verdict = "OK" if all(r["ok"] for r in results) else "NOT OK"
    cv2.rectangle(out, (0, 0), (260, 54), (255, 255, 255), -1)
    cv2.putText(out, verdict, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.3, GREEN if verdict == "OK" else RED, 3, cv2.LINE_AA)
    return out


# ----------------------------------------------------------------------------
# top-level
# ----------------------------------------------------------------------------
def inspect_image(path, mdl, out_dir):
    img = cv2.imread(path)
    if img is None:
        raise IOError(f"cannot read {path}")
    t0 = time.time()
    canon, M = align(img)
    if canon is None:
        results = [base_plate_entry(False, "missing or not found")]
        annotated = img.copy()
        cv2.putText(annotated, "NOT OK - base plate not found", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, RED, 3)
    else:
        F = to_feats(canon, mdl.gain)
        results = [base_plate_entry(True, "ok")] + inspect_features(F, mdl)
        annotated = annotate(img, M, [r for r in results if r["shape"]])
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(path))[0]
    cv2.imwrite(os.path.join(out_dir, base + "_annotated.png"), annotated)
    faults = [r for r in results if not r["ok"]]
    return dict(image=os.path.basename(path), verdict="OK" if not faults else "NOT OK",
                faults=faults, results=results, seconds=time.time() - t0)


def print_single(r):
    print(f"\n{r['image']}: {r['verdict']}   ({r['seconds']:.2f}s)")
    for f in r["faults"]:
        print(f"   - {f['name']}: {f['detail']}")


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description="Gear assembly verification")
    ap.add_argument("--image", help="single image to inspect")
    ap.add_argument("--folder", help="folder of images to inspect")
    ap.add_argument("--refs", default=os.path.join(here, "reference_good"), help="folder with good reference images")
    ap.add_argument("--out", default=os.path.join(here, "outputs"), help="folder for annotated images")
    ap.add_argument("--csv", help="optional CSV file for the summary")
    a = ap.parse_args()
    if not a.image and not a.folder:
        ap.error("give --image or --folder")
    mdl = Model(a.refs)
    paths = [a.image] if a.image else sorted(
        p for p in glob.glob(os.path.join(a.folder, "*")) if p.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
    if not paths:
        sys.exit('No images found to inspect')
    rows = []
    for p in paths:
        r = inspect_image(p, mdl, a.out)
        rows.append(r)
        if a.image:
            print_single(r)
    if a.folder:
        w = max(len(r["image"]) for r in rows) + 2
        print(f"\n{'Image':<{w}}{'Verdict':<9}{'Time':<7}Faults")
        print("-" * (w + 70))
        for r in rows:
            fl = "; ".join(f"{f['name']} [{f['detail']}]" for f in r["faults"]) or "-"
            print(f"{r['image']:<{w}}{r['verdict']:<9}{r['seconds']:<7.2f}{fl}")
        n_ok = sum(r["verdict"] == "OK" for r in rows)
        print(f"\n{len(rows)} images: {n_ok} OK, {len(rows) - n_ok} NOT OK. Annotated images in {a.out}")
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["image", "verdict", "faults"])
            for r in rows:
                wr.writerow([r["image"], r["verdict"], "; ".join(f"{f['name']} [{f['detail']}]" for f in r["faults"])])
    print(f"Annotated images saved to: {a.out}")


if __name__ == "__main__":
    main()
