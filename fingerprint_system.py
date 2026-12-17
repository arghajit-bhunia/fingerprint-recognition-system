"""Fingerprint restoration, enhancement and matching.
Commands: demo | restore | enroll | verify | identify | evaluate
"""
import argparse, glob, os, random, sys
import cv2
import numpy as np
from scipy.spatial import cKDTree

EXTS = (".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff")
WIDTH = 320          # every image is resized to this width
BLOCK = 16


# ---------------- 1. loading and preprocessing ----------------
def load(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        sys.exit(f"Cannot read image: {path}")
    if img.shape[1] < 150:                      # SOCOFing has a thin frame
        img = img[2:-4, 2:-4]
    scale = WIDTH / img.shape[1]
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def preprocess(img):
    """Contrast correction, finger segmentation and normalisation."""
    eq = cv2.createCLAHE(2.0, (8, 8)).apply(img).astype(np.float32)
    mean = cv2.blur(eq, (BLOCK, BLOCK))
    std = np.sqrt(np.maximum(cv2.blur(eq * eq, (BLOCK, BLOCK)) - mean * mean, 0))
    low = cv2.GaussianBlur(eq, (0, 0), 2)                  # ignore pixel noise
    spread = np.sqrt(np.maximum(cv2.blur(low * low, (25, 25))
                                - cv2.blur(low, (25, 25)) ** 2, 0))
    mask = (spread > 0.4 * np.percentile(spread, 75)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)      # keep smudges inside
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:                                           # fill internal holes
        mask = np.zeros_like(mask)
        cv2.drawContours(mask, [max(contours, key=cv2.contourArea)], -1, 1, -1)
    norm = (eq - mean) / (std + 1e-5)
    return norm * mask, mask


# ---------------- 2. ridge orientation and frequency ----------------
def orientation_field(norm, mask):
    """Ridge-normal angle per pixel, plus coherence (how reliable it is)."""
    gx = cv2.Sobel(norm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(norm, cv2.CV_32F, 0, 1, ksize=3)
    smooth = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)
    vx = smooth(2 * gx * gy, 7)
    vy = smooth(gx * gx - gy * gy, 7)
    energy = smooth(gx * gx + gy * gy, 7)
    coherence = np.sqrt(vx * vx + vy * vy) / (energy + 1e-5)
    # Restoration step: damaged areas borrow direction from reliable neighbours
    w = (coherence ** 2) * mask
    vx = smooth(vx / (energy + 1e-5) * w, 14)
    vy = smooth(vy / (energy + 1e-5) * w, 14)
    return 0.5 * np.arctan2(vx, vy), coherence * mask


def ridge_period(norm, theta, coherence):
    """Median distance in pixels between neighbouring ridges."""
    periods, (h, w), half = [], norm.shape, 24
    for y in range(half, h - half, BLOCK):
        for x in range(half, w - half, BLOCK):
            if coherence[y, x] < 0.5:
                continue
            M = cv2.getRotationMatrix2D((x, y), np.degrees(theta[y, x]), 1)
            M[:, 2] += (half - x, half - y)
            patch = cv2.warpAffine(norm, M, (2 * half, 2 * half))
            signal = patch[8:-8].mean(axis=0)
            signal -= signal.mean()
            spec = np.abs(np.fft.rfft(signal, 256))
            f = np.argmax(spec[8:64]) + 8            # periods of 4 to 32 px
            periods.append(256 / f)
    return float(np.clip(np.median(periods), 6, 18)) if periods else 9.0


# ---------------- 3. restoration and enhancement ----------------
def gabor_enhance(norm, theta, period, mask, n_angles=16):
    """Filter each pixel along its local ridge direction; this bridges gaps."""
    size = int(period * 2.5) | 1
    bank = []
    for i in range(n_angles):
        k = cv2.getGaborKernel((size, size), period * 0.5, np.pi * i / n_angles,
                               period, 0.6, 0, ktype=cv2.CV_32F)
        k -= k.mean()
        bank.append(cv2.filter2D(norm, cv2.CV_32F, k))
    idx = np.round((theta % np.pi) / np.pi * n_angles).astype(int) % n_angles
    out = np.take_along_axis(np.stack(bank), idx[None], axis=0)[0]
    return out * mask


# ---------------- 4. feature extraction ----------------
def skeletonize(binary):
    """Thin ridges to one pixel wide (Zhang-Suen algorithm)."""
    img = np.pad(binary.astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            n = [np.roll(img, (dy, dx), (0, 1)) for dy, dx in
                 ((1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1))]
            p2, p3, p4, p5, p6, p7, p8, p9 = n
            count = sum(n)
            turns = sum((n[i] == 0) & (n[(i + 1) % 8] == 1) for i in range(8))
            if step == 0:
                side = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                side = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            remove = (img == 1) & (count >= 2) & (count <= 6) & (turns == 1) & side
            if remove.any():
                img[remove] = 0
                changed = True
        if not changed:
            return img[1:-1, 1:-1].astype(bool)


def minutiae(skel, mask, theta, trusted):
    """Ridge endings (type 1) and bifurcations (type 3): crossing-number method."""
    s = skel.astype(np.int16)
    ring = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    n = [np.roll(s, (-dy, -dx), (0, 1)) for dy, dx in ring]
    cn = sum(np.abs(n[i] - n[(i + 1) % 8]) for i in range(8)) // 2
    inner = cv2.erode(mask, np.ones((21, 21), np.uint8), borderValue=0)
    valid = (s == 1) & (inner == 1) & trusted & ((cn == 1) | (cn == 3))
    pts = np.array([(x, y, theta[y, x], cn[y, x]) for y, x in zip(*np.nonzero(valid))],
                   dtype=np.float32).reshape(-1, 4)
    if len(pts) > 1:                                   # drop crowded false points
        bad = {i for pair in cKDTree(pts[:, :2]).query_pairs(8) for i in pair}
        pts = pts[[i for i in range(len(pts)) if i not in bad]]
    return pts


def process(path):
    img = load(path)
    norm, mask = preprocess(img)
    theta, coherence = orientation_field(norm, mask)
    period = ridge_period(norm, theta, coherence)
    enh = gabor_enhance(norm, theta, period, mask)
    binary = ((enh < 0) & (mask == 1))                 # ridges are dark
    skel = skeletonize(binary)
    # Do not trust minutiae where ridges were rebuilt by the computer
    trusted = cv2.GaussianBlur(coherence, (0, 0), 6) > 0.3
    pts = minutiae(skel, mask, theta, trusted)
    restored = np.where(binary, 0, 255).astype(np.uint8)
    gray = cv2.normalize(enh, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    kp, des = cv2.SIFT_create(nfeatures=600, contrastThreshold=0.02).detectAndCompute(gray, mask)
    xy = np.float32([k.pt for k in kp]).reshape(-1, 2)
    des = np.empty((0, 128), np.float32) if des is None else des
    feats = {"minutiae": pts, "xy": xy, "des": des}
    return feats, (img, restored, skel)


# ---------------- 5. matching ----------------
def match(a, b):
    """Score 0..100. Finds local matches, then keeps those that agree on
    one rotation and shift; checks how many minutiae then overlap."""
    if len(a["des"]) < 2 or len(b["des"]) < 2:
        return 0.0
    pairs = cv2.BFMatcher().knnMatch(a["des"], b["des"], k=2)
    good = [m for m, n in pairs if m.distance < 0.8 * n.distance]
    if len(good) < 4:
        return 0.0
    src = np.float32([a["xy"][m.queryIdx] for m in good])
    dst = np.float32([b["xy"][m.trainIdx] for m in good])
    cv2.setRNGSeed(0)
    T, inl = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=8)
    if T is None or not 0.8 < np.hypot(T[0, 0], T[1, 0]) < 1.25:
        return 0.0
    n_inl = len({tuple(p) for p in src[inl.ravel() == 1].round()})
    keypoint_score = min(n_inl / 30, 1.0)

    ma, mb = a["minutiae"], b["minutiae"]
    minutia_score = 0.0
    if len(ma) >= 5 and len(mb) >= 5:
        moved = ma[:, :2] @ T[:, :2].T + T[:, 2]
        dist, j = cKDTree(mb[:, :2]).query(moved, distance_upper_bound=12)
        used = {k for d, k in zip(dist, j) if np.isfinite(d)}
        minutia_score = len(used) / min(len(ma), len(mb))
    return round(100 * (0.7 * keypoint_score + 0.3 * minutia_score), 1)


# ---------------- 6. database ----------------
def images_in(folder):
    return sorted(p for p in glob.glob(os.path.join(folder, "*"))
                  if p.lower().endswith(EXTS))


def person_id(path):
    """SOCOFing: 1__M_Left_index_finger.BMP   FVC: 101_3.tif (finger 101)"""
    name = os.path.splitext(os.path.basename(path))[0]
    if "__" in name:
        for suffix in ("_CR", "_Obl", "_Zcut"):
            name = name.replace(suffix, "")
        return name
    return name.split("_")[0]


def save_template(db, name, feats):
    os.makedirs(db, exist_ok=True)
    np.savez_compressed(os.path.join(db, name + ".npz"), **feats)


def load_db(db):
    files = glob.glob(os.path.join(db, "*.npz"))
    if not files:
        sys.exit(f"Database '{db}' is empty. Run 'enroll' first.")
    return {os.path.basename(f)[:-4]: dict(np.load(f)) for f in files}


def show(path, out):
    feats, (img, restored, skel) = process(path)
    sk = cv2.cvtColor(np.where(skel, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for x, y, _, t in feats["minutiae"]:
        cv2.circle(sk, (int(x), int(y)), 4, (0, 0, 255) if t == 1 else (255, 0, 0), 1)
    panel = np.hstack([cv2.cvtColor(img, cv2.COLOR_GRAY2BGR),
                       cv2.cvtColor(restored, cv2.COLOR_GRAY2BGR), sk])
    bar = np.full((28, panel.shape[1], 3), 255, np.uint8)
    for i, label in enumerate(["Input", "Restored / enhanced", "Skeleton + minutiae"]):
        cv2.putText(bar, label, (i * img.shape[1] + 8, 20), 0, 0.6, (0, 0, 0), 1)
    cv2.imwrite(out, np.vstack([bar, panel]))
    print(f"Saved {out}  ({len(feats['minutiae'])} minutiae)")


# ---------------- 7. demo data (synthetic, no download needed) ----------------
def synthetic_finger(seed):
    rng = np.random.default_rng(seed)
    h, w = 360, 320
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    theta = np.zeros((h, w), np.float32)
    for sign in (1, -1, 1, -1):                        # random cores and deltas
        cx, cy = rng.uniform(40, w - 40), rng.uniform(40, h - 40)
        theta += sign * 0.5 * np.arctan2(y - cy, x - cx)
    theta += rng.uniform(0, np.pi)
    img = rng.standard_normal((h, w)).astype(np.float32)
    mask = np.ones((h, w), np.uint8)
    for _ in range(12):
        img = np.tanh(3 * gabor_enhance(img, theta, 10.0, mask) /
                      (np.abs(img).max() * 3 + 1e-5))
        img = img / (np.abs(img).max() + 1e-5)
    out = np.full((h, w), 230, np.uint8)
    oval = np.zeros((h, w), np.uint8)
    cv2.ellipse(oval, (w // 2, h // 2), (130, 160), 0, 0, 360, 1, -1)
    ridges = np.clip(128 + 400 * img, 30, 230).astype(np.uint8)
    out[oval == 1] = ridges[oval == 1]
    return out


def damage(img, seed):
    """Second 'impression': rotation, shift, noise, smudge and missing part."""
    rng = np.random.default_rng(seed)
    h, w = img.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-12, 12), 1)
    M[:, 2] += rng.uniform(-12, 12, 2)
    out = cv2.warpAffine(img, M, (w, h), borderValue=230).astype(np.float32)
    out = np.clip(out + rng.normal(0, 18, out.shape), 0, 255).astype(np.uint8)
    smudge = np.zeros_like(out)
    cv2.circle(smudge, (int(rng.uniform(100, 220)), int(rng.uniform(110, 250))), 35, 255, -1)
    out = np.where(smudge > 0, cv2.GaussianBlur(out, (0, 0), 4), out)
    out[:, : int(rng.uniform(40, 80))] = 230           # partial print
    return out


def demo():
    for d in ("demo_data/enroll", "demo_data/query"):
        os.makedirs(d, exist_ok=True)
    print("Creating 10 synthetic fingers ...")
    for i in range(10):
        img = synthetic_finger(i)
        cv2.imwrite(f"demo_data/enroll/{101+i}_1.png", img)
        cv2.imwrite(f"demo_data/query/{101+i}_2.png", damage(img, 100 + i))
    for p in images_in("demo_data/enroll"):
        save_template("demo_db", person_id(p), process(p)[0])
    show("demo_data/query/101_2.png", "demo_result.png")
    db, correct = load_db("demo_db"), 0
    for p in images_in("demo_data/query"):
        feats = process(p)[0]
        best = max(db, key=lambda k: match(feats, db[k]))
        score = match(feats, db[best])
        correct += best == person_id(p)
        print(f"  {os.path.basename(p)} -> {best}  score {score}")
    print(f"Identified correctly: {correct}/10")


def evaluate(enroll_dir, query_dir, threshold, limit):
    """FAR, FRR, accuracy. One enrolled image per finger."""
    enrolled = {}
    for p in images_in(enroll_dir):
        enrolled.setdefault(person_id(p), p)
    queries = [p for p in images_in(query_dir)
               if person_id(p) in enrolled and p != enrolled[person_id(p)]]
    random.seed(1)
    random.shuffle(queries)
    queries = queries[:limit]
    ids = sorted({person_id(p) for p in queries})
    if len(ids) < 2:
        sys.exit("Need query images from at least 2 enrolled fingers.")
    print(f"Testing {len(queries)} queries against {len(ids)} fingers ...")
    db = {i: process(enrolled[i])[0] for i in ids}
    genuine, impostor, rank1 = [], [], 0
    for p in queries:
        feats, true = process(p)[0], person_id(p)
        scores = {i: match(feats, t) for i, t in db.items()}
        genuine.append(scores.pop(true))
        impostor += scores.values()
        rank1 += genuine[-1] > max(scores.values())
    g, im = np.array(genuine), np.array(impostor)
    ts = np.arange(0, 100.5, 0.5)
    far = np.array([(im >= t).mean() for t in ts])
    frr = np.array([(g < t).mean() for t in ts])
    e = np.argmin(np.abs(far - frr))
    print(f"Rank-1 identification accuracy : {100*rank1/len(queries):.1f}%")
    print(f"At threshold {threshold}: FAR {100*(im >= threshold).mean():.2f}%  "
          f"FRR {100*(g < threshold).mean():.2f}%")
    print(f"Equal Error Rate about {50*(far[e]+frr[e]):.2f}% at threshold {ts[e]}")


# ---------------- command line ----------------
def main():
    ap = argparse.ArgumentParser(description="Fingerprint recognition and restoration")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("demo")
    p = sub.add_parser("restore"); p.add_argument("image"); p.add_argument("--out", default="result.png")
    p = sub.add_parser("enroll"); p.add_argument("folder"); p.add_argument("--limit", type=int, default=100)
    p.add_argument("--db", default="db")
    for name in ("verify", "identify"):
        p = sub.add_parser(name); p.add_argument("image")
        p.add_argument("--db", default="db"); p.add_argument("--threshold", type=float, default=25)
        if name == "verify":
            p.add_argument("--id", required=True)
    p = sub.add_parser("evaluate"); p.add_argument("enroll_dir"); p.add_argument("query_dir")
    p.add_argument("--threshold", type=float, default=25); p.add_argument("--limit", type=int, default=200)
    a = ap.parse_args()

    if a.cmd == "demo":
        demo()
    elif a.cmd == "restore":
        show(a.image, a.out)
    elif a.cmd == "enroll":
        done = {}
        for path in images_in(a.folder):
            done.setdefault(person_id(path), path)     # first image per finger
        if not done:
            sys.exit("No images found. Check the folder path.")
        for n, (pid, path) in enumerate(list(done.items())[:a.limit], 1):
            save_template(a.db, pid, process(path)[0])
            print(f"[{n}] enrolled {pid}")
    elif a.cmd == "verify":
        db = load_db(a.db)
        if a.id not in db:
            sys.exit(f"ID '{a.id}' is not enrolled.")
        s = match(process(a.image)[0], db[a.id])
        print(f"Score {s} -> {'VERIFIED' if s >= a.threshold else 'REJECTED'}")
    elif a.cmd == "identify":
        feats = process(a.image)[0]
        ranked = sorted(((match(feats, t), k) for k, t in load_db(a.db).items()), reverse=True)
        for s, k in ranked[:5]:
            print(f"  {k}: {s}")
        s, k = ranked[0]
        print(f"MATCH: {k}" if s >= a.threshold else "NO MATCH in database")
    elif a.cmd == "evaluate":
        evaluate(a.enroll_dir, a.query_dir, a.threshold, a.limit)


if __name__ == "__main__":
    main()
