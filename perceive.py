"""Text-prompted perception: GroundingDINO box -> SAM2 mask -> PCA top-down grasp in pixels.
usage: python perceive.py <image> "green cube. blue cube." [out.jpg]
"""
import os, sys, numpy as np, torch, cv2
os.environ.setdefault("HF_HUB_OFFLINE", "1")   # weights are cached; skip network checks
from PIL import Image
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection, Sam2Processor, Sam2Model

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
DINO, SAM = "IDEA-Research/grounding-dino-base", "facebook/sam2.1-hiera-small"
_m = {}


def _load():
    if not _m:
        _m["dp"] = AutoProcessor.from_pretrained(DINO)
        _m["dm"] = AutoModelForZeroShotObjectDetection.from_pretrained(DINO).to(DEV).eval()
        _m["sp"] = Sam2Processor.from_pretrained(SAM)
        _m["sm"] = Sam2Model.from_pretrained(SAM).to(DEV).eval()
    return _m


@torch.no_grad()
def detect(img: Image.Image, prompt: str, box_thr=0.35, text_thr=0.25):
    """prompt: lower-case phrases each ending with '.', e.g. 'green cube. red cube.'"""
    m = _load()
    inp = m["dp"](images=img, text=prompt, return_tensors="pt").to(DEV)
    out = m["dm"](**inp)
    r = m["dp"].post_process_grounded_object_detection(out, inp.input_ids, threshold=box_thr, text_threshold=text_thr,
                                                       target_sizes=[img.size[::-1]])[0]
    dets = [dict(label=l, score=float(s), box=b.tolist()) for l, s, b in zip(r["text_labels"], r["scores"], r["boxes"])]
    if not dets: return []
    inp = m["sp"](images=img, input_boxes=[[d["box"] for d in dets]], return_tensors="pt").to(DEV)
    out = m["sm"](**inp, multimask_output=False)
    masks = m["sp"].post_process_masks(out.pred_masks.cpu(), inp["original_sizes"].cpu())[0][:, 0].numpy() > 0
    for d, mk in zip(dets, masks):
        d["mask"] = mk
        d.update(pca_grasp(mk))
    return dets


def pca_grasp(mask):
    """Grasp across the mask's minor axis: centre (u, v), angle of the closing direction in the image, widths in px."""
    v, u = np.nonzero(mask)
    c = np.array([u.mean(), v.mean()])
    evals, evecs = np.linalg.eigh(np.cov(np.stack([u, v])))
    minor = evecs[:, 0]                       # eigh sorts ascending: smallest variance = short side
    proj = (np.stack([u, v], 1) - c)
    return dict(center=c, angle=float(np.arctan2(minor[1], minor[0])),
                width_px=float(np.ptp(proj @ minor)), length_px=float(np.ptp(proj @ evecs[:, 1])))


def draw(img, dets):
    a = np.array(img).copy()
    for d in dets:
        col = (255, 0, 255)
        a[d["mask"]] = (0.5 * a[d["mask"]] + 0.5 * np.array(col)).astype(np.uint8)
        x0, y0, x1, y1 = map(int, d["box"]); cv2.rectangle(a, (x0, y0), (x1, y1), (255, 255, 0), 2)
        c, ang, w = d["center"], d["angle"], d["width_px"] / 2 + 15
        dvec = np.array([np.cos(ang), np.sin(ang)]) * w
        cv2.line(a, tuple((c - dvec).astype(int)), tuple((c + dvec).astype(int)), (255, 0, 0), 4)
        cv2.circle(a, tuple(c.astype(int)), 6, (255, 0, 0), -1)
        cv2.putText(a, f'{d["label"]} {d["score"]:.2f}', (x0, max(y0 - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
    return Image.fromarray(a)


if __name__ == "__main__":
    import time
    img = Image.open(sys.argv[1]).convert("RGB")
    t = time.time(); dets = detect(img, sys.argv[2]); print(f"{time.time() - t:.1f}s (incl. load)")
    t = time.time(); dets = detect(img, sys.argv[2]); print(f"{time.time() - t:.1f}s warm")
    for d in dets:
        print(f'{d["label"]:>14} {d["score"]:.2f} center={d["center"].round(0)} angle={np.degrees(d["angle"]):.0f}deg '
              f'width={d["width_px"]:.0f}px area={d["mask"].sum()}')
    draw(img, dets).save(sys.argv[3] if len(sys.argv) > 3 else "perceive_out.jpg")


HUE = {"red": (0, 8), "orange": (8, 20), "yellow": (20, 35), "green": (35, 85), "blue": (85, 125), "purple": (125, 165), "red2": (165, 180)}


def cube_color(img_rgb, mask):
    """Median hue of the saturated pixels in the mask -> colour name (OpenCV hue 0..179)."""
    hsv = cv2.cvtColor(np.asarray(img_rgb), cv2.COLOR_RGB2HSV)[mask]
    hsv = hsv[(hsv[:, 1] > 80) & (hsv[:, 2] > 60)]
    if len(hsv) < 30: return None
    h = float(np.median(hsv[:, 0]))
    name = next(k for k, (a, b) in HUE.items() if a <= h < b)
    return "red" if name == "red2" else name


def color_of_pixels(hsv_pixels):
    """OpenCV-HSV pixels -> array of colour names ('' for unsaturated / dark)."""
    h, s, v = hsv_pixels[:, 0], hsv_pixels[:, 1], hsv_pixels[:, 2]
    names = np.full(len(h), "", dtype=object)
    ok = (s > 35) & (v > 60)          # pale yellow tops are s~60 under this light; only used inside object masks
    for k, (a, b) in HUE.items():
        names[ok & (h >= a) & (h < b)] = "red" if k == "red2" else k
    return names


_yoloe = None


def object_masks_fast(img_rgb, prompt="foam cube", conf=0.05):
    """Zero-shot YOLOE-11s-seg (~15 ms on MPS). 'foam cube' @0.05: 94% recall on 166 saved frames; the stray boxes
    it adds are dropped later because they hold no saturated colour."""
    global _yoloe
    if _yoloe is None:
        from ultralytics import YOLOE
        _yoloe = YOLOE("yoloe-11s-seg.pt"); _yoloe.set_classes([prompt], _yoloe.get_text_pe([prompt]))
    img = np.asarray(img_rgb)
    r = _yoloe.predict(img[..., ::-1], conf=conf, verbose=False, device=DEV, retina_masks=True)[0]
    if r.masks is None: return []
    return [(m > .5) for m, b in zip(r.masks.data.cpu().numpy(), r.boxes.xyxy.cpu().numpy())
            if (b[2] - b[0]) * (b[3] - b[1]) < 0.2 * img.shape[0] * img.shape[1]]          # skip whole-mat / group boxes


SHADE_PAIRS = {frozenset(p) for p in (("red", "orange"), ("orange", "yellow"), ("red", "purple"), ("blue", "purple"))}


def _cube_of(mask, hsv, min_s=50):
    """One detection box/mask -> [(colour, pixel mask)]. Colour = dominant hue of its saturated pixels; real cubes have
    median S >= 53 there (pale yellow lowest), table / phone / wallet false boxes 41-44. A second colour holding >=15% of the box (>=40% if it is
    a shading neighbour of the first, see SHADE_PAIRS) is a second cube (stacked / touching) and is returned with its own pixels."""
    px = hsv[mask]; names = color_of_pixels(px)
    # clipped pixels (V>=250) lie about hue: a blown-out orange top reads H28 = yellow, which split one orange cube into
    # "yellow on orange" (12-10). Vote with unclipped pixels when enough of them are left.
    vote = px[:, 2] < 250
    if vote.sum() < 0.3 * len(px): vote[:] = True
    u, c = np.unique(names[vote & (names != "")], return_counts=True)
    out = []
    for k, n in sorted(zip(u, c), key=lambda t: -t[1]):
        sel = names == k
        first = not out
        # a hue next to the first one may just be its shaded face (orange side reads ~31% yellow): demand more
        need = 0.15 if first or frozenset((out[0][0], k)) not in SHADE_PAIRS else 0.4
        if n >= need * vote.sum() and np.median(px[sel & vote, 1]) >= min_s:
            m = np.zeros(mask.shape, bool)
            if first: m[mask] = True                              # whole box: shaded faces + glare-white top included
            else: m[mask] = sel; out[0][1][mask & m] = False        # split the shared box between the two cubes
            out.append((k, m))
    return out


def find_cubes(img_rgb, prompt=None, box_thr=0.3, min_px=600, fast=True, accept=None):
    """Every coloured cube. fast: zero-shot YOLOE boxes, one cube per box, colour = the box's dominant hue (see _cube_of).
    slow: GroundingDINO + SAM2 masks split per pixel by hue. Returns {colour: dict(center px, area px, mask)}."""
    hsv = cv2.cvtColor(np.asarray(img_rgb), cv2.COLOR_RGB2HSV)
    out = {}
    if fast:
        for m in object_masks_fast(img_rgb, prompt or "foam cube", conf=0.02):
            for col, cm in _cube_of(m, hsv):
                if accept is not None and not accept(cm): continue      # metric size check (stack.Arm.size_ok)
                area = int(cm.sum())
                if area >= min_px and area > out.get(col, {}).get("area", 0):
                    ys, xs = np.nonzero(cm)
                    out[col] = dict(center=np.array([xs.mean(), ys.mean()]), area=area, mask=cm)
        return out
    union = np.zeros(hsv.shape[:2], bool)
    for d in detect(Image.fromarray(np.asarray(img_rgb)), prompt or "cube.", box_thr=box_thr):
        x0, y0, x1, y1 = d["box"]
        if (x1 - x0) * (y1 - y0) < 0.2 * d["mask"].size: union |= d["mask"]   # skip whole-mat / group boxes
    names = np.full(hsv.shape[:2], "", dtype=object)
    names[union] = color_of_pixels(hsv[union])
    for col in set(names[union]) - {""}:
        m = (names == col).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, stats, cents = cv2.connectedComponentsWithStats(m)
        if n < 2: continue
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[i, cv2.CC_STAT_AREA] >= min_px:
            out[col] = dict(center=cents[i], area=int(stats[i, cv2.CC_STAT_AREA]), mask=lab == i)
    return out
