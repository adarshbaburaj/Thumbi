"""Object detection with Meta SAM 3 (facebook/sam3), running locally on the Orin GPU (no cloud, no cost).

SAM 3 takes a text prompt ("small red object") and returns every matching object as a pixel mask + box + score.
perceive.detect() uses it for the top camera: each mask becomes one object (centre = mask centroid, angle and long
axis from the mask). The text embedding is computed once and reused; the model runs in bfloat16 on CUDA.
If SAM 3 cannot load (no weights / no GPU memory), perceive falls back to colour segmentation.
"""
import time
import threading
import numpy as np

MODEL_ID = "facebook/sam3"
PROMPT = "small red object"
SCORE_MIN = 0.4
_lock = threading.Lock()
_state = {"model": None, "proc": None, "text": None, "dev": None, "dtype": None, "err": None}


def _load():
    import torch
    from transformers import Sam3Model, Sam3Processor
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    proc = Sam3Processor.from_pretrained(MODEL_ID)
    model = Sam3Model.from_pretrained(MODEL_ID, torch_dtype=dtype).to(dev).eval()
    with torch.no_grad():
        t = proc(text=PROMPT, return_tensors="pt").to(dev)
        text = {"input_ids": t["input_ids"], "attention_mask": t.get("attention_mask")}
    _state.update(model=model, proc=proc, text=text, dev=dev, dtype=dtype)


def available():
    with _lock:
        if _state["model"] is None and _state["err"] is None:
            try:
                t0 = time.time(); _load(); print(f"SAM 3 loaded on {_state['dev']} in {time.time() - t0:.0f} s", flush=True)
            except Exception as e:
                _state["err"] = f"{type(e).__name__}: {e}"
                print("SAM 3 not available, using colour segmentation:", _state["err"][:200], flush=True)
        return _state["model"] is not None


def segment(img_bgr, threshold=SCORE_MIN):
    """List of dict(mask (H,W bool), box [x0,y0,x1,y1], score) for the prompt."""
    import torch
    from PIL import Image
    if not available():
        return None
    m, proc = _state["model"], _state["proc"]
    rgb = Image.fromarray(img_bgr[:, :, ::-1].copy())
    with _lock, torch.no_grad():
        inp = proc(images=rgb, return_tensors="pt").to(_state["dev"])
        pv = inp["pixel_values"].to(_state["dtype"])
        kw = {k: v for k, v in _state["text"].items() if v is not None}
        out = m(pixel_values=pv, **kw)
        res = proc.post_process_instance_segmentation(out, threshold=threshold, mask_threshold=0.5,
                                                      target_sizes=inp.get("original_sizes").tolist())[0]
    objs = []
    for mask, box, score in zip(res["masks"], res["boxes"], res["scores"]):
        objs.append({"mask": mask.cpu().numpy().astype(bool), "box": [float(v) for v in box.float().cpu().tolist()],
                     "score": float(score)})
    return objs


if __name__ == "__main__":     # quick test on an image: python sam3_detect.py snapshots/top_newcam.jpg
    import sys, cv2
    img = cv2.imread(sys.argv[1] if len(sys.argv) > 1 else "snapshots/top_newcam.jpg")
    for i in range(3):
        t0 = time.time(); r = segment(img); dt = time.time() - t0
        print(f"run {i}: {0 if r is None else len(r)} objects in {dt:.2f} s")
    vis = img.copy()
    for o in r or []:
        vis[o["mask"]] = (0.5 * vis[o["mask"]] + [0, 127, 0]).astype(np.uint8)
        x0, y0, x1, y1 = map(int, o["box"]); cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 2)
        cv2.putText(vis, f"{o['score']:.2f}", (x0, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    cv2.imwrite("snapshots/sam3_test.jpg", vis); print("saved snapshots/sam3_test.jpg")
