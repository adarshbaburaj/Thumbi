"""Round 1 policy and release evidence for the ROS worker."""
import json
import time

import cv2
import numpy as np


class DeliveryFault(RuntimeError):
    """Hold the current pose for operator review."""


def bin_centre(bin_info):
    """Centroid of the observed bin pixels; polygon fallback for older observations."""
    mask = bin_info.get("mask")
    if mask is not None:
        y, x = np.nonzero(mask)
        if len(x):
            return float(x.mean()), float(y.mean())
    moments = cv2.moments(np.asarray(bin_info["contour"], np.float32))
    if not moments["m00"]:
        raise ValueError("bin outline has no measurable area")
    return moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]


def event(kind, **fields):
    print("THUMBI_EVENT " + json.dumps({"kind": kind, "timestamp": time.time(), **fields}, default=str), flush=True)


def select_style(allowed, failed, tried):
    """Select only from the currently feasible styles."""
    order = ("vertical_1", "vertical_2") if failed < 2 else ("tilted", "low_side")
    options = [style for style in order if style in allowed]
    if not options:
        return None
    return min(options, key=lambda style: (tried.get(style, 0), order.index(style)))


def interior_mask(image, bin_info, margin=12):
    x0, y0, x1, y1 = bin_info["box"]
    height, width = image.shape[:2]
    if x0 <= 1 or y0 <= 1 or x1 >= width - 2 or y1 >= height - 2:
        raise DeliveryFault("destination bin is clipped")
    mask = np.zeros((height, width), np.uint8)
    cv2.fillPoly(mask, [np.asarray(bin_info["contour"], np.int32)], 1)
    mask = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*margin+1, 2*margin+1)))
    return mask.astype(bool)


def bin_objects(image, interior, colour):
    """Visual object evidence inside an inset of the bin outline."""
    import perceive
    import sam3_detect

    detections = sam3_detect.segment_many(image, {perceive.G1_PROMPT: perceive.G1_SAM_THRESHOLD})
    if detections is None:
        raise DeliveryFault("SAM unavailable for placement evidence")
    found = []
    for obj in detections.get(perceive.G1_PROMPT, ()):
        mask = obj["mask"].astype(bool)
        area = int(mask.sum())
        if not perceive.G1_OBJ_AREA[0] <= area <= perceive.G1_OBJ_AREA[1]:
            continue
        if np.count_nonzero(mask & interior) < .95*area:
            continue
        label, _ = perceive._lab_colour(image, mask)
        if label == colour:
            y, x = np.nonzero(mask)
            found.append((float(x.mean()), float(y.mean())))
    return found


def new_bin_object(before, after, expected, window=36):
    """Require one new detection near the measured release location."""
    new = [point for point in after if all(np.linalg.norm(np.subtract(point, old)) > 12 for old in before)]
    return len(new) == 1 and np.linalg.norm(np.subtract(new[0], expected)) <= window
