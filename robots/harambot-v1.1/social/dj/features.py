"""Track corners with a forward/backward optical flow consistency check."""

import cv2 as cv
import numpy as np
from assets import frame

cv.setNumThreads(5)
prev = p0 = None
feat = []
ids = np.array([], int)
nextid = 0
for i in range(483):
    im = frame(i, cv.IMREAD_GRAYSCALE)
    m = np.full_like(im, 255)
    if i:
        props = {"winSize": (17, 17), "maxLevel": 3, "criteria": (3, 24, 0.01), "minEigThreshold": 0.00007}
        p1, ok, err = cv.calcOpticalFlowPyrLK(prev, im, p0, None, **props)
        p2, ok2, err2 = cv.calcOpticalFlowPyrLK(im, prev, p1, None, **props)
        keep = (
            ((ok & ok2).ravel() > 0)
            & (np.sum((p2 - p0) ** 2, 1) < 0.45**2)
            & (err.ravel() < 16)
            & (p1[:, 0] > 5)
            & (p1[:, 1] > 5)
            & (p1[:, 0] < 859)
            & (p1[:, 1] < 1531)
        )
        ids = ids[keep]
        p0 = p1[keep]
        for x, y in np.int32(p0):
            cv.circle(m, (x, y), 16, 0, -1)
    if i % 4 == 0 or len(ids) < 380:
        p = cv.goodFeaturesToTrack(
            im, maxCorners=max(40, 980 - len(ids)), qualityLevel=0.002, minDistance=16, mask=m, blockSize=5
        )
        if p is not None:
            p = p.reshape(-1, 2)
            p0 = np.vstack((p0, p)) if i else p
            ids = np.r_[ids, np.arange(nextid, nextid + len(p))]
            nextid += len(p)
    feat.append(np.column_stack((ids, np.full(len(ids), i), p0)))
    prev = im
tracks = np.vstack(feat)
print(f"Tracked {nextid} features over {len(feat)} frames")
np.save("tracks", tracks)
