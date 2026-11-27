"""Shared by dataset building and runtime: background-aligned 3-frame stack."""
import cv2, numpy as np
_wins = {}
def robust_shift(A, B, ny=3, nx=4, rmin=0.2):
    """background shift A->B (content at p in A appears at p+d in B): median of block phase correlations"""
    h, w = A.shape; bh, bw = h // ny, w // nx
    if (bw, bh) not in _wins: _wins[(bw, bh)] = cv2.createHanningWindow((bw, bh), cv2.CV_32F)
    win = _wins[(bw, bh)]; S = []
    for i in range(ny):
        for j in range(nx):
            (dx, dy), r = cv2.phaseCorrelate(A[i*bh:(i+1)*bh, j*bw:(j+1)*bw].copy(), B[i*bh:(i+1)*bh, j*bw:(j+1)*bw].copy(), win)
            if r > rmin: S.append((dx, dy))
    if len(S) < 3: return 0.0, 0.0
    S = np.array(S); med = np.median(S, 0); good = np.linalg.norm(S - med, axis=1) < 3
    return float(S[good, 0].mean()), float(S[good, 1].mean())
def gray(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
def make_stack(cur, p1, p2, ds=0.5):
    """cur/p1/p2: gray float32 frames (same size). Align p1,p2 to cur by background shift; return uint8 BGR stack."""
    out = [cur]
    small = lambda g: cv2.resize(g, None, fx=ds, fy=ds, interpolation=cv2.INTER_AREA)
    sc = small(cur)
    for p in (p1, p2):
        dx, dy = robust_shift(small(p), sc)
        dx, dy = dx / ds, dy / ds
        out.append(cv2.warpAffine(p, np.float32([[1, 0, dx], [0, 1, dy]]), (cur.shape[1], cur.shape[0]), borderMode=cv2.BORDER_REPLICATE))
    return np.clip(np.stack(out, -1), 0, 255).astype(np.uint8)
def pick(times, t, lag):
    """index of the frame whose time is closest to t - lag (times ascending, seconds)"""
    return int(np.argmin(np.abs(np.asarray(times) - (t - lag))))
LAG1, LAG2 = 0.13, 0.27
