"""What exactly does the CPU reader's colour conversion do? (experiment; any interpreter with av, cv2)

    <python> experiments/throughput/swscale_table.py [OUT.npz]

The CPU readers (OpenCV's FFmpeg reader in ``ExactFrameReader``; PyAV in ``video.ExactDecoder``) hand libswscale a
yuv420p frame and ask for bgr24 at the same size. This script
1. pushes one frame that holds every (Y, U, V) value through PyAV's libswscale and tabulates the BGR it gives;
2. checks that the conversion is a function of the pixel's own Y and its chroma sample alone (nearest chroma, no
   dependence on position or neighbours) on random frames of the recordings' size;
3. checks whether the table has the form  B = clip(y[Y] + bu[U]),  G = clip(y[Y] + gu[U] + gv[V]),
   R = clip(y[Y] + rv[V])  with integer tables - the form of libswscale's own routine - and derives them;
4. encodes the all-values frame losslessly (H.264, qp 0), decodes it with OpenCV's reader and compares OpenCV's
   BGR with the table: that is OpenCV's conversion for every value, not only for the values real frames hold.
Writes the tables to OUT.npz when given.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import av
import cv2
import numpy as np

print("av", av.__version__, "libswscale", av.library_versions.get("libswscale"), "| cv2", cv2.__version__)


def all_values() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """4096 x 4096 luma and 2048 x 2048 chroma planes that hold every (Y, U, V) once."""
    ly, lx = np.mgrid[0:4096, 0:4096]
    y = (((ly % 16) << 4) | (lx % 16)).astype(np.uint8)
    cy, cx = np.mgrid[0:2048, 0:2048]
    return y, (cx // 8).astype(np.uint8), (cy // 8).astype(np.uint8)


def to_bgr(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    frame = av.VideoFrame.from_ndarray(np.concatenate([y, np.concatenate([u, v], axis=1).reshape(-1, y.shape[1])]), format="yuv420p")
    return frame.reformat(format="bgr24").to_ndarray()


y, u, v = all_values()
packed = np.concatenate([y, u.reshape(-1, 4096), v.reshape(-1, 4096)])
frame = av.VideoFrame.from_ndarray(packed, format="yuv420p")
bgr = frame.reformat(format="bgr24").to_ndarray()
table = np.zeros((256, 256, 256, 3), np.uint8)  # [Y, U, V] -> BGR
up_u, up_v = np.repeat(np.repeat(u, 2, axis=0), 2, axis=1), np.repeat(np.repeat(v, 2, axis=0), 2, axis=1)
table[y, up_u, up_v] = bgr
print("1. table of all 16,777,216 (Y, U, V) built with libswscale")

rng = np.random.default_rng(1)
worst = 0
for width, height in ((2048, 1536), (2560, 1920), (1280, 960), (96, 64)):
    ry = rng.integers(0, 256, (height, width), np.uint8)
    ru, rv = rng.integers(0, 256, (height // 2, width // 2), np.uint8), rng.integers(0, 256, (height // 2, width // 2), np.uint8)
    got = av.VideoFrame.from_ndarray(np.concatenate([ry, ru.reshape(-1, width), rv.reshape(-1, width)]), format="yuv420p") \
        .reformat(format="bgr24").to_ndarray()
    expected = table[ry, np.repeat(np.repeat(ru, 2, axis=0), 2, axis=1), np.repeat(np.repeat(rv, 2, axis=0), 2, axis=1)]
    worst = max(worst, int(np.abs(got.astype(np.int16) - expected).max()))
print(f"2. random frames of four sizes against the table (own Y, nearest chroma): largest difference {worst}")

# 3. the separable form. Where nothing is clipped, B - B' for two U values is constant over Y; derive from mid values.
big = table.astype(np.int32)
B, G, R = big[..., 0], big[..., 1], big[..., 2]
print("   B depends on V:", bool((B != B[:, :, :1]).any()), "| R depends on U:", bool((R != R[:, :1, :]).any()))
found = None
for anchor in (128, 100, 160):
    # unclipped differences: take for every U the median over Y of B[Y, U] - B[Y, anchor] where neither is 0 or 255
    def offsets(channel: np.ndarray) -> np.ndarray | None:   # channel [Y, C]
        out = np.zeros(256, np.int32)
        for c in range(256):
            ok = (channel[:, c] > 0) & (channel[:, c] < 255) & (channel[:, anchor] > 0) & (channel[:, anchor] < 255)
            if not ok.any():
                return None
            diff = np.unique(channel[ok, c] - channel[ok, anchor])
            if len(diff) != 1:
                return None
            out[c] = diff[0]
        return out
    bu, rv_t = offsets(B[:, :, 0]), offsets(R[:, 0, :])
    gu, gv = offsets(G[:, :, anchor]), offsets(G[:, anchor, :])
    if any(item is None for item in (bu, rv_t, gu, gv)):
        continue
    # y[Y] from the unclipped part of G at the anchor chroma, extended linearly where G is clipped
    base = G[:, anchor, anchor] - gu[anchor] - gv[anchor]
    found = (base, bu, gu, gv, rv_t, anchor)
    break
if found is None:
    print("3. the table does not have per-channel offsets that are constant over Y: use the full table")
else:
    base, bu, gu, gv, rv_t, anchor = found
    # the luma term where G is clipped: recover it from whichever channel is not clipped at that Y
    yterm = np.full(256, np.iinfo(np.int32).min, np.int32)
    for Y in range(256):
        for channel, off_u, off_v in ((G, gu, gv), (B, bu, np.zeros(256, np.int32)), (R, np.zeros(256, np.int32), rv_t)):
            values = channel[Y]
            ok = (values > 0) & (values < 255)
            if ok.any():
                c_u, c_v = np.argwhere(ok)[0]
                yterm[Y] = values[c_u, c_v] - off_u[c_u] - off_v[c_v]
                break
    assert (yterm > np.iinfo(np.int32).min).all()
    predicted = np.stack([np.clip(yterm[:, None, None] + bu[None, :, None] + 0 * gv[None, None, :], 0, 255),
                          np.clip(yterm[:, None, None] + gu[None, :, None] + gv[None, None, :], 0, 255),
                          np.clip(yterm[:, None, None] + rv_t[None, None, :] + 0 * gu[None, :, None], 0, 255)], axis=-1)
    wrong = int((predicted != big).any(axis=-1).sum())
    print(f"3. separable form with integer tables: {wrong} of 16,777,216 values differ"
          + ("" if wrong else " - exact") + f"; luma term {yterm[0]}..{yterm[255]}, bu {bu[0]}..{bu[255]}, gu {gu[0]}..{gu[255]}, "
          f"gv {gv[0]}..{gv[255]}, rv {rv_t[0]}..{rv_t[255]}")
    if wrong:
        found = None

# 4. OpenCV's reader on a lossless clip of the all-values frame
try:
    directory = Path(tempfile.mkdtemp())
    clip = directory / "all_values.mp4"
    container = av.open(str(clip), "w")
    stream = container.add_stream("libx264", rate=10)
    stream.width, stream.height, stream.pix_fmt = 4096, 4096, "yuv420p"
    stream.options = {"qp": "0", "preset": "ultrafast"}
    for _ in range(2):
        for packet in stream.encode(av.VideoFrame.from_ndarray(packed, format="yuv420p")):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    with av.open(str(clip)) as container:
        decoded = next(container.decode(container.streams.video[0]))
        lossless = np.array_equal(decoded.to_ndarray(), packed)
    capture = cv2.VideoCapture(str(clip))
    ok, seen = capture.read()
    capture.release()
    differing = int((seen != bgr).any(axis=-1).sum()) if ok else -1
    print(f"4. lossless clip decodes to the same planes: {lossless}; OpenCV's BGR of it differs from the table in {differing} "
          f"of 16,777,216 values" + (" - OpenCV's conversion is this table" if lossless and differing == 0 else ""))
except Exception as exc:
    print("4. could not run the OpenCV check:", type(exc).__name__, exc)

if len(sys.argv) > 1:
    arrays = {"table": table}
    if found is not None:
        arrays.update(y=yterm.astype(np.int16), bu=bu.astype(np.int16), gu=gu.astype(np.int16), gv=gv.astype(np.int16),
                      rv=rv_t.astype(np.int16))
    np.savez_compressed(sys.argv[1], **arrays)
    print("saved", sys.argv[1])
