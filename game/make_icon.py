"""Generate icon.ico (and icon.png): black + white disc on a green rounded square."""

import io
import os
import struct

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame

HERE = os.path.dirname(os.path.abspath(__file__))
SIZES = [16, 24, 32, 48, 64, 128, 256]


def draw_icon(size=1024):
    s = pygame.Surface((size, size), pygame.SRCALPHA)
    pygame.draw.rect(s, (27, 107, 58), (0, 0, size, size), border_radius=size // 5)
    pygame.draw.rect(
        s, (18, 77, 41), (0, 0, size, size), width=size // 40, border_radius=size // 5
    )
    r = int(size * 0.2)
    for cx, cy, col, edge in (
        (0.36, 0.40, (20, 20, 20), (0, 0, 0)),
        (0.64, 0.62, (245, 245, 240), (190, 190, 185)),
    ):
        c = (int(size * cx), int(size * cy))
        pygame.draw.circle(s, (0, 0, 0, 90), (c[0] + size // 60, c[1] + size // 50), r)
        pygame.draw.circle(s, edge, c, r)
        pygame.draw.circle(s, col, c, int(r * 0.93))
    return s


def main():
    pygame.init()
    big = draw_icon(1024)
    entries = []
    for sz in SIZES:
        surf = pygame.transform.smoothscale(big, (sz, sz))
        buf = io.BytesIO()
        pygame.image.save(surf, buf, "icon.png")
        entries.append((sz, buf.getvalue()))
    out = struct.pack("<HHH", 0, 1, len(entries))
    offset = 6 + 16 * len(entries)
    blobs = b""
    for sz, data in entries:
        d = 0 if sz >= 256 else sz
        out += struct.pack("<BBBBHHII", d, d, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
        blobs += data
    with open(os.path.join(HERE, "icon.ico"), "wb") as f:
        f.write(out + blobs)
    pygame.image.save(
        pygame.transform.smoothscale(big, (256, 256)), os.path.join(HERE, "icon.png")
    )
    print("wrote icon.ico", [s for s, _ in entries])


if __name__ == "__main__":
    main()
