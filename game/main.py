"""Othello vs Alpha-Beta - pygame GUI (human vs iterative-deepening alpha-beta bot)."""

import contextlib
import os
import random
import sys
import threading
import time

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import warnings

warnings.filterwarnings("ignore")
import engine as E
import pygame

# ---------------------------------------------------------------- constants
W, H = 920, 650
FPS = 60
CELL = 70
BX, BY = 48, 66  # board top-left
BOARD_PX = CELL * 8
PX = 648  # panel x
PW = W - PX - 20  # panel width
ANIM_TIME = 0.40
PLACE_FRAC = 0.25  # fraction of the animation used by the placed disc
MIN_BOT_DELAY = 0.4
PASS_MSG_TIME = 1.5
TIME_CHOICES = [0.5, 1, 2, 3]

C_BG = (232, 238, 233)
C_BOARD = (27, 107, 58)
C_BOARD_DARK = (18, 77, 41)
C_GRID = (12, 58, 31)
C_PANEL = (252, 253, 252)
C_TEXT = (28, 36, 31)
C_MUTED = (100, 112, 104)
C_ACCENT = (27, 107, 58)
C_ACCENT_HI = (38, 134, 74)
C_LINE = (214, 223, 216)
C_RING = (255, 213, 74)

BASE = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))

_fonts = {}


def font(size):
    if size not in _fonts:
        _fonts[size] = pygame.font.Font(None, size)
    return _fonts[size]


def text(surf, s, size, color, pos, anchor="topleft"):
    img = font(size).render(s, True, color)
    r = img.get_rect(**{anchor: pos})
    surf.blit(img, r)
    return r


# ---------------------------------------------------------------- discs
_disc_cache = {}


def disc_surface(color, d):
    """Shaded disc of diameter d (supersampled for smooth edges)."""
    key = (color, d)
    if key in _disc_cache:
        return _disc_cache[key]
    ss = 4
    D = d * ss
    s = pygame.Surface((D, D), pygame.SRCALPHA)
    R = D // 2
    if color == E.BLACK:
        edge, light = (10, 10, 12), (88, 90, 96)
    else:
        edge, light = (196, 198, 192), (255, 255, 252)
    hx, hy = int(R * 0.62), int(R * 0.58)  # highlight centre
    steps = 40
    for i in range(steps):
        t = i / (steps - 1)
        rad = int(R * (1 - t * 0.92))
        if rad < 1:
            break
        col = tuple(int(edge[k] + (light[k] - edge[k]) * (t**1.4)) for k in range(3))
        cx = int(R + (hx - R) * t * 0.55)
        cy = int(R + (hy - R) * t * 0.55)
        pygame.draw.circle(s, col, (cx, cy), rad)
    # restrict to the disc outline
    mask = pygame.Surface((D, D), pygame.SRCALPHA)
    pygame.draw.circle(mask, (255, 255, 255, 255), (R, R), R - ss)
    s.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
    rim = (0, 0, 0, 120) if color == E.BLACK else (120, 120, 115, 200)
    pygame.draw.circle(s, rim, (R, R), R - ss, width=ss)
    out = pygame.transform.smoothscale(s, (d, d))
    _disc_cache[key] = out
    return out


def draw_disc(surf, color, cx, cy, d, width_scale=1.0, shadow=True):
    img = disc_surface(color, d)
    w = max(1, int(d * width_scale))
    if shadow:
        sh = pygame.Surface((w + 6, d + 6), pygame.SRCALPHA)
        pygame.draw.ellipse(sh, (0, 0, 0, 55), (0, 0, w + 6, d + 6))
        surf.blit(sh, (cx - (w + 6) // 2 + 1, cy - (d + 6) // 2 + 3))
    if w != d:
        img = pygame.transform.smoothscale(img, (w, d))
    surf.blit(img, (cx - w // 2, cy - d // 2))


# ---------------------------------------------------------------- widgets
class Button:
    def __init__(self, rect, label, cb):
        self.rect, self.label, self.cb, self.enabled = (
            pygame.Rect(rect),
            label,
            cb,
            True,
        )

    def draw(self, surf, mouse):
        hover = self.enabled and self.rect.collidepoint(mouse)
        if not self.enabled:
            bg, fg = (205, 214, 207), (240, 244, 241)
        else:
            bg, fg = (C_ACCENT_HI if hover else C_ACCENT), (255, 255, 255)
        r = self.rect.move(0, -1) if hover else self.rect
        pygame.draw.rect(surf, bg, r, border_radius=10)
        text(surf, self.label, 28, fg, r.center, "center")

    def click(self, pos):
        if self.enabled and self.rect.collidepoint(pos):
            self.cb()
            return True
        return False


class Segmented:
    def __init__(self, rect, labels, selected, cb):
        self.rect, self.labels, self.sel, self.cb = (
            pygame.Rect(rect),
            labels,
            selected,
            cb,
        )
        n = len(labels)
        w = self.rect.w / n
        self.rects = [
            pygame.Rect(
                self.rect.x + round(i * w),
                self.rect.y,
                round((i + 1) * w) - round(i * w),
                self.rect.h,
            )
            for i in range(n)
        ]

    def draw(self, surf, mouse):
        pygame.draw.rect(surf, (230, 236, 231), self.rect, border_radius=9)
        for i, (r, lab) in enumerate(zip(self.rects, self.labels)):
            sel, hover = i == self.sel, r.collidepoint(mouse)
            if sel:
                pygame.draw.rect(surf, C_ACCENT, r.inflate(-4, -4), border_radius=7)
            elif hover:
                pygame.draw.rect(
                    surf, (208, 220, 211), r.inflate(-4, -4), border_radius=7
                )
            text(surf, lab, 26, (255, 255, 255) if sel else C_TEXT, r.center, "center")

    def click(self, pos):
        for i, r in enumerate(self.rects):
            if r.collidepoint(pos):
                self.cb(i)
                return True
        return False


# ---------------------------------------------------------------- app
class App:
    def __init__(self, selftest=False):
        pygame.init()
        self.selftest = selftest
        self.screen = pygame.display.set_mode((W, H))
        pygame.display.set_caption("Othello vs Alpha-Beta")
        # The window icon is cosmetic, so a missing or unreadable file is ignored.
        with contextlib.suppress(pygame.error, FileNotFoundError):
            pygame.display.set_icon(pygame.image.load(os.path.join(BASE, "icon.png")))
        self.clock = pygame.time.Clock()
        self.human = E.BLACK
        self.think_idx = 1
        self.rng = random.Random(0)
        self.running = True
        self.gid = 0
        self.undo_stack = []
        self.buttons = [
            Button((PX, 556, (PW - 10) // 2, 44), "New game", self.new_game),
            Button(
                (PX + (PW - 10) // 2 + 10, 556, (PW - 10) // 2, 44), "Undo", self.undo
            ),
        ]
        self.seg_side = Segmented(
            (PX + 4, 400, PW - 8, 36), ["Black", "White"], 0, self.set_side
        )
        self.seg_time = Segmented(
            (PX + 4, 490, PW - 8, 36), ["0.5 s", "1 s", "2 s", "3 s"], 1, self.set_time
        )
        self.new_game()

    # ------------------------------------------------------------ state
    @property
    def bot(self):
        return -self.human

    def new_game(self):
        self._cancel()
        self.board = E.Board.initial()
        self.last = None
        self.brain = None
        self.undo_stack = []
        self.anim = None
        self.message = None  # (text, until)
        self.pass_pending = False
        self.thinking = None
        self.human_ready_at = time.perf_counter() + 0.3

    def set_side(self, i):
        self.seg_side.sel = i
        self.human = E.BLACK if i == 0 else E.WHITE
        self.new_game()

    def set_time(self, i):
        self.seg_time.sel = i

    @property
    def think_time(self):
        return TIME_CHOICES[self.seg_time.sel]

    def _cancel(self):
        self.gid += 1
        if getattr(self, "thinking", None):
            self.thinking["stop"].set()
        self.thinking = None

    def undo(self):
        if not self.undo_stack:
            return
        self._cancel()
        self.board, self.last, self.brain = self.undo_stack.pop()
        self.anim = None
        self.message = None
        self.pass_pending = False
        self.human_ready_at = time.perf_counter() + 0.2

    # ------------------------------------------------------------ moves
    def do_move(self, move):
        player = self.board.to_move
        flips = self.board.flips(move)
        self.board = self.board.apply(move)
        self.last = move
        self.anim = {
            "t0": time.perf_counter(),
            "move": move,
            "flips": set(flips),
            "player": player,
        }

    def human_move(self, move):
        self.undo_stack.append((self.board, self.last, self.brain))
        self.do_move(move)

    def start_bot(self):
        gid, board, tl = self.gid, self.board, self.think_time
        th = {
            "gid": gid,
            "t0": time.perf_counter(),
            "stop": threading.Event(),
            "result": None,
        }
        self.thinking = th

        def run():
            ab = E.AlphaBeta(tl, stop=th["stop"])
            mv = ab.choose(board)
            th["result"] = (mv, dict(ab.info))

        threading.Thread(target=run, daemon=True).start()

    # ------------------------------------------------------------ update
    def animating(self):
        return (
            self.anim is not None and time.perf_counter() - self.anim["t0"] < ANIM_TIME
        )

    def status(self):
        b, now = self.board, time.perf_counter()
        if b.is_terminal() and not self.animating():
            return self.result_text(), C_ACCENT
        if self.message and now < self.message[1]:
            return self.message[0], (176, 96, 16)
        if b.to_move == self.bot:
            return "Bot is thinking" + "\u2026", C_TEXT
        return "Your turn", C_ACCENT

    def result_text(self):
        hb, bb = self.board.score()
        h, o = (hb, bb) if self.human == E.BLACK else (bb, hb)
        if h == o:
            return "Draw"
        return f"You win {h}-{o}" if h > o else f"Bot wins {o}-{h}"

    def update(self):
        now = time.perf_counter()
        if self.anim and not self.animating():
            self.anim = None
        if self.anim or self.board.is_terminal():
            return
        b = self.board
        pass_time = 0.1 if self.selftest else PASS_MSG_TIME
        # automatic pass
        if not b.legal_moves():
            if not self.pass_pending:
                who = "You must pass" if b.to_move == self.human else "Bot passes"
                self.message = (who, now + pass_time)
                self.pass_pending = True
            elif now >= self.message[1]:
                self.pass_pending = False
                self.message = None
                self.board = b.apply(None)
            return
        if b.to_move == self.human:
            if self.selftest and now >= self.human_ready_at:
                self.human_move(self.rng.choice(b.legal_moves()))
                self.human_ready_at = now + 0.05
            return
        if self.thinking is None:
            self.start_bot()
        th = self.thinking
        if th["result"] is not None and now - th["t0"] >= (
            0.05 if self.selftest else MIN_BOT_DELAY
        ):
            mv, info = th["result"]
            self.thinking = None
            if th["gid"] == self.gid and mv is not None:
                self.brain = info
                self.do_move(mv)

    def click(self, pos):
        for w in self.buttons + [self.seg_side, self.seg_time]:
            if w.click(pos):
                return
        b = self.board
        if (
            self.anim
            or b.is_terminal()
            or b.to_move != self.human
            or not b.legal_moves()
        ):
            return
        cx, cy = pos[0] - BX, pos[1] - BY
        if 0 <= cx < BOARD_PX and 0 <= cy < BOARD_PX:
            m = (cy // CELL, cx // CELL)
            if m in b.legal_moves():
                self.human_move(m)

    # ------------------------------------------------------------ drawing
    def draw_board(self, mouse):
        s = self.screen
        frame = pygame.Rect(BX - 10, BY - 10, BOARD_PX + 20, BOARD_PX + 20)
        pygame.draw.rect(s, C_BOARD_DARK, frame, border_radius=14)
        pygame.draw.rect(s, C_BOARD, (BX, BY, BOARD_PX, BOARD_PX))
        for i in range(9):
            pygame.draw.line(
                s, C_GRID, (BX + i * CELL, BY), (BX + i * CELL, BY + BOARD_PX), 2
            )
            pygame.draw.line(
                s, C_GRID, (BX, BY + i * CELL), (BX + BOARD_PX, BY + i * CELL), 2
            )
        for r in (2, 6):
            for c in (2, 6):
                pygame.draw.circle(s, C_GRID, (BX + c * CELL, BY + r * CELL), 5)
        for i in range(8):
            text(
                s,
                chr(97 + i),
                28,
                C_MUTED,
                (BX + i * CELL + CELL // 2, BY - 24),
                "center",
            )
            text(
                s,
                str(i + 1),
                28,
                C_MUTED,
                (BX - 26, BY + i * CELL + CELL // 2),
                "center",
            )

        b, now = self.board, time.perf_counter()
        human_turn = b.to_move == self.human and not b.is_terminal() and not self.anim
        legal = set(b.legal_moves()) if human_turn else set()
        hover = None
        if BX <= mouse[0] < BX + BOARD_PX and BY <= mouse[1] < BY + BOARD_PX:
            hover = ((mouse[1] - BY) // CELL, (mouse[0] - BX) // CELL)
        D = int(CELL * 0.78)
        p = None
        if self.anim:
            p = min(1.0, (now - self.anim["t0"]) / ANIM_TIME)
        for r in range(8):
            for c in range(8):
                v = b.cells[r * 8 + c]
                cx, cy = BX + c * CELL + CELL // 2, BY + r * CELL + CELL // 2
                if (r, c) in legal:
                    if hover == (r, c):
                        hl = pygame.Surface((CELL - 2, CELL - 2), pygame.SRCALPHA)
                        hl.fill((255, 255, 255, 38))
                        s.blit(hl, (BX + c * CELL + 1, BY + r * CELL + 1))
                    dot = pygame.Surface((30, 30), pygame.SRCALPHA)
                    pygame.draw.circle(
                        dot, (0, 0, 0, 80 if hover != (r, c) else 120), (15, 15), 9
                    )
                    s.blit(dot, (cx - 15, cy - 15))
                if v == E.EMPTY:
                    continue
                if self.anim and (r, c) == self.anim["move"]:
                    t = min(1.0, p / PLACE_FRAC)
                    draw_disc(s, v, cx, cy, max(2, int(D * (0.4 + 0.6 * t))))
                elif self.anim and (r, c) in self.anim["flips"]:
                    t = max(0.0, (p - PLACE_FRAC) / (1 - PLACE_FRAC))
                    import math

                    ws = abs(math.cos(math.pi * t))
                    col = -v if t < 0.5 else v
                    draw_disc(s, col, cx, cy, D, max(0.04, ws))
                else:
                    draw_disc(s, v, cx, cy, D)
        if self.last:
            r, c = self.last
            pygame.draw.circle(
                s,
                C_RING,
                (BX + c * CELL + CELL // 2, BY + r * CELL + CELL // 2),
                D // 2 + 4,
                width=3,
            )

        if b.is_terminal() and not self.animating():
            ov = pygame.Surface((BOARD_PX, 190), pygame.SRCALPHA)
            pygame.draw.rect(ov, (14, 30, 20, 205), ov.get_rect(), border_radius=18)
            s.blit(ov, (BX, BY + BOARD_PX // 2 - 95))
            text(
                s,
                self.result_text(),
                76,
                (255, 255, 255),
                (BX + BOARD_PX // 2, BY + BOARD_PX // 2 - 20),
                "center",
            )
            text(
                s,
                "Press N or click New game to play again",
                30,
                (205, 225, 210),
                (BX + BOARD_PX // 2, BY + BOARD_PX // 2 + 42),
                "center",
            )

    def draw_panel(self, mouse):
        s = self.screen
        pygame.draw.rect(s, C_PANEL, (PX - 16, 20, PW + 32, H - 40), border_radius=16)
        pygame.draw.rect(
            s, C_LINE, (PX - 16, 20, PW + 32, H - 40), width=2, border_radius=16
        )
        # title (auto-fit)
        title = "Othello vs Alpha-Beta"
        size = 40
        while font(size).size(title)[0] > PW and size > 20:
            size -= 1
        text(s, title, size, C_ACCENT, (PX + PW // 2, 48), "center")
        pygame.draw.line(s, C_LINE, (PX, 72), (PX + PW, 72), 2)

        # counts
        bk, wh = self.board.score()
        names = {
            E.BLACK: "You" if self.human == E.BLACK else "Bot",
            E.WHITE: "You" if self.human == E.WHITE else "Bot",
        }
        for i, (col, n, label) in enumerate(
            ((E.BLACK, bk, "Black"), (E.WHITE, wh, "White"))
        ):
            y = 100 + i * 36
            draw_disc(s, col, PX + 18, y, 28, shadow=False)
            text(s, f"{label} ({names[col]})", 28, C_TEXT, (PX + 42, y), "midleft")
            text(s, str(n), 40, C_TEXT, (PX + PW, y), "midright")
        pygame.draw.line(s, C_LINE, (PX, 158), (PX + PW, 158), 2)

        # status
        st, col = self.status()
        text(s, st, 34, col, (PX, 184), "midleft")

        # brain box
        box = pygame.Rect(PX, 208, PW, 168)
        pygame.draw.rect(s, (238, 244, 239), box, border_radius=12)
        text(s, "Bot's brain", 30, C_ACCENT, (box.x + 14, box.y + 20), "midleft")
        info = self.brain
        rows = [
            "Move played",
            "Depth reached",
            "Nodes searched",
            "Time used",
            "Evaluation",
        ]
        vals = ["-"] * 5
        if info:
            v = info["value"]
            ev = "WIN" if v >= E.WIN else "LOSS" if v <= -E.WIN else f"{v:+.1f}"
            vals = [
                E.move_name(info["move"]),
                str(info["depth_reached"]),
                f"{info['nodes']:,}",
                f"{info['time']:.2f} s",
                ev,
            ]
        for i, (k, v) in enumerate(zip(rows, vals)):
            y = box.y + 50 + i * 23
            text(s, k, 25, C_MUTED, (box.x + 14, y), "midleft")
            text(s, v, 27, C_TEXT, (box.right - 14, y), "midright")

        # selectors
        text(s, "You play", 26, C_MUTED, (PX + 4, 388), "midleft")
        self.seg_side.draw(s, mouse)
        text(s, "Bot think time", 26, C_MUTED, (PX + 4, 478), "midleft")
        self.seg_time.draw(s, mouse)
        self.buttons[1].enabled = bool(self.undo_stack)
        for b in self.buttons:
            b.draw(s, mouse)
        text(
            s,
            "N new game   U undo   Esc quit",
            22,
            C_MUTED,
            (PX + PW // 2, 620),
            "center",
        )

    def draw(self):
        mouse = pygame.mouse.get_pos()
        self.screen.fill(C_BG)
        self.draw_board(mouse)
        self.draw_panel(mouse)
        pygame.display.flip()

    def handle(self, ev):
        if ev.type == pygame.QUIT:
            self.running = False
        elif ev.type == pygame.KEYDOWN:
            if ev.key == pygame.K_ESCAPE:
                self.running = False
            elif ev.key == pygame.K_n:
                self.new_game()
            elif ev.key == pygame.K_u:
                self.undo()
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            self.click(ev.pos)

    def run(self):
        while self.running:
            for ev in pygame.event.get():
                self.handle(ev)
            self.update()
            self.draw()
            self.clock.tick(FPS)
        self._cancel()
        pygame.quit()

    def shot(self, name):
        os.makedirs(SHOT_DIR, exist_ok=True)
        pygame.image.save(self.screen, os.path.join(SHOT_DIR, name))


SHOT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "slide", "figures", "game"
)


def selftest():
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    app = App(selftest=True)
    TIME_CHOICES[1] = 0.1  # keep the '1 s' default label in screenshots
    app.new_game()
    shots = set()
    t_start = time.perf_counter()
    app.draw()
    app.shot("1_start.png")
    app.shots_done = 0
    while not (app.board.is_terminal() and not app.animating()):
        for ev in pygame.event.get():
            pass
        app.update()
        app.draw()
        used = 64 - app.board.cells.count(0) - 4
        if used >= 24 and app.brain and "mid" not in shots and not app.animating():
            app.shot("2_midgame.png")
            shots.add("mid")
        if app.thinking and used >= 40 and "think" not in shots:
            app.shot("3_thinking.png")
            shots.add("think")
        if app.animating() and used >= 30 and "anim" not in shots:
            time.sleep(0.15)
            app.draw()
            app.shot("4_flip_animation.png")
            shots.add("anim")
        app.clock.tick(FPS)
        if time.perf_counter() - t_start > 300:
            print("selftest timeout")
            sys.exit(1)
    time.sleep(ANIM_TIME + 0.05)
    app.update()
    app.draw()
    app.shot("5_game_over.png")
    b, w = app.board.score()
    print("selftest finished:", b, w, app.result_text(), "shots:", sorted(shots))
    assert "mid" in shots
    app._cancel()
    pygame.quit()
    sys.exit(0)


def main():
    # Sharp rendering on high-DPI Windows screens. ctypes.windll only exists on Windows.
    with contextlib.suppress(ImportError, AttributeError, OSError):
        import ctypes

        ctypes.windll.user32.SetProcessDPIAware()
    if "--selftest" in sys.argv:
        selftest()
    App().run()


if __name__ == "__main__":
    main()
