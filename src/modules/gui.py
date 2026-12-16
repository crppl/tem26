#!/usr/bin/env python3
"""
GUI (pygame) do rhythm.py - zgodne z projektem Figma "Tem26_apka".

Uruchomienie:
    python rhythm.py --gui                 # pusty odtwarzacz; plik: File -> Open file
    python rhythm.py utwor.wav --gui       # od razu z plikiem
    python rhythm_gui.py [utwor.wav]       # to samo bezposrednio

Menu:
    File : Open file | Save output | Save output as | Close
    Edit : Edit tick sound
    Help : Help | About

Sterowanie (pelna lista: Help -> Help):
    Spacja                start / pauza            klik / przeciaganie w polu fali: wybor momentu
    + / -  lub lupy       zoom w osi poziomej      kolko myszy: przesuwanie, Ctrl+kolko: zoom
    strzalki <- / ->      -5 s / +5 s              Home: poczatek
    Ctrl+O / Ctrl+S       otworz plik / zapisz wynik
"""
import os
import sys
import threading
import time
import wave

import numpy as np

# from modules.inout import resample
from modules.analysis import analyze
from modules.inout import import_sound, write_wav, resample
# import baseline as R

try:
    import pygame
    import pygame.gfxdraw
except ImportError:
    sys.exit("Do GUI potrzebny jest pygame:  pip install pygame")

# =============================================================================
# PROJEKT (wartosci z pliku Figma)
# =============================================================================
W0, H0 = 431, 296                       # rozmiar "Okno Glowne" w jednostkach projektu
START_SCALE = 2.2

CREAM = (247, 244, 233)                 # #F7F4E9
CREAM_D = (132, 127, 108)               # #847f6c
CREAM_M = (171, 165, 140)               # #aba58c
BG = (51, 51, 51)                       # #333333 tlo okna
TITLE = (21, 21, 21)                    # #151515 pasek tytulu
G_FIELD = (234, 234, 234)               # #eaeaea pola wpisu / przyciski glowne
G_MENU = (217, 217, 217)                # #d9d9d9 elementy menu glownego
G_BTN = (155, 155, 155)                 # #9b9b9b przycisk zwykly
G_HOT = (194, 194, 194)                 # #c2c2c2
G_OFF = (84, 84, 84)                    # #545454 swiatlo zgaszone
INK = (28, 28, 26)                      # #1c1c1a
BLUE = (62, 93, 201)                    # #3E5DC9 (paleta: niebieski)
PINK = (212, 4, 99)                     # #D40463 (paleta: roz)
DOT_R, DOT_Y, DOT_G = (255, 42, 42), (246, 255, 67), (0, 255, 21)

FONTS = {
    "ui": "inter,segoeui,dejavusans,arial,liberationsans,helvetica",
    "plex": "ibmplexsans,inter,segoeui,dejavusans,arial,liberationsans,helvetica",
}

COLORS = dict(signal=BLUE, hits=PINK, light=CREAM, field=CREAM)   # stale (bez mozliwosci edycji w GUI)
TICKS = ["Ding", "Plate", "Pot", "Synth"]

# geometria okna glownego (jednostki projektu)
RECT_TITLE = (0, 0, W0, 15)
DOTS = {"green": (392, 3, 9, 9), "yellow": (404, 3, 9, 9), "red": (417, 3, 9, 9)}
MENU_Y, MENU_H, MENU_W, MENU_X0, MENU_DX = 19, 13, 46, 11, 49
LIGHT_C, LIGHT_R = (66, 72), 35
RECT_COUNTER = (144, 37, 37, 70)
RECT_INFO = (228, 37, 164, 70)
RECT_FIELD = (11, 134, 409, 119)
RECT_SCROLL = (11, 256, 409, 4)
BTN = {                                   # ikony 24x24
    "rewind": (172, 263, 24, 24), "play": (204, 263, 24, 24), "forward": (236, 263, 24, 24),
    "zoom_in": (366, 263, 24, 24), "zoom_out": (396, 263, 24, 24),
}
MENUS = [
    ("File", [("Open file", "open"), ("Save output", "save"),
              ("Save output as", "save_as"), ("Close", "close")]),
    ("Edit", [("Edit tick sound", "tick")]),
    ("Help", [("Help", "help"), ("About", "about")]),
]


def inside(r, x, y):
    return r[0] <= x < r[0] + r[2] and r[1] <= y < r[1] + r[3]


def lerp(c1, c2, t):
    return tuple(int(a + (b - a) * t) for a, b in zip(c1, c2))


def fmt_time(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


# =============================================================================
# DZWIEK: odtwarzacz, dzwieki "tick", zapis wyniku
# =============================================================================
def audio_open(freq):
    """(Re)inicjalizuje mixer. Zwraca (freq, kanaly) albo None, gdy brak urzadzenia audio."""
    try:
        if pygame.mixer.get_init():
            pygame.mixer.quit()
        pygame.mixer.init(frequency=freq, size=-16, channels=1, buffer=512)
        f, _, ch = pygame.mixer.get_init()
        return f, ch
    except pygame.error:
        return None


def tick_sound(name, sr):
    """Krotkie dzwieki do oznaczania uderzen (syntezowane w NumPy)."""
    t = np.arange(int(0.25 * sr)) / sr
    if name == "Plate":
        rng = np.random.default_rng(1)
        y = sum(a * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28)) for f, a in
                ((2800, 1.0), (3910, 0.8), (5230, 0.6), (6940, 0.5), (8800, 0.4))) * np.exp(-t * 22)
    elif name == "Pot":
        f = 90 + 90 * np.exp(-t * 14)
        y = np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t * 24)
    elif name == "Synth":
        y = (2 * ((523.25 * t) % 1.0) - 1) * np.exp(-t * 22)
        y = np.convolve(y, np.ones(4) / 4, mode="same")
    else:  # Ding
        y = np.sin(2 * np.pi * 1320 * t) * np.exp(-t * 26) + 0.4 * np.sin(2 * np.pi * 2640 * t) * np.exp(-t * 40)
    n = max(1, int(0.001 * sr))
    y[:n] *= np.linspace(0, 1, n)
    return y / (np.abs(y).max() + 1e-12)


def render_output(x, sr, onsets, weights, tick):
    """Oryginalny sygnal + dzwiek 'tick' w miejscu kazdego wykrytego uderzenia."""
    out = x / (np.abs(x).max() + 1e-12) * 0.7
    snd = tick_sound(tick, sr) * 0.6
    for t, w in zip(onsets, weights):
        i = int(t * sr)
        seg = snd[:max(0, len(out) - i)] * w
        out[i:i + len(seg)] += seg
    return np.clip(out, -1, 1)


class Player:
    """
    Odtwarzanie przez pygame.mixer.Sound (bez przewijania - przy starcie i skoku tworzymy
    Sound z fragmentu od zadanej pozycji). Pozycje liczy zegar systemowy. Bez urzadzenia
    audio dziala "po cichu" (zegar idzie dalej), zeby GUI nie przestalo dzialac.
    """

    def __init__(self, x, sr):
        info = audio_open(sr)
        self.ok = info is not None
        freq, ch = info if info else (sr, 1)
        try:
            y = resample(x, sr, freq) if freq != sr else x
        except Exception as e:
            print(e)
        y = y / (np.abs(y).max() + 1e-12) * 0.9
        pcm = (np.clip(y, -1, 1) * 32767).astype("<i2")
        if ch > 1:
            pcm = np.repeat(pcm[:, None], ch, axis=1)
        self.pcm, self.freq = pcm, freq
        self.duration = len(y) / freq
        self.pos, self.playing = 0.0, False
        self._p0 = self._t0 = 0.0
        self.channel = None

    def update(self):
        if self.playing:
            self.pos = self._p0 + (time.perf_counter() - self._t0)
            if self.pos >= self.duration:
                self.stop()
        return self.pos

    def play(self):
        if self.playing:
            return
        if self.pos >= self.duration - 0.05:
            self.pos = 0.0
        if self.ok:
            try:
                i = int(self.pos * self.freq)
                self.channel = pygame.mixer.Sound(buffer=self.pcm[i:].tobytes()).play()
            except pygame.error:
                self.channel = None
        self._p0, self._t0, self.playing = self.pos, time.perf_counter(), True

    def stop(self):
        if self.playing:
            self.pos = min(self.duration, self._p0 + (time.perf_counter() - self._t0))
            self.playing = False
            if self.channel is not None:
                self.channel.stop()

    def seek(self, t, resume=None):
        was = self.playing if resume is None else resume
        self.stop()
        self.pos = float(np.clip(t, 0.0, self.duration))
        if was:
            self.play()


class Doc:
    """Otwarty plik: sygnal, wyniki analizy, odtwarzacz i piramida min/max do rysowania fali."""
    B = 256

    def __init__(self, path, x, sr, res):
        self.path, self.x, self.sr, self.res = path, x, sr, res
        self.title = os.path.basename(path)
        self.player = Player(x, sr)
        self.dur = len(x) / sr
        self.onsets = np.asarray(res["onsets"])
        st = np.asarray(res["onset_strength"])
        ref = np.percentile(st, 90) if len(st) else 1.0
        self.onset_w = np.clip(st / (ref + 1e-9), 0.4, 1.0)
        self.beats = np.asarray(res["beats"])
        m = res["meter"]
        self.meter = m["meter"] if m else 0
        self.phase = m["phase"] if m else 0
        self.beat_w = np.array([1.0 if self.meter and (i - self.phase) % self.meter == 0 else 0.6
                                for i in range(len(self.beats))])
        n = len(x) // self.B * self.B
        blk = x[:n].reshape(-1, self.B)
        self.bmin, self.bmax = blk.min(axis=1), blk.max(axis=1)
        self.peak = float(np.abs(x).max()) + 1e-12

    def columns(self, t0, t1, w):
        """Min/max dla w kolumn (zakres czasu t0..t1) albo ('samples', i0, probki) przy duzym zblizeniu."""
        sr = self.sr
        i0 = int(np.clip(t0 * sr, 0, len(self.x) - 2))
        i1 = int(np.clip(t1 * sr, i0 + 2, len(self.x)))
        n = i1 - i0
        spp = n / w
        if spp >= 4 * self.B:                       # duzo probek na piksel: korzystamy z bloków
            j0 = i0 // self.B
            j1 = min(len(self.bmin), -(-i1 // self.B))
            e = np.linspace(0, j1 - j0, w, endpoint=False).astype(int)
            return (np.minimum.reduceat(self.bmin[j0:j1], e), np.maximum.reduceat(self.bmax[j0:j1], e))
        if spp >= 1:
            seg = self.x[i0:i1]
            e = np.minimum(np.linspace(0, n, w, endpoint=False).astype(int), n - 1)
            return np.minimum.reduceat(seg, e), np.maximum.reduceat(seg, e)
        a = max(0, i0 - 1)
        return "samples", a, self.x[a:min(len(self.x), i1 + 1)]


# =============================================================================
# POLE TEKSTOWE
# =============================================================================
class TextField:
    def __init__(self, rect, text="", maxlen=400):
        self.rect, self.text, self.maxlen = rect, text, maxlen
        self.cur = len(text)

    def set(self, s):
        self.text, self.cur = s, len(s)

    def insert(self, s):
        s = "".join(ch for ch in s if ch.isprintable())
        if s and len(self.text) + len(s) <= self.maxlen:
            self.text = self.text[:self.cur] + s + self.text[self.cur:]
            self.cur += len(s)

    def key(self, e):
        k = e.key
        ctrl = pygame.key.get_mods() & pygame.KMOD_CTRL
        if k == pygame.K_BACKSPACE and self.cur > 0:
            self.text = self.text[:self.cur - 1] + self.text[self.cur:]
            self.cur -= 1
        elif k == pygame.K_DELETE:
            self.text = self.text[:self.cur] + self.text[self.cur + 1:]
        elif k == pygame.K_LEFT:
            self.cur = max(0, self.cur - 1)
        elif k == pygame.K_RIGHT:
            self.cur = min(len(self.text), self.cur + 1)
        elif k == pygame.K_HOME:
            self.cur = 0
        elif k == pygame.K_END:
            self.cur = len(self.text)
        elif k == pygame.K_u and ctrl:
            self.set("")
        elif k == pygame.K_v and ctrl:
            try:
                if not pygame.scrap.get_init():
                    pygame.scrap.init()
                data = pygame.scrap.get(pygame.SCRAP_TEXT)
                if isinstance(data, bytes):
                    data = data.decode("utf-8", "ignore")
                self.insert((data or "").strip("\x00").splitlines()[0])
            except Exception:  # noqa: BLE001 - schowek bywa niedostepny
                pass

    def draw(self, app, focused=True, invalid=False, arrow=False):
        app.field(self.rect, self.text, self.cur if focused else None, invalid, arrow)


# =============================================================================
# OKNA DIALOGOWE
# =============================================================================
class Dialog:
    rect = (0, 0, 0, 0)
    title = ""

    def frame(self, app):
        dim = pygame.Surface(app.screen.get_size(), pygame.SRCALPHA)
        dim.fill((0, 0, 0, 150))
        app.screen.blit(dim, (0, 0))
        x, y, w, h = self.rect
        rad = round(6 * app.S)
        app.rrp(app.P(*self.rect), BG, rad, app.bw(), G_OFF)
        old = app.screen.get_clip()
        app.screen.set_clip(app.P(x, y, w, 15).clip(old))
        bw = app.bw()
        tr = app.P(x, y, w, 30)                                 # wysokosc 30: dolne rogi odciete klipem
        app.rrp(pygame.Rect(tr.x + bw, tr.y + bw, tr.w - 2 * bw, tr.h), TITLE, max(1, rad - bw))
        app.screen.set_clip(old)
        app.text(self.title, (x + 8, y, w - 30, 15), 9, (255, 255, 255), "ui", True)
        app.circle(DOT_R, app.P(x + w - 14, y + 3, 9, 9).center, 4.5 * app.S)

    def close_hit(self, lx, ly):
        x, y, w, h = self.rect
        return inside((x + w - 14, y + 3, 9, 9), lx, ly)

    def buttons(self, app, specs):
        for _, label, r, primary in specs:
            app.button(r, label, primary)


class FileDialog(Dialog):
    """Okno wgrywania pliku (Open file) i wyboru miejsca zapisu (Save output as)."""

    def __init__(self, app, mode):
        self.mode = mode
        self.title = "Open file" if mode == "open" else "Save output as"
        self.rect = (20, 30, 391, 236)
        x, y, w, h = self.rect
        self.list_rect = (x + 11, y + 58, w - 22, 130)
        self.rows = 10
        self.scroll, self.sel, self._last_click = 0, None, (0.0, -1)
        start, text = app.last_dir, ""
        if mode == "save" and app.doc:
            default = app.default_out()
            start, text = os.path.dirname(default), default
        self.dir = start
        self.field = TextField((x + 44, y + 22, w - 55, 14), text or (start.rstrip(os.sep) + os.sep))
        self.btn_ok = (x + w - 127, y + h - 34, 55, 23)
        self.btn_cancel = (x + w - 66, y + h - 34, 55, 23)
        self.refresh()

    def refresh(self):
        ents = []
        exts = (".wav", ".mp3")
        try:
            with os.scandir(self.dir) as it:
                for e in it:
                    if e.name.startswith("."):
                        continue
                    try:
                        isd = e.is_dir()
                    except OSError:
                        continue
                    if isd or e.name.lower().endswith(exts):
                        ents.append((e.name, isd))
        except OSError:
            pass
        ents.sort(key=lambda t: (not t[1], t[0].lower()))
        parent = os.path.dirname(self.dir.rstrip(os.sep))
        if parent and parent != self.dir.rstrip(os.sep):
            ents.insert(0, ("..", True))
        self.entries, self.scroll, self.sel = ents, 0, None

    def goto(self, path):
        self.dir = os.path.abspath(path)
        self.field.set(self.dir.rstrip(os.sep) + os.sep)
        self.refresh()

    def activate(self, app, idx):
        name, isd = self.entries[idx]
        path = os.path.join(self.dir, name)
        if isd:
            self.goto(path)
        else:
            self.field.set(path)
            self.commit(app)

    def commit(self, app):
        path = os.path.expanduser(self.field.text.strip())
        if os.path.isdir(path):
            self.goto(path)
        elif self.mode == "open":
            if os.path.isfile(path):
                app.dialog = None
                app.open_path(path)
            else:
                app.notify("Nie znaleziono pliku")
        else:
            if not path.lower().endswith(".wav"):
                path += ".wav"
            if not os.path.isdir(os.path.dirname(path) or "."):
                app.notify("Folder nie istnieje")
                return
            app.dialog = None
            app.save_output(path)

    def select(self, i):
        self.sel = i
        if i < self.scroll:
            self.scroll = i
        elif i >= self.scroll + self.rows:
            self.scroll = i - self.rows + 1
        name, isd = self.entries[i]
        if name != "..":
            self.field.set(os.path.join(self.dir, name) + (os.sep if isd else ""))

    def event(self, app, e):
        if e.type == pygame.KEYDOWN:
            if e.key == pygame.K_ESCAPE:
                app.dialog = None
            elif e.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self.commit(app)
            elif e.key in (pygame.K_UP, pygame.K_DOWN):
                d = -1 if e.key == pygame.K_UP else 1
                i = (self.sel if self.sel is not None else (-1 if d > 0 else 0)) + d
                if 0 <= i < len(self.entries):
                    self.select(i)
            else:
                self.field.key(e)
        elif e.type == pygame.TEXTINPUT:
            self.field.insert(e.text)
        elif e.type == pygame.MOUSEWHEEL and inside(self.list_rect, *app.mouse):
            self.scroll = int(np.clip(self.scroll - e.y * 2, 0, max(0, len(self.entries) - self.rows)))
        elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
            lx, ly = app.L(e.pos)
            if self.close_hit(lx, ly) or inside(self.btn_cancel, lx, ly):
                app.dialog = None
            elif inside(self.btn_ok, lx, ly):
                self.commit(app)
            elif inside(self.list_rect, lx, ly):
                i = self.scroll + int((ly - self.list_rect[1]) // 13)
                if 0 <= i < len(self.entries):
                    now = time.time()
                    if i == self.sel and now - self._last_click[0] < 0.45:
                        self.activate(app, i)
                    else:
                        self.select(i)
                    self._last_click = (now, i)

    def draw(self, app):
        self.frame(app)
        x, y, w, h = self.rect
        app.text("File:", (x + 11, y + 22, 32, 14), 10, CREAM, "ui")
        self.field.draw(app)
        app.text(self.dir, (x + 11, y + 40, w - 22, 12), 9, CREAM_M, "ui", tail=True)
        lr = self.list_rect
        app.rrp(app.P(*lr), G_FIELD, round(5 * app.S), app.bw(), (0, 0, 0))
        for k in range(self.rows):
            i = self.scroll + k
            if i >= len(self.entries):
                break
            name, isd = self.entries[i]
            row = (lr[0] + 1, lr[1] + 1 + k * 13, lr[2] - 7, 13)
            if i == self.sel:
                app.rrp(app.P(*row), BLUE, round(3 * app.S))
            app.text(name + ("/" if isd else ""), row, 9, CREAM if i == self.sel else INK, "plex", pad=3)
        if len(self.entries) > self.rows:
            th = lr[3] * self.rows / len(self.entries)
            ty = lr[1] + (lr[3] - th) * self.scroll / max(1, len(self.entries) - self.rows)
            app.rrp(app.P(lr[0] + lr[2] - 6, ty, 4, th), G_BTN, round(2 * app.S))
        self.buttons(app, [("ok", "Open" if self.mode == "open" else "Save", self.btn_ok, True),
                           ("cancel", "Cancel", self.btn_cancel, False)])


class TickDialog(Dialog):
    """Edit tick sound: lista rozwijana (Ding, Plate, Pot, Synth) z podgladem."""

    def __init__(self, app):
        self.title = "Edit tick sound"
        self.rect = (65, 70, 300, 150)
        x, y, w, h = self.rect
        self.value = app.tick
        self.open = False
        self.drop = (x + 60, y + 30, 200, 14)
        self.btn_ok = (x + w - 127, y + h - 34, 55, 23)
        self.btn_cancel = (x + w - 66, y + h - 34, 55, 23)

    def item_rect(self, i):
        return (self.drop[0], self.drop[1] + 14 * (i + 1), self.drop[2], 14)

    def event(self, app, e):
        if e.type == pygame.KEYDOWN:
            if e.key == pygame.K_ESCAPE:
                app.dialog = None
            elif e.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                app.tick, app.dialog = self.value, None
        elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
            lx, ly = app.L(e.pos)
            if self.close_hit(lx, ly) or inside(self.btn_cancel, lx, ly):
                app.dialog = None
            elif self.open:
                for i, name in enumerate(TICKS):
                    if inside(self.item_rect(i), lx, ly):
                        self.value = name
                        app.preview_tick(name)
                self.open = False
            elif inside(self.btn_ok, lx, ly):
                app.tick, app.dialog = self.value, None
            elif inside(self.drop, lx, ly):
                self.open = True

    def draw(self, app):
        self.frame(app)
        x, y, w, h = self.rect
        app.text("Sound:", (x + 11, y + 30, 48, 14), 10, CREAM, "ui")
        app.field(self.drop, self.value, None, False, True)
        app.text("Dźwięk znacznika uderzeń (podgląd po wyborze).", (x + 11, y + 100, w - 22, 12), 9, CREAM_M, "ui")
        self.buttons(app, [("ok", "OK", self.btn_ok, True), ("cancel", "Cancel", self.btn_cancel, False)])
        if self.open:
            first = self.item_rect(0)
            app.rrp(app.P(first[0], first[1] - 1, first[2], 14 * len(TICKS) + 2), G_FIELD, round(5 * app.S), app.bw(), (0, 0, 0))
            for i, name in enumerate(TICKS):
                r = self.item_rect(i)
                if inside(r, *app.mouse):
                    app.rrp(app.P(r[0] + 1, r[1], r[2] - 2, r[3]), G_HOT, round(3 * app.S))
                app.text(name, r, 9, (0, 0, 0), "plex", pad=4)


class TextDialog(Dialog):
    def __init__(self, title, lines, size=(361, 214)):
        self.title, self.lines = title, lines
        w, h = size
        self.rect = ((W0 - w) // 2, (H0 - h) // 2 + 8, w, h)
        x, y, w, h = self.rect
        self.btn = (x + w - 66, y + h - 34, 55, 23)

    def event(self, app, e):
        if e.type == pygame.KEYDOWN and e.key in (pygame.K_ESCAPE, pygame.K_RETURN):
            app.dialog = None
        elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
            lx, ly = app.L(e.pos)
            if self.close_hit(lx, ly) or inside(self.btn, lx, ly):
                app.dialog = None

    def draw(self, app):
        self.frame(app)
        x, y, w, h = self.rect
        for i, ln in enumerate(self.lines):
            app.text(ln, (x + 11, y + 22 + i * 14, w - 22, 14), 10, CREAM, "ui")
        self.buttons(app, [("ok", "Close", self.btn, True)])


HELP_LINES = [
    "Spacja – start / pauza (też środkowy przycisk)",
    "Klik lub przeciąganie na polu fali – wybór momentu",
    "Lupy, + / – – przybliżenie / oddalenie (tylko oś pozioma)",
    "Kółko myszy – przesuwanie widoku, Ctrl + kółko – zoom",
    "← / → – cofnij / przewiń o 5 s,  Home – początek",
    "B – światło reaguje na uderzenia / na beaty",
    "[ i ] – korekta synchronizacji światła (±10 ms)",
    "Ctrl+O – otwórz plik,  Ctrl+S – zapisz wynik",
    "Przeciągnij plik WAV na okno, aby go otworzyć",
    "Kropki na linii pod falą to wykryte uderzenia",
    "Zielona / żółta / czerwona kropka: pełny ekran / minimalizuj / zamknij",
]
ABOUT_LINES = [
    "Analiza rytmu",
    "Tempo, beaty, metrum i uderzenia z pliku WAV.",
    "Analiza: NumPy.  Interfejs i dźwięk: pygame.",
    "Interfejs wg projektu Figma „Tem26_apka”.",
]


# =============================================================================
# APLIKACJA
# =============================================================================
class App:
    def __init__(self, screen, params):
        self.screen, self.params = screen, params
        self.doc = None
        self.cfg = COLORS
        self.tick = "Ding"
        self.last_dir = os.getcwd()
        self.out_path = None
        self.dialog = None
        self.menu_open = None
        self.mode, self.sync = "onsets", 0.02
        self.flash_t, self.flash_s, self._last_pos = -10.0, 0.0, 0.0
        self.v0 = self.v1 = 0.0
        self.dragging = False
        self.sb_drag = None
        self._resume = False
        self.job = self.loading = None
        self.toast = ("", 0.0)
        self.mouse = (0, 0)
        self._fonts, self._texts, self._icons = {}, {}, {}
        self._rr, self._circ = {}, {}
        self._wkey = self._wsurf = None
        self.S, self.ox, self.oy = START_SCALE, 0, 0
        self.layout()

    # ---------- skala i rysowanie ----------
    def layout(self):
        w, h = self.screen.get_size()
        self.S = min(w / W0, h / H0)
        self.ox, self.oy = (w - W0 * self.S) / 2, (h - H0 * self.S) / 2

    def P(self, x, y, w, h):
        S = self.S
        return pygame.Rect(round(self.ox + x * S), round(self.oy + y * S), round(w * S), round(h * S))

    def L(self, pos):
        return (pos[0] - self.ox) / self.S, (pos[1] - self.oy) / self.S

    def bw(self):
        return max(1, int(self.S * 0.7))

    def rrp(self, r, fill=None, radius=4, border=0, bcol=None, surf=None):
        """Wygladzony, zaokraglony prostokat (rysowany 4x wiekszy i zmniejszany). r: pygame.Rect w pikselach."""
        w, h = max(2, r.w), max(2, r.h)
        radius = max(0, min(int(radius), min(w, h) // 2))
        key = (w, h, radius, fill, border, bcol)
        s = self._rr.get(key)
        if s is None:
            if len(self._rr) > 400:
                self._rr.clear()
            k = 4
            base = bcol if (border and bcol is not None) else fill
            if base is None:
                return
            big = pygame.Surface((w * k, h * k), pygame.SRCALPHA)
            big.fill((*base, 0))                     # ten sam RGB co krawedz: brak ciemnej obwodki po zmniejszeniu
            full = big.get_rect()
            if border and bcol is not None:
                pygame.draw.rect(big, (*bcol, 255), full, border_radius=radius * k)
                inner = full.inflate(-2 * border * k, -2 * border * k)
                pygame.draw.rect(big, (*fill, 255) if fill is not None else (*bcol, 0), inner,
                                 border_radius=max(0, radius - border) * k)
            else:
                pygame.draw.rect(big, (*fill, 255), full, border_radius=radius * k)
            s = self._rr[key] = pygame.transform.smoothscale(big, (w, h))
        (surf or self.screen).blit(s, r.topleft)

    def circle(self, color, center, r, alpha=255, surf=None):
        """Wygladzone kolo o srodku `center` (piksele) i promieniu r (px, krok 0.5)."""
        r2 = max(2, int(round(r * 2)))
        key = (r2, color)
        s = self._circ.get(key)
        D = r2 // 2 * 2 + 4
        if s is None:
            if len(self._circ) > 200:
                self._circ.clear()
            k = 4
            big = pygame.Surface((D * k, D * k), pygame.SRCALPHA)
            big.fill((*color, 0))
            pygame.draw.circle(big, (*color, 255), (D * k // 2, D * k // 2), int(r2 / 2 * k))
            s = self._circ[key] = pygame.transform.smoothscale(big, (D, D))
        s.set_alpha(alpha)
        (surf or self.screen).blit(s, (int(center[0]) - D // 2, int(center[1]) - D // 2))

    def font(self, fam, units, bold=False):
        px = max(8, int(round(units * self.S)))
        key = (fam, px, bold)
        if key not in self._fonts:
            self._fonts[key] = pygame.font.SysFont(FONTS[fam], px, bold=bold)
        return self._fonts[key]

    def render(self, f, s, color):
        key = (s, id(f), color)
        surf = self._texts.get(key)
        if surf is None:
            if len(self._texts) > 600:
                self._texts.clear()
            surf = self._texts[key] = f.render(s, True, color)
        return surf

    def text(self, s, box, size, color, fam="ui", bold=False, align="left", pad=0, tail=False):
        f = self.font(fam, size, bold)
        r = self.P(*box)
        if tail:                                    # za dlugi tekst: pokaz koncowke
            while len(s) > 4 and f.size(s)[0] > r.w:
                s = "…" + s[2:]
        surf = self.render(f, s, color)
        x = r.x + round(pad * self.S)
        if align == "center":
            x = r.centerx - surf.get_width() // 2
        elif align == "right":
            x = r.right - surf.get_width() - round(pad * self.S)
        y = r.y + (r.h - surf.get_height()) // 2
        old = self.screen.get_clip()
        self.screen.set_clip(r.clip(old))
        self.screen.blit(surf, (x, y))
        self.screen.set_clip(old)

    def button(self, rect, label, primary):
        r = self.P(*rect)
        base = G_FIELD if primary else G_BTN
        if inside(rect, *self.mouse):
            base = lerp(base, (255, 255, 255), 0.25)
        self.rrp(r, base, round(5 * self.S), self.bw(), INK)
        self.text(label, rect, 10, INK, "plex", align="center")

    def field(self, rect, text, cursor=None, invalid=False, arrow=False):
        r = self.P(*rect)
        self.rrp(r, G_FIELD, round(4 * self.S), self.bw(), DOT_R if invalid else (0, 0, 0))
        f = self.font("plex", 9)
        inner = pygame.Rect(r.x + round(3 * self.S), r.y, r.w - round((20 if arrow else 6) * self.S), r.h)
        off = 0
        if cursor is not None:
            off = max(0, f.size(text[:cursor])[0] - inner.w + 3)
        old = self.screen.get_clip()
        self.screen.set_clip(inner.clip(old))
        if text:
            surf = self.render(f, text, (0, 0, 0))
            self.screen.blit(surf, (inner.x - off, r.y + (r.h - surf.get_height()) // 2))
        if cursor is not None and int(time.time() * 2) % 2 == 0:
            cx = inner.x - off + f.size(text[:cursor])[0]
            pygame.draw.line(self.screen, (0, 0, 0), (cx, r.y + 2), (cx, r.bottom - 2), max(1, int(self.S * 0.6)))
        self.screen.set_clip(old)
        if arrow:                                   # strzalka listy rozwijanej ("Tick box")
            a = self.P(rect[0] + rect[2] - 13, rect[1] + 1, 12, 12)
            self.rrp(a, G_MENU, round(3 * self.S))
            cx, cy, s = a.centerx, a.centery, 3.2 * self.S
            tri = [(round(cx - s), round(cy - s * 0.5)), (round(cx + s), round(cy - s * 0.5)), (cx, round(cy + s * 0.7))]
            pygame.gfxdraw.filled_polygon(self.screen, tri, (0, 0, 0))
            pygame.gfxdraw.aapolygon(self.screen, tri, (0, 0, 0))

    def icon(self, name, rect, color=CREAM):
        r = self.P(*rect)
        if inside(rect, *self.mouse) and not self.dialog:
            self.rrp(r, G_OFF, round(6 * self.S))
        key = (name, color, r.w)
        surf = self._icons.get(key)
        if surf is None:                            # rysowane 4x wieksze i zmniejszane (gladkie krawedzie)
            k, big = 4, pygame.Surface((96, 96), pygame.SRCALPHA)
            Q = lambda pts: [(a * k, b * k) for a, b in pts]
            if name == "play":
                pygame.draw.polygon(big, color, Q([(8, 5), (8, 19), (19, 12)]))
            elif name == "pause":
                pygame.draw.rect(big, color, (6 * k, 5 * k, 4 * k, 14 * k))
                pygame.draw.rect(big, color, (14 * k, 5 * k, 4 * k, 14 * k))
            elif name == "rewind":
                pygame.draw.polygon(big, color, Q([(11, 18), (11, 6), (2.5, 12)]))
                pygame.draw.polygon(big, color, Q([(11.5, 12), (20, 18), (20, 6)]))
            elif name == "forward":
                pygame.draw.polygon(big, color, Q([(4, 18), (12.5, 12), (4, 6)]))
                pygame.draw.polygon(big, color, Q([(13, 6), (13, 18), (21.5, 12)]))
            else:                                   # lupy
                pygame.draw.circle(big, color, (10 * k, 10 * k), int(6 * k), int(1.8 * k))
                pygame.draw.line(big, color, (14.5 * k, 14.5 * k), (20.5 * k, 20.5 * k), int(2.2 * k))
                pygame.draw.line(big, color, (7 * k, 10 * k), (13 * k, 10 * k), int(1.6 * k))
                if name == "zoom_in":
                    pygame.draw.line(big, color, (10 * k, 7 * k), (10 * k, 13 * k), int(1.6 * k))
            surf = self._icons[key] = pygame.transform.smoothscale(big, (r.w, r.w))
        self.screen.blit(surf, r.topleft)

    def notify(self, s):
        self.toast = (s, time.time() + 3.5)

    # ---------- dokument ----------
    def default_out(self):
        return os.path.splitext(self.doc.path)[0] + "_ticks.wav"

    def open_path(self, path):
        path = os.path.abspath(os.path.expanduser(path))
        if not os.path.isfile(path):
            return self.notify("Nie znaleziono pliku")
        if self.job is not None:
            return self.notify("Trwa analiza poprzedniego pliku")
        self.close_doc()
        self.last_dir = os.path.dirname(path)
        self.loading, job = os.path.basename(path), {}
        self.job = job
        p = self.params

        def work():
            try:
                x, sr = import_sound(path)
                job["ok"] = (path, x, sr, analyze(x, sr, p["sr"], p["nfft"], p["hop"], gamma=p["gamma"]))
            except (wave.Error, EOFError):
                job["err"] = "to nie jest poprawny plik WAV (PCM)"
            except Exception as ex:  # noqa: BLE001 - pokazujemy uzytkownikowi powod
                import traceback
                job["err"] = f"{type(ex).__name__}: {ex}"
                print(ex)
                print(traceback.format_exc())

        threading.Thread(target=work, daemon=True).start()

    def close_doc(self):
        if self.doc:
            self.doc.player.stop()
        self.doc, self._wkey = None, None
        self.v0 = self.v1 = 0.0

    def save_output(self, path=None):
        if not self.doc:
            return self.notify("Najpierw otwórz plik")
        path = path or self.out_path or self.default_out()
        d = self.doc
        try:
            write_wav(path, render_output(d.x, d.sr, d.onsets, d.onset_w, self.tick), d.sr)
            self.out_path = path
            self.notify("Zapisano: " + os.path.basename(path))
        except OSError as ex:
            self.notify(f"Błąd zapisu: {ex.strerror or ex}")

    def preview_tick(self, name):
        if not pygame.mixer.get_init() and audio_open(44100) is None:
            return
        freq, _, ch = pygame.mixer.get_init()
        pcm = (tick_sound(name, freq) * 0.6 * 32767).astype("<i2")
        if ch > 1:
            pcm = np.repeat(pcm[:, None], ch, axis=1)
        try:
            pygame.mixer.Sound(buffer=pcm.tobytes()).play()
        except pygame.error:
            pass

    # ---------- widok (zoom tylko w osi poziomej) ----------
    def set_view(self, v0, length):
        d = self.doc
        length = min(length, d.dur)
        self.v0 = float(np.clip(v0, 0, d.dur - length))
        self.v1 = self.v0 + length

    def zoom(self, factor, center=None):
        d = self.doc
        if not d:
            return
        L = self.v1 - self.v0
        pos = d.player.pos
        c = center if center is not None else (pos if self.v0 <= pos <= self.v1 else (self.v0 + self.v1) / 2)
        newL = float(np.clip(L / factor, min(0.05, d.dur), d.dur))
        self.set_view(c - (c - self.v0) / L * newL, newL)

    def t_from_x(self, lx):
        f = RECT_FIELD
        return self.v0 + float(np.clip((lx - f[0]) / f[2], 0, 1)) * (self.v1 - self.v0)

    # ---------- menu ----------
    def do(self, action):
        self.menu_open = None
        if action == "open":
            self.dialog = FileDialog(self, "open")
        elif action == "save":
            self.save_output()
        elif action == "save_as":
            if self.doc:
                self.dialog = FileDialog(self, "save")
            else:
                self.notify("Najpierw otwórz plik")
        elif action == "close":
            self.close_doc()
        elif action == "tick":
            self.dialog = TickDialog(self)
        elif action == "help":
            self.dialog = TextDialog("Help", HELP_LINES)
        elif action == "about":
            self.dialog = TextDialog("About", ABOUT_LINES, (300, 120))

    def menu_item_rect(self, i):
        return (MENU_X0 + MENU_DX * i, MENU_Y, MENU_W, MENU_H)

    def drop_rects(self, i):
        f = self.font("plex", 9)
        items = MENUS[i][1]
        w = max(65, int(max(f.size(t)[0] for t, _ in items) / self.S) + 10)
        x = MENU_X0 + MENU_DX * i
        return [((x, MENU_Y + MENU_H + 3 + 13 * j, w, 13), act, t) for j, (t, act) in enumerate(items)]

    # ---------- zdarzenia ----------
    def handle(self, e):
        if e.type == pygame.QUIT:
            return False
        if e.type == pygame.VIDEORESIZE:
            self.screen = pygame.display.get_surface()
            self.layout()
            return True
        if e.type == pygame.DROPFILE:
            self.dialog = None
            self.open_path(e.file)
            return True
        if self.dialog:
            self.dialog.event(self, e)
            return True
        d = self.doc
        p = d.player if d else None
        if e.type == pygame.KEYDOWN:
            ctrl = pygame.key.get_mods() & pygame.KMOD_CTRL
            if ctrl and e.key == pygame.K_o:
                self.do("open")
            elif ctrl and e.key == pygame.K_s:
                self.do("save")
            elif e.key == pygame.K_ESCAPE:
                self.menu_open = None
            elif d:
                if e.key == pygame.K_SPACE:
                    self.toggle()
                elif e.key == pygame.K_HOME:
                    p.seek(0.0)
                    self.reset_triggers()
                elif e.key in (pygame.K_LEFT, pygame.K_RIGHT):
                    p.seek(p.update() + (5 if e.key == pygame.K_RIGHT else -5))
                    self.reset_triggers()
                elif e.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    self.zoom(2)
                elif e.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    self.zoom(0.5)
                elif e.key == pygame.K_b:
                    self.mode = "beats" if self.mode == "onsets" else "onsets"
                    self.notify("Światło: " + ("beaty" if self.mode == "beats" else "uderzenia"))
                elif e.key in (pygame.K_LEFTBRACKET, pygame.K_RIGHTBRACKET):
                    step = 0.01 if e.key == pygame.K_RIGHTBRACKET else -0.01
                    self.sync = float(np.clip(self.sync + step, -0.2, 0.3))
                    self.notify(f"Korekta synchronizacji: {self.sync * 1000:+.0f} ms")
                    self.reset_triggers()
        elif e.type == pygame.MOUSEWHEEL and d:
            lx, ly = self.L(pygame.mouse.get_pos())
            if pygame.key.get_mods() & pygame.KMOD_CTRL:
                self.zoom(1.25 ** e.y, self.t_from_x(lx) if inside(RECT_FIELD, lx, ly) else None)
            else:
                L = self.v1 - self.v0
                self.set_view(self.v0 - (e.y + e.x) * 0.1 * L, L)
        elif e.type == pygame.MOUSEMOTION:
            lx, ly = self.L(e.pos)
            if self.menu_open is not None:
                for i in range(len(MENUS)):
                    if inside(self.menu_item_rect(i), lx, ly):
                        self.menu_open = i
            if self.dragging and d:
                p.pos = self.t_from_x(lx)
            elif self.sb_drag is not None and d:
                f = RECT_SCROLL
                self.set_view((lx - self.sb_drag - f[0]) / f[2] * d.dur, self.v1 - self.v0)
        elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
            self.click(*self.L(e.pos))
        elif e.type == pygame.MOUSEBUTTONUP and e.button == 1:
            self.sb_drag = None
            if self.dragging and d:
                self.dragging = False
                p.seek(self.t_from_x(self.L(e.pos)[0]), resume=self._resume)
                self.reset_triggers()
        return True

    def toggle(self):
        p = self.doc.player
        p.stop() if p.playing else p.play()
        self.reset_triggers()

    def reset_triggers(self):
        if self.doc:
            self._last_pos = self.doc.player.pos - self.sync

    def click(self, lx, ly):
        d = self.doc
        if inside(DOTS["red"], lx, ly):             # kropki na pasku tytulu
            pygame.event.post(pygame.event.Event(pygame.QUIT))
            return
        if inside(DOTS["yellow"], lx, ly):
            pygame.display.iconify()
            return
        if inside(DOTS["green"], lx, ly):
            try:
                pygame.display.toggle_fullscreen()
            except pygame.error:
                pass
            return
        if self.menu_open is not None:              # otwarte menu
            for r, act, _ in self.drop_rects(self.menu_open):
                if inside(r, lx, ly):
                    return self.do(act)
            for i in range(len(MENUS)):
                if inside(self.menu_item_rect(i), lx, ly):
                    self.menu_open = None if self.menu_open == i else i
                    return
            self.menu_open = None
            return
        for i in range(len(MENUS)):
            if inside(self.menu_item_rect(i), lx, ly):
                self.menu_open = i
                return
        if not d:
            return
        p = d.player
        sb = (RECT_SCROLL[0], RECT_SCROLL[1] - 2, RECT_SCROLL[2], RECT_SCROLL[3] + 4)
        if inside(BTN["play"], lx, ly):
            self.toggle()
        elif inside(BTN["rewind"], lx, ly):
            p.seek(p.update() - 5)
            self.reset_triggers()
        elif inside(BTN["forward"], lx, ly):
            p.seek(p.update() + 5)
            self.reset_triggers()
        elif inside(BTN["zoom_in"], lx, ly):
            self.zoom(2)
        elif inside(BTN["zoom_out"], lx, ly):
            self.zoom(0.5)
        elif inside(sb, lx, ly) and self.v1 - self.v0 < d.dur * 0.999:
            f, L = RECT_SCROLL, self.v1 - self.v0
            tx, tw = f[0] + self.v0 / d.dur * f[2], max(8, L / d.dur * f[2])
            if tx <= lx <= tx + tw:
                self.sb_drag = lx - tx
            else:
                self.set_view((lx - f[0]) / f[2] * d.dur - L / 2, L)
        elif inside(RECT_FIELD, lx, ly):
            self.dragging, self._resume = True, p.playing
            p.seek(self.t_from_x(lx), resume=False)

    # ---------- logika ----------
    def update(self):
        if self.job is not None and ("ok" in self.job or "err" in self.job):
            job, self.job, self.loading = self.job, None, None
            if "ok" in job:
                path, x, sr, res = job["ok"]
                self.doc = Doc(path, x, sr, res)
                self.set_view(0.0, self.doc.dur)
                self._wkey = None
                self.reset_triggers()
                self.notify("Wczytano: " + self.doc.title)
            else:
                self.notify("Nie można wczytać: " + job["err"])
        d = self.doc
        if not d:
            return
        pos = d.player.update()
        if not (d.player.playing and not self.dragging):
            return
        eff = pos - self.sync
        times, w = (d.onsets, d.onset_w) if self.mode == "onsets" else (d.beats, d.beat_w)
        i0 = np.searchsorted(times, self._last_pos, side="right")
        i1 = np.searchsorted(times, eff, side="right")
        if i1 > i0:
            self.flash_t, self.flash_s = time.perf_counter(), float(w[i0:i1].max())
        self._last_pos = eff
        L = self.v1 - self.v0                       # po zblizeniu widok podaza za odtwarzaniem
        if L < d.dur * 0.999 and not (self.v0 <= pos <= self.v1 - 0.03 * L):
            self.set_view(pos - 0.1 * L, L)

    def flash_level(self):
        return self.flash_s * float(np.exp(-(time.perf_counter() - self.flash_t) / 0.09))

    def beat_position(self):
        d = self.doc
        if not d or not d.meter or len(d.beats) == 0:
            return None
        i = int(np.searchsorted(d.beats, d.player.pos, side="right")) - 1
        return None if i < 0 else (i - d.phase) % d.meter + 1

    # ---------- rysowanie ----------
    def draw(self):
        scr, d = self.screen, self.doc
        self.mouse = self.L(pygame.mouse.get_pos())
        scr.fill(BG)
        pygame.draw.rect(scr, TITLE, self.P(*RECT_TITLE))
        self.text("Analiza rytmu" + (f" — {d.title}" if d else ""), (5, 0, 320, 15), 9, (255, 255, 255), "ui", True)
        for name, col in (("green", DOT_G), ("yellow", DOT_Y), ("red", DOT_R)):
            self.circle(col, self.P(*DOTS[name]).center, 4.5 * self.S)
        self.draw_light()
        self.draw_info()
        self.draw_field()
        self.draw_transport()
        self.draw_menu()
        if time.time() < self.toast[1]:
            self.text(self.toast[0], (230, MENU_Y, 190, MENU_H), 9, CREAM_M, "ui", align="right")
        if self.dialog:
            self.dialog.draw(self)

    def draw_light(self):
        I = self.flash_level() if self.doc else 0.0
        c = self.P(LIGHT_C[0], LIGHT_C[1], 0, 0).topleft
        r = LIGHT_R * self.S
        if I > 0.02:                                # poswiata: trzy polprzezroczyste kregi
            for rr, a in ((r + 22 * self.S, 28), (r + 13 * self.S, 55), (r + 6 * self.S, 90)):
                self.circle(self.cfg["light"], c, rr, int(a * min(1.0, I)))
        self.circle(G_OFF, c, r)
        if I > 0.01:                                # swiatlo zapalone = jasny krag z alfa zaleznym od jasnosci
            self.circle(self.cfg["light"], c, r, int(255 * min(1.0, I)))

    def draw_info(self):
        d = self.doc
        n = self.beat_position()
        a = "–" if n is None else str(n)
        b = str(d.meter) if d and d.meter else "–"
        self.text(f"{a} / {b}", RECT_COUNTER, 12, CREAM, "ui")
        x, y, w, h = RECT_INFO
        if d:
            lines = [f"Tytuł: {d.title}", f"Tempo: {d.res['bpm']:.1f} bpm",
                     f"Metrum: {d.meter}/4" if d.meter else "Metrum: ?",
                     f"Uderzenia: {len(d.onsets)}   Beaty: {len(d.beats)}"]
        elif self.loading:
            lines = ["Analizuję plik", self.loading + "." * (1 + int(time.time() * 3) % 3), "", ""]
        else:
            lines = ["Brak pliku", "File → Open file", "lub przeciągnij plik WAV", ""]
        for i, s in enumerate(lines):
            self.text(s, (x, y + 4 + i * 15, w, 15), 10, CREAM, "ui")

    def draw_field(self):
        scr, d = self.screen, self.doc
        F = RECT_FIELD
        r = self.P(*F)
        rad = round(8 * self.S)
        if not d:
            self.rrp(r, self.cfg["field"], rad)
            msg = "Analizuję…" if self.loading else "Otwórz plik WAV  (File → Open file  lub  Ctrl+O)"
            self.text(msg, F, 10, CREAM_D, "ui", align="center")
            return
        lane_y = F[1] + F[3] - 14                   # linia pozioma z kropkami uderzen
        yl_loc = round((lane_y - F[1]) * self.S)
        wave_h = round((lane_y - 6 - F[1]) * self.S)
        key = (round(self.v0, 6), round(self.v1, 6), r.w, r.h, wave_h, rad, self.cfg["signal"], self.cfg["field"])
        if key != self._wkey:
            self._wsurf, self._wkey = self.build_field(r.w, r.h, wave_h, yl_loc, rad), key
        scr.blit(self._wsurf, r.topleft)
        yl = r.y + yl_loc
        L = self.v1 - self.v0
        i0, i1 = np.searchsorted(d.onsets, [self.v0 - 0.02 * L, self.v1 + 0.02 * L])
        xs = r.x + (d.onsets[i0:i1] - self.v0) / L * r.w
        cap = 0.45 * float(np.median(np.diff(xs))) if len(xs) > 2 else 99.0   # kropki nie zlewaja sie przy gestych uderzeniach
        for x, w in zip(xs, d.onset_w[i0:i1]):
            if r.x <= x <= r.right:
                self.circle(self.cfg["hits"], (x, yl), min((1.5 + 1.3 * w) * self.S, max(1.5, cap)))
        pos = d.player.pos                          # znacznik odtwarzania
        if self.v0 <= pos <= self.v1:
            x = r.x + round((pos - self.v0) / L * (r.w - 1))
            pygame.draw.line(scr, INK, (x, r.y + rad // 2), (x, r.bottom - rad // 2), max(1, int(self.S * 0.9)))
        if L < d.dur * 0.999:                       # pasek przewijania (tylko po zblizeniu)
            sb = self.P(*RECT_SCROLL)
            self.rrp(sb, G_OFF, sb.h // 2)
            tx = sb.x + self.v0 / d.dur * sb.w
            tw = max(8 * self.S, L / d.dur * sb.w)
            self.rrp(pygame.Rect(round(tx), sb.y, round(tw), sb.h), CREAM_M, sb.h // 2)

    def build_field(self, w, h, wave_h, yl, rad):
        """Tlo pola + fala + linia uderzen, wygladzone (fala rysowana 2x i zmniejszana), z zaokraglonymi rogami."""
        d, col, k = self.doc, self.cfg["signal"], 2
        field = pygame.Surface((w, h), pygame.SRCALPHA)
        self.rrp(pygame.Rect(0, 0, w, h), self.cfg["field"], rad, surf=field)
        big = pygame.Surface((w * k, wave_h * k), pygame.SRCALPHA)
        big.fill((*col, 0))                         # ten sam RGB: brak ciemnych krawedzi po zmniejszeniu
        mid, amp = wave_h * k // 2, wave_h * k / 2 * 0.92 / d.peak   # skalowanie pionowe stale; zoom tylko poziomo
        pygame.draw.line(big, (*col, 70), (0, mid), (w * k, mid), k)
        res = d.columns(self.v0, self.v1, w * k)
        if isinstance(res[0], str):                 # duze zblizenie: pojedyncze probki jako linia
            _, a, seg = res
            xs = ((np.arange(len(seg)) + a) / d.sr - self.v0) / (self.v1 - self.v0) * w * k
            pts = [(float(px), mid - float(py) * amp) for px, py in zip(xs, seg)]
            if len(pts) > 1:
                pygame.draw.lines(big, (*col, 255), False, pts, max(k, int(self.S * 0.9 * k)))
        else:
            mn, mx = res
            for i in range(w * k):
                pygame.draw.line(big, (*col, 255), (i, int(mid - mx[i] * amp)), (i, int(mid - mn[i] * amp)))
        field.blit(pygame.transform.smoothscale(big, (w, wave_h)), (0, 0))
        pygame.draw.line(field, (*CREAM_D, 255), (rad // 2, yl), (w - rad // 2, yl), self.bw())
        mask = pygame.Surface((w, h), pygame.SRCALPHA)
        self.rrp(pygame.Rect(0, 0, w, h), (255, 255, 255), rad, surf=mask)
        field.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)   # obciecie wystajacych rogow
        return field

    def draw_transport(self):
        d = self.doc
        for name in ("rewind", "forward", "zoom_in", "zoom_out"):
            self.icon(name, BTN[name])
        self.icon("pause" if d and d.player.playing else "play", BTN["play"])
        if d:
            self.text(f"{fmt_time(d.player.pos)} / {fmt_time(d.dur)}", (11, 263, 150, 24), 10, CREAM, "ui")
            z = d.dur / max(1e-9, self.v1 - self.v0)
            self.text(f"×{z:.1f}" if z < 100 else f"×{z:.0f}", (300, 263, 60, 24), 10, CREAM, "ui", align="right")

    def draw_menu(self):
        for i, (name, _) in enumerate(MENUS):
            r = self.menu_item_rect(i)
            hot = self.menu_open == i or (inside(r, *self.mouse) and not self.dialog)
            self.rrp(self.P(*r), G_HOT if hot else G_MENU, round(4 * self.S), self.bw(), (0, 0, 0))
            self.text(name, r, 9, (0, 0, 0), "plex", align="center")
        if self.menu_open is not None and not self.dialog:
            rows = self.drop_rects(self.menu_open)
            x, y = rows[0][0][0], rows[0][0][1]
            w, h = rows[0][0][2], 13 * len(rows)
            self.rrp(self.P(x, y - 1, w, h + 2), G_FIELD, round(5 * self.S), self.bw(), (0, 0, 0))
            for r, act, label in rows:
                dis = act in ("save", "save_as", "close") and not self.doc
                if inside(r, *self.mouse) and not dis:
                    self.rrp(self.P(r[0] + 1, r[1], r[2] - 2, r[3]), G_HOT, round(3 * self.S))
                self.text(label, r, 9, (130, 130, 130) if dis else (0, 0, 0), "plex", pad=4)

    def loop(self):
        clock = pygame.time.Clock()
        running = True
        while running:
            for e in pygame.event.get():
                if not self.handle(e):
                    running = False
            self.update()
            self.draw()
            pygame.display.flip()
            clock.tick(60)
        if self.doc:
            self.doc.player.stop()


# =============================================================================
# URUCHOMIENIE
# =============================================================================
def run(path=None, target_sr=22050, n_fft=2048, hop=256, gamma=100.0):
    pygame.display.init()
    pygame.font.init()
    screen = pygame.display.set_mode((round(W0 * START_SCALE), round(H0 * START_SCALE)), pygame.RESIZABLE)
    pygame.display.set_caption("Analiza rytmu")
    try:
        pygame.key.start_text_input()
    except pygame.error:
        pass
    app = App(screen, dict(sr=target_sr, nfft=n_fft, hop=hop, gamma=gamma))
    audio_open(44100)                               # zeby podglad dzwieku dzialal przed otwarciem pliku
    if path:
        app.open_path(path)
    app.loop()
    pygame.quit()


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else None)