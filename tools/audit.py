"""Sweep every screen and state in both languages and both themes and report blanks, overflow and overlaps.

    python tools/audit.py

Prints a summary and exits non-zero when something is wrong.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pygame as pg
from gui import App

STATES = ('game', 'ask', 'entry')
FOUND = []


def shot(app):
    app.paint()
    rows = app.ink
    for i in range(len(rows)):
        a = rows[i][4]
        for j in range(i + 1, len(rows)):
            if a.colliderect(rows[j][4]):
                FOUND.append((rows[i][0], rows[i][3][:20], rows[j][3][:20]))


def walk(app):
    """Paint every screen and state the app can show."""
    for name in ('Iris', 'Wine'):
        app.choose_dataset(name)
        app.go('menu')
        shot(app)
        for mode in STATES:
            app.select_mode(mode)
            shot(app)
        app.select_mode('game')
        app.go('data'); app.paint()
        app.go('entry'); app.paint()
        app.example(); app.paint()
        app.submit(); app.paint()
        app.go('lab'); app.paint()
        app.toggle_explore(); app.paint()
        app.toggle_explore()
        app.toggle_lab_scaled(); app.paint()
        app.toggle_lab_scaled()
        for index in range(3):
            app.choose_lab(index); app.paint()
        app.choose_lab(0)
        app.begin('game'); app.paint()
        while not app.game.done:
            feature, threshold, _ = app.game.question()
            app.vote(app.ds.train[0][feature] > threshold)
            app.tick(.3)
            shot(app)
        shot(app)
        app.begin('ask'); app.vote(False); app.tick(.3); app.paint()
        app.go('menu'); app.paint()


def main():
    app = App()
    app.window = pg.display.set_mode((1280, 720))
    app.layout()
    blanks, overflows, overlaps = [], [], []
    drawn = 0
    for theme in ('dark', 'light'):
        if app.theme != theme:
            app.toggle_theme()
        for lang in ('ar', 'en'):
            app.set_lang(lang)
            app.fits = []
            app.ink = []
            walk(app)
            drawn += len(app.ink)
            for row in app.fits:
                if row[4] > row[5]:
                    overflows.append(row)
            if app.ar_missing[lang]:
                blanks.append((lang, sorted(app.ar_missing[lang])))
            for row in FOUND:
                overlaps.append((lang, theme) + row)
            FOUND.clear()
    print(f'painted {drawn} strings')
    print(f'blank sprites: {len(blanks)}')
    for row in blanks:
        print('   ', row)
    print(f'overflow: {len(overflows)}')
    for row in overflows[:8]:
        print('   ', row)
    print(f'text overlaps: {len(overlaps)}')
    for row in overlaps[:8]:
        print('   ', row)
    pg.quit()
    if blanks or overflows:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
