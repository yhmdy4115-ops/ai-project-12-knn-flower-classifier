"""Record every Arabic string size gui.py asks for, so build_text.py packs exactly those.

Run it after changing any Arabic size in gui.py:

    python tools/scan_text.py

It prints a Python dict; paste it over TEXT in tools/build_text.py.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pygame as pg
import gui

used = set()


class Recorder:
    def __init__(self, arabic):
        self.arabic = arabic

    def __call__(self, *args):
        if self.arabic:
            key, size, _color, bold = args
            used.add((key, int(size), bool(bold)))
        return pg.Surface((12, 12), pg.SRCALPHA)

    def cache_clear(self):
        pass


def walk(app):
    app.paint()
    for name in ('Iris', 'Wine'):
        app.choose_dataset(name)
        app.go('data')
        app.paint()
        app.go('entry')
        app.example()
        app.paint()
        app.error = True
        app.paint()
        app.error = False
        app.begin('game')
        mystery = app.ds.train[0]
        step = 0
        while not app.game.done:
            if step in (1, 6):
                app.paint()
            feature, threshold, _split = app.game.question()
            app.vote(mystery[feature] > threshold)
            app.tick(.125)
            step += 1
        app.tick(1)
        app.paint()
        app.begin('ask')
        app.manual_feature = len(app.ds.features) - 2
        app.vote(False)
        app.tick(.125)
        app.paint()
        app.go('lab')
        app.paint()
        app.toggle_explore()
        app.paint()
        app.toggle_lab_scaled()
        app.paint()
        app.toggle_explore()
        app.toggle_lab_scaled()
        app.go('entry')
        app.example()
        app.submit()
        app.paint()
        app.go('menu')
        app.paint()
        for mode in ('game', 'ask', 'entry'):
            app.select_mode(mode)
            app.paint()
        app.select_mode('game')

    for name in ('Iris', 'Wine'):
        app.choose_dataset(name)
        for index in range(len(app.ds.features)):
            key = 'q_' + app.feature_key(index)
            app.a(1354, 351, key, 42, gui.WHITE, bold=True)
            app.a(1354, 351, key, 34, gui.WHITE, bold=True)


def main():
    gui.App.ar = Recorder(True)
    gui.App.en = Recorder(False)
    app = gui.App()
    walk(app)
    app.set_lang('en')
    walk(app)
    app.set_lang('ar')
    gui.set_theme('light')
    app.theme = 'light'
    app.layout()
    walk(app)
    app.set_lang('en')
    walk(app)
    app.set_lang('ar')
    gui.set_theme('dark')
    app.theme = 'dark'
    app.layout()
    sizes = {}
    for key, size, _bold in sorted(used):
        sizes.setdefault(key, set()).add(size)
    table = {key: sorted(values) for key, values in sorted(sizes.items())}
    print(json.dumps(table, ensure_ascii=False))


if __name__ == '__main__':
    main()
