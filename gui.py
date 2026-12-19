import os
os.environ.setdefault('SDL_WINDOWS_DPI_AWARENESS', 'permonitor')
from pathlib import Path
import json
import math
import numpy as np
import pygame as pg
from sklearn.preprocessing import StandardScaler
from data import load
from experiments import CONFIGS, evaluate
from scratch import KNN
try:
    import flower
except Exception:
    flower = None

W, H = 1548, 900
CONTENT, SIDE = 1440, 108
LADDER = (0.76, 0.8, 0.86, 0.92, 1.0, 1.08, 1.2, 1.35, 1.55)
ASSETS = Path(__file__).with_name('assets')

THEMES = {
    'dark': {
        'bg_top': '#070C15', 'bg_bottom': '#111E31',
        'nav': '#0C1424', 'panel': '#131F32', 'inset': '#0E1A2B',
        'line': '#33455F', 'grid': '#22314A', 'ink': '#F8FBFF', 'muted': '#C7D6E9',
        'accent': '#57F5CF', 'second': '#C4B2FF', 'third': '#FFD79A', 'active': '#0F3E37',
        'panel_hi': '#1D2C43', 'solid_ink': '#082624', 'soft_line': '#557987',
        'cell_diag': '#1C4A46', 'cell_hit': '#423358',
    },
    'light': {
        'bg_top': '#F5F8FC', 'bg_bottom': '#E5ECF5',
        'nav': '#FFFFFF', 'panel': '#FFFFFF', 'inset': '#EFF4FA',
        'line': '#C4D2E1', 'grid': '#DCE5EF', 'ink': '#0D1B2B', 'muted': '#47596F',
        'accent': '#0B7F68', 'second': '#5741C4', 'third': '#9A6104', 'active': '#CFEDE4',
        'panel_hi': '#F7FAFD', 'solid_ink': '#FFFFFF', 'soft_line': '#7C93AA',
        'cell_diag': '#D5EFE8', 'cell_hit': '#E4DEF8',
    },
}
BG, NAV, PANEL, INSET = '#070C15', '#0C1424', '#131F32', '#0E1A2B'
LINE, GRID, WHITE, MUT = '#33455F', '#22314A', '#F8FBFF', '#C7D6E9'
MINT, LILAC, GOLD, DARK = '#57F5CF', '#C4B2FF', '#FFD79A', '#0F3E37'
BG_BOTTOM, PANEL_HI, SOLID_INK = '#111E31', '#1D2C43', '#082624'
SOFT_LINE, CELL_DIAG, CELL_HIT = '#557987', '#1C4A46', '#423358'
COLORS = (GOLD, MINT, LILAC)


def set_theme(name):
    """Swap every colour the drawing routines read from one palette table."""
    global BG, BG_BOTTOM, NAV, PANEL, INSET, LINE, GRID, WHITE, MUT
    global MINT, LILAC, GOLD, DARK, COLORS
    global PANEL_HI, SOLID_INK, SOFT_LINE, CELL_DIAG, CELL_HIT
    theme = THEMES[name]
    BG, BG_BOTTOM = theme['bg_top'], theme['bg_bottom']
    NAV, PANEL, INSET = theme['nav'], theme['panel'], theme['inset']
    LINE, GRID = theme['line'], theme['grid']
    WHITE, MUT = theme['ink'], theme['muted']
    MINT, LILAC, GOLD, DARK = theme['accent'], theme['second'], theme['third'], theme['active']
    PANEL_HI, SOLID_INK = theme['panel_hi'], theme['solid_ink']
    SOFT_LINE, CELL_DIAG, CELL_HIT = theme['soft_line'], theme['cell_diag'], theme['cell_hit']
    COLORS = (GOLD, MINT, LILAC)


class Round:
    TOTAL = 10

    def __init__(self, train, labels=None, pad_ranges=True):
        self.train = train
        self.labels = None if labels is None else np.asarray(labels)
        if pad_ranges:
            pad = (train.max(axis=0) - train.min(axis=0)) * .025
            for index in range(len(pad)):
                if pad[index] < .0001:
                    pad[index] = .0001
        else:
            pad = 0
        self.low = train.min(axis=0) - pad
        self.high = train.max(axis=0) + pad
        self.span = self.high - self.low
        self.remaining = list(range(len(train)))
        self.step = 0
        self.pending = None
        self.done = False

    def question(self):
        if self.pending is None:
            self.pending = self.next_question()
        return self.pending

    def next_question(self):
        candidates = self.train[self.remaining]
        best = None
        if len(candidates) > 1:
            for feature in range(candidates.shape[1]):
                counts = {}
                for value in candidates[:, feature]:
                    counts[value] = counts.get(value, 0) + 1
                values = sorted(counts)
                if len(values) < 2:
                    continue
                totals = []
                running = 0
                for value in values[:-1]:
                    running += counts[value]
                    totals.append(running)
                cut = 0
                for index in range(len(totals)):
                    if abs(2 * totals[index] - len(candidates)) < abs(2 * totals[cut] - len(candidates)):
                        cut = index
                left, right = values[cut], values[cut + 1]
                key = (abs(2 * totals[cut] - len(candidates)), feature)
                if best is None or key < best[0]:
                    best = key, feature, float((left + right) / 2)
        if best is not None:
            _, feature, threshold = best
            return feature, round(threshold, 6), True
        spread = (self.high - self.low) / self.span
        feature = 0
        for index in range(len(spread)):
            if spread[index] > spread[feature]:
                feature = index
        threshold = float((self.low[feature] + self.high[feature]) / 2)
        rounded = round(threshold, 6)
        return feature, rounded if self.low[feature] < rounded < self.high[feature] else threshold, False

    def answer(self, yes, question=None):
        feature, threshold, splitting = self.question() if question is None else question
        removed = []
        if splitting:
            kept = []
            for index in self.remaining:
                above = self.train[index, feature] > threshold
                if above == yes:
                    kept.append(index)
                else:
                    removed.append(index)
            self.remaining = kept
        if yes:
            self.low[feature] = threshold
        else:
            self.high[feature] = threshold
        self.step += 1
        self.pending = None
        self.done = self.finished()
        return removed

    def finished(self):
        if self.step >= self.TOTAL or len(self.remaining) <= 1:
            return True
        if self.labels is None or len(self.remaining) == 0:
            return False
        first = self.labels[self.remaining[0]]
        for index in self.remaining:
            if self.labels[index] != first:
                return False
        return True

    def planned(self):
        if self.done:
            return max(1, self.step)
        left = int(math.ceil(math.log2(max(2, len(self.remaining))))) if self.question()[2] else 3
        return max(self.step + 1, min(self.TOTAL, self.step + 1 + left))

    def estimate(self):
        return (self.low + self.high) / 2


class App:
    def __init__(self, name='Iris', k=5, metric='euclidean', normalized=False):
        pg.display.init()
        pg.font.init()
        info = pg.display.Info()
        self.desktop = (info.current_w, info.current_h)
        self.fullscreen = True
        self.window = pg.display.set_mode(self.desktop, pg.FULLSCREEN)
        pg.display.set_caption('Iris / KNN Studio')
        self.clock = pg.time.Clock()
        self.hotspots = []
        self.mouse = None
        self.ar_blank = pg.Surface((1,1), pg.SRCALPHA)
        self.ar_cache = {}
        self.en_cache = {}
        self.fonts = {}
        self.lang = 'ar'
        self.theme = 'dark'
        set_theme(self.theme)
        self.dx = 0
        self.atlas = {}
        self.ar_missing = {'ar': set(), 'en': set()}
        self.fits = []
        self.ink = []
        for code in ('ar', 'en'):
            folder = ASSETS / code
            sheet = pg.image.load(folder / 'atlas.png').convert_alpha()
            rects = json.loads((folder / 'atlas.json').read_text(encoding='utf-8'))
            self.atlas[code] = {key: sheet.subsurface(rect) for key, rect in rects.items()}
        self.datasets = {name: load(name) for name in ('Iris','Wine')}
        self.screen = 'menu'
        self.name, self.k, self.metric, self.normalized = name,k,metric,normalized
        self.mode = 'game'
        self.game = None
        self.round_mode = 'game'
        self.manual_feature, self.manual_step = 0, 10
        self.answer_result = None
        self.answer_input = None
        self.lab_data = None
        self.lab_method = 0
        self.lab_scaled = False
        self.explore = False
        self.particles = []
        self.age = .0
        self.shown_votes = np.zeros(3)
        self.progress = 0.0
        self.inputs = []
        self.focus = 0
        self.error = False
        self.history = []
        self.running = True
        self.layout()
        self.fit()

    @property
    def ds(self):
        return self.datasets[self.name]

    def fit(self):
        self.normalizer = StandardScaler().fit(self.ds.train) if self.normalized else None
        self.model = KNN(self.k, self.metric).fit(self.values(self.ds.train), self.ds.y_train)
        if self.game is not None:
            self.current = self.model.explain(self.values(self.game.estimate()))

    def values(self, x):
        if not self.normalizer:
            return np.asarray(x)
        scaled = self.normalizer.transform(np.atleast_2d(x))
        return scaled[0] if np.asarray(x).ndim == 1 else scaled

    def layout(self):
        self.ww, self.wh = self.window.get_size()
        self.sx = self.ww / W
        self.sy = self.wh / H
        self.s = min(self.sx, self.sy)
        steps = [step for step in LADDER if step <= self.s + 1e-9]
        self.f = steps[-1] if steps else LADDER[0]
        self.dx = self.content_x()
        self.canvas = pg.Surface((self.ww, self.wh)).convert()
        strip = pg.Surface((1, self.wh))
        top, bottom = pg.Color(BG), pg.Color(BG_BOTTOM)
        for row in range(self.wh):
            strip.set_at((0, row), top.lerp(bottom, row / max(1, self.wh - 1)))
        self.backdrop = pg.transform.scale(strip, (self.ww, self.wh)).convert()
        self.ar_cache.clear()
        self.en_cache.clear()

    def content_x(self):
        return 0 if self.lang == 'ar' else SIDE

    def X(self, x):
        return int(round((x + self.dx) * self.sx))

    def Y(self, y):
        return int(round(y * self.sy))

    def p(self, x, y):
        return self.X(x), self.Y(y)

    def box(self, rect):
        x, y, w, h = rect
        x0, y0 = self.X(x), self.Y(y)
        return pg.Rect(x0, y0, max(1, self.X(x + w) - x0), max(1, self.Y(y + h) - y0))

    def px(self, size):
        return max(11, int(round(size * self.f)))

    def hit(self, box, action):
        self.hotspots.append((self.box(box), action))

    def go(self, target, push=True):
        if push and target != self.screen:
            self.history.append(self.screen)
            del self.history[:-20]
        self.screen = target
        self.age = 0
        if target == 'lab':
            self.lab_data = evaluate(self.name, self.k)[1]
        elif target == 'entry':
            self.inputs = [''] * len(self.ds.features)
            self.focus = 0
            self.error = False
        self.hotspots = []

    def choose_dataset(self, name):
        if name != self.name:
            self.name = name
            self.k = min(self.k, len(self.ds.train))
            self.game = None
            self.answer_result = None
            self.fit()

    def change_k(self, delta):
        self.k = max(1,min(len(self.ds.train),self.k+delta))
        self.answer_result = None
        self.fit()
        if self.screen == 'lab':
            self.lab_data = evaluate(self.name, self.k)[1]

    def begin(self, mode=None):
        self.round_mode = mode or ('ask' if self.mode=='ask' else 'game')
        self.manual_feature, self.manual_step = 0, 10
        self.fit()
        self.game = Round(self.ds.train, self.ds.y_train, pad_ranges=self.round_mode!='ask')
        self.answer_result = None
        self.particles.clear()
        self.current = self.model.explain(self.values(self.game.estimate()))
        self.shown_votes = np.array(self.current[1], dtype=float) / self.k
        self.progress = 0
        self.go('game')

    def candidate_pos(self, row):
        return 650 + (row % 30)*21 + (flower.GAP if flower else 0), 620 + (row // 30)*21

    def manual_question(self):
        f = self.manual_feature
        a, b = self.game.low[f], self.game.high[f]
        cutoff = a + (b-a)*self.manual_step/20
        rounded = round(float(cutoff), 6)
        return f, rounded if a < rounded < b else float(cutoff), True

    def manual_change(self, direction):
        self.manual_feature = (self.manual_feature+direction)%len(self.ds.features)
        self.manual_step = 10

    def choose_threshold(self, step):
        self.manual_step=step

    def vote(self, yes):
        manual = self.round_mode == 'ask'
        if self.screen != 'game' or (not manual and self.game.done):
            return
        if flower:
            try:
                flower.answer(self, yes)
            except Exception:
                pass
        for row in self.game.answer(yes, self.manual_question() if manual else None):
            x,y = self.candidate_pos(row)
            angle = row * 2.399963
            self.particles.append((x,y,math.cos(angle)*(65+row%30),math.sin(angle)*92,COLORS[self.ds.y_train[row]],0))
        self.current = self.model.explain(self.values(self.game.estimate()))
        if not manual and self.game.done:
            self.finish(self.game.estimate(), 'estimate')

    def finish(self, query, origin):
        self.answer_input = np.array(query)
        self.answer_result = self.model.explain(self.values(query))
        self.origin = origin
        self.go('reveal')

    def submit(self):
        try:
            values = np.array([float(val.replace(',','.')) for val in self.inputs])
            if not np.isfinite(values).all() or np.max(np.abs(values)) > 1e12:
                raise ValueError
        except ValueError:
            self.error = True
            return
        self.finish(values, 'exact')

    def example(self):
        self.inputs = [f'{value:g}' for value in self.ds.test[0]]
        self.error = False

    def font(self, size, bold):
        key = (size, bold)
        if key not in self.fonts:
            name = 'NotoSans-Bold.ttf' if bold else 'NotoSans-Regular.ttf'
            self.fonts[key] = pg.font.Font(str(ASSETS / name), size)
        return self.fonts[key]

    def ar(self, key, size, color, bold):
        cache_key = (self.lang, key, self.px(size), color, bold)
        if cache_key in self.ar_cache:
            return self.ar_cache[cache_key]
        weight = 'B' if bold else 'R'
        raw = self.atlas[self.lang].get(f'{key}-{weight}-{self.px(size)}')
        if raw is None:
            self.ar_missing[self.lang].add((key, size, bool(bold)))
            raw = self.ar_blank
        image = raw.copy()
        image.fill(pg.Color(color),special_flags=pg.BLEND_RGBA_MULT)
        self.ar_cache[cache_key] = image
        return image

    def en(self, s, size, color, bold):
        cache_key = (s, size, color, bold)
        if cache_key not in self.en_cache:
            self.en_cache[cache_key] = self.font(size, bold).render(s, True, color)
        return self.en_cache[cache_key]

    def text(self, x, y, s, size=18, color=None, align='left', bold=False, arabic=False, limit=None):
        color = WHITE if color is None else color
        surf = self.ar(s, size, color, bold) if arabic else self.en(str(s), self.px(size), color, bold)
        attr = {'left':'midleft', 'right':'midright', 'center':'center'}[align]
        if limit is not None:
            self.fits.append((self.screen, self.lang, self.theme, str(s), round(surf.get_width()/self.sx, 1), limit))
        place = surf.get_rect(**{attr:self.p(x, y)})
        self.ink.append((self.screen, self.lang, self.theme, str(s), place))
        self.canvas.blit(surf, place)

    def width(self, s, size, bold=False, arabic=False):
        surf = self.ar(s, size, WHITE, bold) if arabic else self.en(str(s), self.px(size), WHITE, bold)
        return surf.get_width() / self.sx

    def a(self,x,y,key,size=20,color=None,align='right',bold=False,limit=None):
        self.text(x,y,key,size,WHITE if color is None else color,align,bold,True,limit)

    def rect(self, box, color, radius=0, border=None):
        target = self.box(box)
        corner = int(round(radius * self.s))
        pg.draw.rect(self.canvas,color,target,border_radius=corner)
        if border:
            pg.draw.rect(self.canvas,border,target,max(1,int(round(self.s))),border_radius=corner)

    def line(self, a,b, color=LINE, width=1):
        pg.draw.line(self.canvas,color,self.p(*a),self.p(*b),max(1,int(round(width*self.s))))

    def dot(self,x,y,r,c,width=0):
        pg.draw.circle(self.canvas,c,self.p(x,y),max(1,int(round(r*self.s))),width if not width else max(1,int(round(width*self.s))))

    def arc(self, box, start, stop, color=GRID, width=6):
        x,y,w,h = box
        size = max(2, int(round(w * self.s)))
        target = pg.Rect(0,0,size,size)
        target.center = self.p(x + w/2, y + h/2)
        pg.draw.arc(self.canvas,color,target,start,stop,max(1,int(round(width*self.s))))

    def panel(self,x,y,w,h):
        self.rect((x,y,w,h),PANEL,22,LINE)
        self.rect((x+1,y+1,w-2,2),PANEL_HI,1)

    def bt(self, box, label, action, active=False, arabic=True, size=19, solid=False, align='center'):
        x,y,w,h=box
        hover = self.mouse is not None and self.box(box).collidepoint(self.mouse)
        self.rect(box,MINT if solid else DARK if active else INSET,12,None if active or solid else MINT if hover else LINE)
        ink = SOLID_INK if solid else MINT if active or hover else WHITE
        if align == 'start':
            if self.lang == 'ar':
                self.text(x+w-12,y+h/2,label,size,ink,'right',True,arabic,w-24)
            else:
                self.text(x+12,y+h/2,label,size,ink,'left',True,arabic,w-24)
        else:
            self.text(x+w/2,y+h/2,label,size,ink,'center',True,arabic,w-24)
        self.hit(box,action)

    def bar(self,x,y,w,share,color=MINT):
        self.rect((x,y,w,9),GRID,4)
        length=round(w*share)
        if length>0:
            self.rect((x+w-length,y,length,9),color,4)

    def header(self):
        self.rect((0,0,CONTENT,80),NAV)
        self.line((0,79),(CONTENT,79))
        actions = []
        if self.screen != 'menu':
            actions.append(('back', 84, self.back, 15))
        actions.append(('exit', 84, self.quit, 15))
        actions.append(('lang_en' if self.lang=='ar' else 'lang_ar', 88, self.toggle_lang, 14))
        actions.append(('theme_light' if self.theme=='dark' else 'theme_dark', 96, self.toggle_theme, 14))
        if self.lang == 'ar':
            x = 16
            for key, width, action, size in actions:
                self.bt((x,21,width,38),key,action,False,size=size)
                x += width + 8
        else:
            x = CONTENT - 16
            for key, width, action, size in actions:
                x -= width
                self.bt((x,21,width,38),key,action,False,size=size)
                x -= 8

    def sidebar(self):
        x0 = 0 if self.lang=='en' else CONTENT
        self.rect((x0,0,SIDE,H),NAV)
        self.line((x0,0),(x0,H))
        for dx,dy in ((-7,-7),(7,-7),(-7,7),(7,7)):
            self.line((x0+54,40),(x0+54+dx,40+dy),MINT,1)
            self.dot(x0+54+dx,40+dy,4,MINT)
        self.text(x0+SIDE/2,96,'IRIS / KNN',16,WHITE,'center',True)
        for i, key in enumerate(('menu','data','game','reveal','lab')):
            y = 152 + i*64
            if key=='game':
                action=self.start_selected if self.game is None else (lambda:self.go('game')) if (self.round_mode=='ask' or not self.game.done) else self.begin
            elif key=='reveal' and self.answer_result is None:
                self.a(x0+SIDE/2,y+26,'reveal',16,MUT,'center'); continue
            else:
                action=lambda key=key:self.go(key)
            self.bt((x0+8,y,92,52),key,action,key==self.screen,size=16,align='start')
        self.rect((x0+8,806,92,58),INSET,10,LINE)
        self.text(x0+SIDE/2,827,self.name,14,MINT,'center',True)
        self.text(x0+SIDE/2,849,f'K = {self.k}',13,MUT,'center')

    def footer(self):
        self.line((56,826),(1384,826))
        self.text(56,884,'INTRODUCTION TO AI  /  KNN CLASSIFIER',13,MUT,'left',True)
        self.a(1384,884,'brand',14,MUT)

    def quit(self):
        self.running=False

    def set_lang(self, code):
        self.lang=code
        self.dx=self.content_x()
        self.ar_cache.clear()

    def toggle_lang(self):
        self.set_lang('en' if self.lang=='ar' else 'ar')

    def toggle_theme(self):
        self.theme = 'light' if self.theme=='dark' else 'dark'
        set_theme(self.theme)
        self.layout()

    def can_show(self,screen):
        if screen=='reveal':
            return self.answer_result is not None
        if screen=='game':
            return self.game is not None
        return True

    def back(self):
        while self.history:
            target=self.history.pop()
            if self.can_show(target):
                self.go(target,push=False)
                return
        self.go('menu',push=False)

    def toggle_fullscreen(self):
        self.fullscreen=not self.fullscreen
        if self.fullscreen:
            self.window=pg.display.set_mode(self.desktop,pg.FULLSCREEN)
        else:
            self.window=pg.display.set_mode((min(self.desktop[0],1440),min(self.desktop[1],900)),pg.RESIZABLE)
        self.layout()

    def page_title(self,title,desc):
        self.a(1384,129,title,41,WHITE,bold=True)
        self.a(1384,176,desc,20,MUT)
        self.rect((1274,201,110,4),MINT,2)

    def select_mode(self, mode): self.mode = mode

    def start_selected(self):
        if self.mode=='ask':
            self.go('data')
        elif self.mode=='entry':
            self.go('entry')
        else:
            self.begin('game')

    def select_metric(self, metric):
        self.metric=metric
        self.answer_result=None
        self.fit()

    def toggle_normalized(self):
        self.normalized=not self.normalized
        self.select_metric(self.metric)

    def menu(self):
        self.page_title('menu_title','menu_desc')
        self.panel(602,220,782,590)
        self.panel(56,220,524,590)
        self.a(1352,259,'settings',28,bold=True)
        for y,key in [(327,'dataset'),(401,'method'),(473,'normalize'),(548,'mode')]:
            self.a(1347,y,key,21,MUT,bold=True)
        for i,name in enumerate(('Iris','Wine')):
            self.bt((847-i*197,305,176,44),name,lambda n=name:self.choose_dataset(n),name==self.name,False)
        for i,metric in enumerate(('euclidean','manhattan')):
            self.bt((847-i*197,379,176,44),metric.title(),lambda m=metric:self.select_metric(m),metric==self.metric,False)
        self.bt((847,451,176,44),'on' if self.normalized else 'off',self.toggle_normalized,self.normalized)
        for i, mode in enumerate(('game','entry','ask')):
            self.bt((1005-i*182,526,174,44),mode,lambda m=mode:self.select_mode(m),self.mode==mode,size=17)
        self.a(1347,620,'k_label',19,MUT)
        self.bt((852,597,56,46),'-',lambda:self.change_k(-1),False,False,24)
        self.text(935,620,self.k,22,WHITE,'center',True)
        self.bt((962,597,56,46),'+',lambda:self.change_k(1),False,False,24)
        self.line((628,662),(1352,662))
        self.bt((1005,702,342,72),'entry' if self.mode=='entry' else 'start',self.start_selected,True,True,24,True)
        self.bt((831,702,147,72),'data',lambda:self.go('data'),False,True,20)
        self.bt((650,702,159,72),'go_lab',lambda:self.go('lab'),False,True,18)
        cx,cy=319,393
        for radius in (96,123):self.dot(cx,cy,radius,GRID,1)
        for i in range(28):
            ang=i*2.399963+self.age*.25
            rr=11+((i*29)%83)
            self.dot(cx+math.cos(ang)*rr,cy+math.sin(ang)*rr,4+i%3,COLORS[i%3])
        self.dot(cx,cy,14,WHITE,2)
        self.a(547,568,'how',26,bold=True)
        for i,k in enumerate(('how1','how2','how3','how4')):
            yy=616+45*i
            self.dot(541,yy,3,MINT)
            self.a(522,yy,k,19,MUT,limit=450)

    def feature_key(self,i):
        return ('f' if self.name=='Iris' else 'w')+str(i)

    def game_view(self):
        manual=self.round_mode=='ask'
        self.page_title('ask' if manual else 'game_title','ask_desc' if manual else 'game_desc')
        self.panel(56,220,490,590); self.panel(570,220,814,590)
        g=self.game
        f, threshold, splitting=self.manual_question() if manual else g.question()
        self.a(1354,257,'manual_phase' if manual else 'phase_a' if splitting else 'phase_b',23,MINT,bold=True)
        self.bt((599,238,196,40),'entry',lambda:self.go('entry'),size=16)
        if manual:
            self.bt((598,298,57,37),'<',lambda:self.manual_change(-1),False,False)
            self.bt((716,298,57,37),'>',lambda:self.manual_change(1),False,False)
            self.text(685,316,f'{f+1}/{len(self.ds.features)}',14,MUT,'center')
            self.rect((603,407,260,7),GRID,3)
            for level in range(1,20):
                self.dot(603+level*13,410,2,LINE)
            self.dot(603+self.manual_step*13,410,9,MINT)
            self.a(863,445,'threshold',16,MUT)
        self.a(1354,351,'q_'+self.feature_key(f),34 if manual else 42,WHITE,bold=True)
        amount = format(threshold,'.8g') + (' cm' if self.name=='Iris' else '')
        if self.lang=='en':
            self.text(1344,411,amount,57,WHITE,'right',True)
            self.a(1346,411,'qmark',53,WHITE,'left')
        else:
            self.text(1354,411,amount,57,WHITE,'right',True)
            self.a(1340-self.width(amount,57,True),411,'qmark',53,WHITE)
        self.a(1354,467,'range',17,MUT)
        self.text(1190,467,f'{g.low[f]:.4g}  to  {g.high[f]:.4g}',17,MUT,'right')
        self.bt((1110,505,244,73),'yes',lambda:self.vote(True),True,True,32,True)
        self.bt((847,505,244,73),'no',lambda:self.vote(False),False,True,32)
        self.line((600,598),(1354,598))
        self.a(1354,624,'candidates',21,WHITE,bold=True)
        self.text(1148,623,f'{len(g.remaining)} / {len(g.train)}',19,MINT,'right',True)
        for row in range(len(g.train)):
            x,y=self.candidate_pos(row); self.dot(x,y+34,4,GRID)
        for row in g.remaining:
            x,y=self.candidate_pos(int(row)); self.dot(x,y+34,5,COLORS[self.ds.y_train[row]])
        if flower:
            try:
                flower.paint(self, COLORS, MINT)
            except Exception:
                pass
        for x,y,vx,vy,color,age in self.particles:
            pos=(x+vx*age,y+34+vy*age)
            if 604<pos[0]<1344 and 605<pos[1]<797:
                fade=min(1,age/.59); shade=pg.Color(color).lerp(pg.Color(PANEL),fade)
                self.dot(*pos,max(1,5-round(4*fade)),shade)
        self.a(1354,782,'question',19,MUT)
        if manual:
            self.text(1265,782,g.step+1,18,WHITE,'right',True)
            self.bt((601,756,238,42),'predict_now',lambda:self.finish(g.estimate(),'estimate'),True,size=17)
        else:
            self.text(1263,782,f'{g.step+1} / {g.planned()}',18,WHITE,'right',True)
            self.arc((639,340,139,139),0,2*math.pi,GRID,7)
            sweep=math.pi/2-2*math.pi*max(.015,self.progress)
            self.arc((639,340,139,139),sweep,math.pi/2,MINT,7)
            self.dot(708.5+69.5*math.cos(sweep),409.5-69.5*math.sin(sweep),5,MINT)
            self.text(708,410,f'{g.step+1:02}',38,MINT,'center',True)
            self.a(708,495,'q_step',15,MUT)
        prediction, votes, ids, distances=self.current
        self.a(516,260,'share',24,WHITE,bold=True)
        self.text(82,301,f'{self.shown_votes.max():.0%}',43,MINT,'left',True)
        self.a(516,338,'not_probability',16,MUT)
        for i,name in enumerate(self.ds.classes):
            y=373+42*i
            self.dot(511,y,4,COLORS[i]); self.text(497,y,name,16,WHITE,'right',True)
            self.text(83,y,f'{self.shown_votes[i]:.0%}',15,COLORS[i],'left',True)
            self.bar(83,y+14,433,self.shown_votes[i],COLORS[i])
        self.line((83,495),(516,495))
        self.a(516,523,'neighbors',22,bold=True)
        self.a(83,523,'dist',16,MUT,'left')
        for i,(idx,distance) in enumerate(zip(ids[:5],distances[:5])):
            yy=560+40*i; cls=self.ds.y_train[idx]
            self.rect((83,yy-15,433,31),INSET,7)
            self.text(99,yy,f'{distance:.3f}',16,WHITE,'left',True)
            self.text(481,yy,f'{self.ds.classes[cls]}   #{idx+1}',15,MUT,'right')
            self.dot(499,yy,4,COLORS[cls])
        if self.k>5:self.text(84,776,f'+{self.k-5} more',14,MUT)

    def entry(self):
        self.page_title('entry_title','entry_desc')
        self.panel(56,220,1328,590)
        for i, (feature,value) in enumerate(zip(self.ds.features,self.inputs)):
            column, row = divmod(i,7)
            x=748-column*661; y=254+row*66
            self.a(x+601,y+15,self.feature_key(i),20,WHITE,bold=True)
            self.text(x+601,y+37,feature.replace('_',' '),13,MUT,'right',limit=300)
            self.rect((x,y,261,47),DARK if i==self.focus else INSET,9,MINT if i==self.focus else LINE)
            self.text(x+12,y+22,value or '…',19,WHITE if value else MUT)
            self.hit((x,y,261,47),lambda i=i:self.set_focus(i))
        if self.error:self.a(730,764,'invalid',19,GOLD)
        self.bt((1094,740,255,47),'classify',self.submit,True,True,21,True)
        self.bt((831,740,240,47),'example',self.example,False,True,21)

    def set_focus(self,index): self.focus=index

    def dataset_view(self):
        self.page_title('data_title','data_desc')
        self.panel(56,216,547,598); self.panel(625,216,759,598)
        self.a(1355,250,'data_features',23,bold=True)
        self.text(655,249,f'{self.name}  /  {len(self.ds.features)} features',15,MUT)
        self.a(574,251,'data_classes',22,bold=True)
        rows,labels,lo,hi,count=self.ds.overview()
        if len(self.ds.features)==13:
            self.a(671,270,'col_range',13,MUT,'left')
            self.a(811,270,'col_unit',13,MUT,'center')
        for i,name in enumerate(self.ds.classes):
            yy=294+i*37
            self.dot(565,yy,5,COLORS[i]);self.text(548,yy,name,17,WHITE,'right',True)
            self.text(90,yy,int(count[i]),17,COLORS[i],bold=True)
        self.a(575,420,'all_rows',16,MUT)
        self.plot_samples((119,466,451,205), all_rows=(rows,labels))
        length=len(self.ds.features)
        for i,feature in enumerate(self.ds.features):
            yy=294+i*(34 if length==13 else 82)
            self.rect((650,yy-14,707,31 if length==13 else 62),INSET,7)
            key=self.feature_key(i)
            if length==13:
                self.a(1344,yy+1,'d_'+key,14,WHITE)
                self.text(1066,yy+1,feature,13,WHITE,'right',True)
                self.text(671,yy+1,f'{lo[i]:g} to {hi[i]:g}',13,MINT, bold=True)
                if i==11: self.a(785,yy+1,'unit_ratio',12,MUT,'left')
                else: self.text(811,yy+1,'—',13,MUT,'center')
            else:
                self.a(1343,yy+13,'d_'+key,19,WHITE)
                self.text(988,yy+13,feature,17,WHITE,'right',True)
                self.text(671,yy+13,f'{lo[i]:g} to {hi[i]:g} cm',17,MINT,bold=True)
        if self.name=='Wine': self.a(1354,758,'wine_units_note',14,MUT)
        self.bt((287,746,285,45),'ask',lambda:self.begin('ask'),True,True,21,True)

    def plot_samples(self, box, prediction=None, all_rows=None):
        x,y,w,h=box; ax,ay=self.ds.axes
        rows, labels = all_rows if all_rows is not None else (self.ds.train,self.ds.y_train)
        features=rows[:, [ax,ay]]
        points=features if prediction is None else np.vstack([features,prediction[[ax,ay]]])
        low=points.min(axis=0);high=points.max(axis=0)
        diff=np.maximum(high-low,.001)
        low=low-.06*diff; high=high+.06*diff
        def mapped(point):
            a,b=(point-low)/(high-low)
            return int(x+a*w),int(y+(1-b)*h)
        for i in range(6):
            xg=int(x+w*i/5); yg=int(y+h*i/5)
            self.line((xg,y),(xg,y+h),GRID);self.line((x,yg),(x+w,yg),GRID)
            self.text(xg,y+h+17,f'{low[0]+(high[0]-low[0])*i/5:.3g}',13,MUT,'center')
            self.text(x-9,yg,f'{high[1]-(high[1]-low[1])*i/5:.3g}',13,MUT,'right')
        self.text(x,y-20,self.ds.features[ay],15,MUT)
        self.text(x+w/2,y+h+42,self.ds.features[ax],15,MUT,'center')
        for feature, cls in zip(features,labels):
            self.dot(*mapped(feature),4,pg.Color(COLORS[cls]).lerp(pg.Color(PANEL),.40))
        if prediction is not None:
            _,_,ids,_=self.answer_result
            qx,qy=mapped(prediction[[ax,ay]])
            fade=min(1,self.age/.52)
            for i,idx in enumerate(ids):
                px,py=mapped(features[idx]); color=COLORS[self.ds.y_train[idx]]
                self.line((qx,qy),(qx+(px-qx)*fade,qy+(py-qy)*fade),MINT if i==0 else SOFT_LINE,2 if i==0 else 1)
                if fade>.95:self.dot(px,py,6,color)
                if i==0:self.dot(px,py,10,color,2)
            pg.draw.polygon(self.canvas,WHITE,[self.p(qx,qy-10),self.p(qx+10,qy),self.p(qx,qy+10),self.p(qx-10,qy)])

    def reveal(self):
        self.page_title('reveal_title','reveal_desc')
        if flower:
            try:
                flower.paint_reveal(self, COLORS)
            except Exception:
                pass
        self.panel(56,220,798,590);self.panel(878,220,506,590)
        self.a(824,255,'map',24,bold=True);self.a(824,287,'projection',17,MUT)
        self.plot_samples((139,336,673,338), self.answer_input)
        for i,name in enumerate(self.ds.classes):
            xx=95+i*175;self.dot(xx,768,5,COLORS[i]);self.text(xx+13,768,name,16,MUT)
        self.dot(824,768,8,MINT,2);self.a(807,768,'nearest',16,MUT)
        prediction,votes,_,_=self.answer_result
        self.a(1354,255,'pred',22,MINT,bold=True)
        anim=1-(1-min(1,self.age/.72))**3
        self.text(1354,334+(1-anim)*24,self.ds.classes[prediction],50,WHITE,'right',True)
        mark=self.width(self.ds.classes[prediction],50,True)*anim
        self.rect((1354-mark,368,mark,5),COLORS[prediction],2)
        self.text(1354,421,f'{(votes[prediction]/self.k)*anim:.0%}',64,MINT,'right',True)
        self.a(1354,480,'confidence',20,MUT)
        self.text(1181,480,f'{votes[prediction]} / {self.k}',18,MUT,'right',True)
        self.a(1354,500,self.origin,16,MUT)
        self.line((906,527),(1354,527))
        self.a(1354,549,'votes',23,bold=True)
        for i,name in enumerate(self.ds.classes):
            yy=590+i*48
            self.text(1354,yy,name,18,WHITE,'right',True)
            self.text(906,yy,f'{votes[i]} / {self.k}',16,MUT)
            self.bar(906,yy+15,448,votes[i]*anim/self.k,COLORS[i])
        self.bt((1084,752,270,40),'new_round',lambda:self.begin(self.round_mode),True,True,20)

    def choose_lab(self, index):self.lab_method=index
    def toggle_lab_scaled(self):self.lab_scaled=not self.lab_scaled
    def toggle_explore(self):self.explore=not self.explore

    def lab(self):
        self.page_title('lab_title','lab_desc')
        if flower:
            try:
                flower.paint_lab(self, COLORS)
            except Exception:
                pass
        self.panel(56,213,507,402);self.panel(583,213,801,402);self.panel(56,634,1328,180)
        method=CONFIGS[self.lab_method]
        curve,matrix=self.lab_data[method,self.lab_scaled]
        selected=next(item for item in curve if item[0]==self.k)
        self.a(1356,245,'explore' if self.explore else 'curve',22,bold=True)
        self.bt((606,226,191,35),'scores' if self.explore else 'explore',self.toggle_explore,size=15)
        self.text(839,245,f'{self.name}  /  {len(self.ds.train)} Train, {len(self.ds.test)} Test',15,MUT)
        if self.explore:
            self.plot_samples((681,311,666,222))
            self.a(1355,593,'train_only',14,MUT)
        else:
            self.plot_curve(curve)
        self.text(535,245,'Confusion Matrix',24,WHITE,'right',True)
        self.a(535,276,'matrix_desc',15,MUT)
        for i,name in enumerate(self.ds.classes):
            self.text(240+i*113,314,name,14,MUT,'center',True,limit=105)
            self.text(174,353+i*51,name,14,MUT,'right',True,limit=110)
        for i,row in enumerate(matrix):
            for j,value in enumerate(row):
                x,y=189+j*113,332+i*51
                self.rect((x,y,103,42),CELL_DIAG if i==j else (CELL_HIT if value else INSET),8,LINE)
                self.text(x+51,y+20,int(value),20,MINT if i==j else WHITE,'center',True)
        self.text(535,503,f'Test accuracy: {selected[2]:.1%}',20,MINT,'right',True)
        self.text(81,503,f'K = {self.k}',18,WHITE,'left',True)
        for i,label in enumerate(('Euclid','Manhattan','sklearn')):
            self.bt((81+i*151,524,143,35),label,lambda i=i:self.choose_lab(i),i==self.lab_method,False,12)
        self.bt((81,570,183,30),'scaled' if self.lab_scaled else 'raw',self.toggle_lab_scaled,self.lab_scaled,size=15)
        self.bt((300,570,50,30),'-',lambda:self.change_k(-1),False,False,19)
        self.text(385,585,self.k,17,WHITE,'center',True)
        self.bt((420,570,50,30),'+',lambda:self.change_k(1),False,False,19)
        self.a(558,585,'k_label',14,MUT)
        self.a(1351,658,'table',22,bold=True)
        self.a(713,684,'raw',16,MUT,'center',True);self.a(333,684,'scaled',16,MUT,'center',True)
        self.a(92,659,'tested',14,MUT,'left')
        for i,label in enumerate(CONFIGS):
            yy=716+i*32;self.rect((84,yy-13,1268,27),INSET,7)
            self.text(1330,yy,label,17,WHITE,'right',True,limit=1230)
            for flag,x in [(False,713),(True,333)]:
                accuracy=next(v[2] for v in self.lab_data[label,flag][0] if v[0]==self.k)
                self.text(x,yy,f'{accuracy:.1%}',17,MINT if label==method and flag==self.lab_scaled else WHITE,'center',True)

    def plot_curve(self,curve):
        x0,x1,y0,y1=661,1344,511,286
        def point(i,val):return round(x0+i*(x1-x0)/(len(curve)-1)),round(y0-val*(y0-y1))
        for val in (0,.25,.5,.75,1):
            _,y=point(0,val);self.line((x0,y),(x1,y),GRID);self.text(x0-11,y,f'{val:.0%}',13,MUT,'right')
        for r,c in ((1,LILAC),(2,MINT)):
            pts=[point(i,v[r]) for i,v in enumerate(curve)]
            pg.draw.lines(self.canvas,c,False,[self.p(x,y) for x,y in pts],max(1,int(round(3*self.s))))
            for x,y in pts:self.dot(x,y,4,c)
        for i,v in enumerate(curve):
            x,y=point(i,v[2]);self.text(x,531,v[0],13,WHITE if v[0]==self.k else MUT,'center',v[0]==self.k)
            if v[0]==self.k:self.dot(x,y,8,MINT,2)
        self.text(649,554,'K',14,MUT);self.a(1025,552,'metric_note',14,MUT)
        self.line((1130,553),(1151,553),LILAC,3);self.text(1160,553,'Train',15,MUT)
        self.line((1239,553),(1260,553),MINT,3);self.text(1269,553,'Test',15,MUT)
        a,b=curve[0],curve[-1]
        self.text(993,587,f'K={a[0]}: Train {a[1]:.1%} / Test {a[2]:.1%}   |   K={b[0]}: Train {b[1]:.1%} / Test {b[2]:.1%}',16,WHITE,'center',True)

    def tick(self,dt):
        self.age+=dt
        self.particles=[(*p[:5],p[5]+dt) for p in self.particles if p[5]+dt<.59]
        if self.screen=='game':
            rate = min(1,dt*10)
            self.shown_votes += (np.array(self.current[1], dtype=float)/self.k-self.shown_votes)*rate
            self.progress += (min(1,(self.game.step+1)/max(1,self.game.planned()))-self.progress)*rate

    def paint(self):
        self.hotspots.clear()
        self.ink.clear()
        self.canvas.blit(self.backdrop, (0, 0))
        self.dx = 0
        self.sidebar()
        self.dx = self.content_x()
        self.header()
        {'menu':self.menu,'data':self.dataset_view,'game':self.game_view,'entry':self.entry,'reveal':self.reveal,'lab':self.lab}[self.screen]()
        self.footer()
        self.window.blit(self.canvas,(0,0))
        pg.display.flip()

    def event(self,event):
        if event.type==pg.QUIT:self.running=False
        if event.type==pg.MOUSEMOTION:self.mouse=event.pos
        if event.type==pg.VIDEORESIZE and not self.fullscreen:
            self.window=pg.display.set_mode((max(900,event.w),max(560,event.h)),pg.RESIZABLE)
            self.layout()
        click = event.type==pg.MOUSEBUTTONDOWN and event.button==1
        drag = event.type==pg.MOUSEMOTION and event.buttons[0]
        if click or drag:
            x=event.pos[0]/self.sx - self.dx; y=event.pos[1]/self.sy
            if self.screen=='game' and self.round_mode=='ask' and 596<=x<=866 and 386<=y<=434:
                self.choose_threshold(max(1,min(19,round((x-603)/13))));return
            if drag:return
            for rect,action in reversed(self.hotspots):
                if rect.collidepoint(event.pos):
                    action(); return
        if event.type!=pg.KEYDOWN:return
        if event.key==pg.K_F11:self.toggle_fullscreen();return
        if event.key==pg.K_ESCAPE:
            if self.screen!='menu':self.back()
            return
        if self.screen=='game':
            if event.key in (pg.K_y,pg.K_RIGHT):self.vote(True)
            if event.key in (pg.K_n,pg.K_LEFT):self.vote(False)
        if self.screen=='entry':
            val=self.inputs[self.focus]
            if event.key==pg.K_TAB:
                self.focus=(self.focus+(-1 if event.mod&pg.KMOD_SHIFT else 1))%len(self.inputs)
            elif event.key==pg.K_BACKSPACE:self.inputs[self.focus]=val[:-1]
            elif event.key==pg.K_RETURN:self.submit()
            elif getattr(event,'unicode','') and event.unicode in '0123456789.-+eE,':
                self.inputs[self.focus]=(val+event.unicode)[:23]

    def run(self):
        while self.running:
            dt=self.clock.tick(60)/1000
            for event in pg.event.get():self.event(event)
            self.tick(dt)
            self.paint()
        pg.quit()
