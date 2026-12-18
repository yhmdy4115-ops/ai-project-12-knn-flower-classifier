import json
from pathlib import Path
from english_text import EN

ROOT = Path(__file__).resolve().parents[1] / 'assets'
LADDER = (0.76, 0.8, 0.86, 0.92, 1.0, 1.08, 1.2, 1.35, 1.55)
COPY = {
    'data':'البيانات', 'data_title':'تعرّف على البيانات', 'data_desc':'اعرف معنى كل قياس ونطاقه قبل ما تبدأ تسأل.',
    'data_classes':'الأنواع وعدد العينات', 'data_features':'معاني القياسات ونطاقاتها',
    'units_unknown':'الوحدة غير مذكورة في المصدر', 'unit_ratio':'نسبة بلا وحدة', 'all_rows':'كل عينات البيانات',
    'wine_units_note':'الشرطة تعني إن الوحدة مش مذكورة في مصدر البيانات.',
    'brand':'مختبر التعرّف على الزهور', 'menu':'البداية', 'game':'اللعبة', 'reveal':'النتيجة', 'lab':'المختبر',
    'entry':'إدخال القياسات', 'menu_title':'خمن النوع. وشوف النموذج بيختار إزاي.',
    'menu_desc':'لعبة تصنيف، وأداة قياس، ومختبر تجارب في مكان واحد.',
    'ask':'اسأل بنفسك', 'ask_desc':'اختار القياس والحد، وجاوب عن عيّنتك، وبعدها اطلب التوقّع وقت ما تحب.',
    'manual_phase':'أنت بتختار السؤال', 'threshold':'حد القياس', 'predict_now':'توقّع دلوقتي',
    'settings':'إعداد الجولة', 'dataset':'مجموعة البيانات', 'method':'طريقة حساب المسافة',
    'normalize':'توحيد المقاييس', 'mode':'طريقة اللعب', 'on':'مفعّل', 'off':'متوقّف',
    'start':'ابدأ الجولة', 'go_lab':'افتح المختبر', 'how':'إزاي تلعب؟',
    'how1':'جاوب بنعم أو لا عن قياسات عيّنتك.', 'how2':'أولًا بنضيّق قائمة العينات المحتملة.',
    'how3':'بعدها بنضيّق نطاق القياسات نفسها.', 'how4':'التوقع بييجي من تصويت أقرب الجيران.',
    'game_title':'خمن نوع العيّنة', 'game_desc':'جاوب على سؤال واحد في كل خطوة. اختار القياسات الفعلية لو معاك.',
    'phase_a':'١. تقليص العينات', 'phase_b':'٢. تضييق نطاق القياسات', 'question':'السؤال',
    'qmark':'؟', 'yes':'نعم', 'no':'لا', 'candidates':'العينات المتبقية', 'neighbors':'أقرب الجيران حاليًا',
    'dist':'المسافة', 'share':'حصة التصويت الحالية', 'not_probability':'حصة من أصوات الجيران، مش احتمال مضمون.',
    'range':'نطاق القياس الحالي', 'new_round':'ابدأ جولة جديدة',
    'reveal_title':'تصنيف العيّنة', 'reveal_desc':'كل نقطة ملوّنة هي عيّنة معروفة. المعيّن الأبيض هو عيّنتك.',
    'pred':'النوع المتوقع', 'votes':'الأصوات حسب النوع', 'confidence':'حصة التصويت',
    'map':'خريطة أقرب الجيران', 'projection':'عرض ببُعدين. حساب المسافات بيستخدم كل القياسات.',
    'nearest':'أقرب جار', 'estimate':'القياسات تقديرية من الإجابات.', 'exact':'القياسات من الإدخال المباشر.',
    'lab_title':'مختبر المقارنة', 'lab_desc':'قارِن بين الخوارزميات على نفس تقسيمة التدريب والاختبار.',
    'curve':'الدقة مقابل عدد الجيران', 'table':'مقارنة طرق التصنيف', 'raw':'من غير توحيد',
    'scaled':'مع توحيد', 'matrix_desc':'الصفوف: الحقيقي، الأعمدة: المتوقع',
    'explore':'استكشاف البيانات', 'scores':'عرض الدقة', 'train_only':'بيانات التدريب',
    'tested':'الدقة على بيانات الاختبار', 'metric_note':'فواصل متساوية بين قيم عدد الجيران المختارة.',
    'entry_title':'اكتب قياسات العيّنة', 'entry_desc':'اكتب قيمة رقمية في كل خانة، وبعدها اضغط على تصنيف.',
    'classify':'صنّف العيّنة', 'example':'حمّل مثالًا', 'invalid':'اكتب رقمًا صالحًا في كل خانة.',
    'dataset_current':'البيانات المعروضة', 'continue':'إلى النتيجة',
    'help':'شرح', 'back':'رجوع', 'exit':'خروج', 'lang_en':'English', 'lang_ar':'عربي',
    'theme_light':'أبيض', 'theme_dark':'داكن',
    'k_label':'عدد الجيران', 'q_step':'سؤال', 'col_range':'النطاق', 'col_unit':'الوحدة',
    'f0':'طول السبلة', 'f1':'عرض السبلة', 'f2':'طول البتلة', 'f3':'عرض البتلة',
    'w0':'الكحول', 'w1':'حمض الماليك', 'w2':'الرماد', 'w3':'قلوية الرماد', 'w4':'المغنيسيوم',
    'w5':'إجمالي الفينولات', 'w6':'الفلافونويدات', 'w7':'الفينولات غير الفلافونويدية',
    'w8':'البروأنثوسيانينات', 'w9':'شدة اللون', 'w10':'درجة اللون',
    'w11':'نسبة الامتصاص', 'w12':'البرولين',
}
DESCRIPTIONS = {
    'f0':'طول ورقة الكأس الخارجية', 'f1':'عرض ورقة الكأس الخارجية',
    'f2':'طول البتلة الملوّنة', 'f3':'عرض البتلة الملوّنة',
    'w0':'محتوى الكحول', 'w1':'محتوى حمض الماليك', 'w2':'بقايا المعادن بعد الحرق',
    'w3':'مقياس قلوية الرماد', 'w4':'محتوى معدن المغنيسيوم',
    'w5':'مجموع المركبات الفينولية', 'w6':'محتوى فئة من المركبات الفينولية',
    'w7':'الفينولات من غير الفلافونويدات', 'w8':'محتوى مجموعة من الفلافونويدات',
    'w9':'مقياس قوة اللون', 'w10':'مقياس درجة اللون',
    'w11':'نسبة الكثافة الضوئية عند طولين موجيين', 'w12':'محتوى الحمض الأميني برولين',
}
COPY.update({'d_'+key: value for key, value in DESCRIPTIONS.items()})

for key in [f'f{i}' for i in range(4)] + [f'w{i}' for i in range(13)]:
    COPY['q_'+key] = f'هل {COPY[key]} أكبر من'

# Design sizes at which gui.py asks for each string. Regenerate with tools/scan_text.py
# after changing any size in gui.py, or the atlas will miss that size.
TEXT = {
    'all_rows': [16],
    'ask': [17, 21, 41],
    'ask_desc': [20],
    'back': [15],
    'brand': [14],
    'candidates': [21],
    'classify': [21],
    'col_range': [13],
    'col_unit': [13],
    'confidence': [20],
    'curve': [22],
    'd_f0': [19],
    'd_f1': [19],
    'd_f2': [19],
    'd_f3': [19],
    'd_w0': [14],
    'd_w1': [14],
    'd_w10': [14],
    'd_w11': [14],
    'd_w12': [14],
    'd_w2': [14],
    'd_w3': [14],
    'd_w4': [14],
    'd_w5': [14],
    'd_w6': [14],
    'd_w7': [14],
    'd_w8': [14],
    'd_w9': [14],
    'data': [16, 20],
    'data_classes': [22],
    'data_desc': [20],
    'data_features': [23],
    'data_title': [41],
    'dataset': [21],
    'dist': [16],
    'entry': [16, 17, 24],
    'entry_desc': [20],
    'entry_title': [41],
    'estimate': [16],
    'exact': [16],
    'example': [21],
    'exit': [15],
    'explore': [15, 22],
    'f0': [20],
    'f1': [20],
    'f2': [20],
    'f3': [20],
    'game': [16, 17],
    'game_desc': [20],
    'game_title': [41],
    'go_lab': [18],
    'how': [26],
    'how1': [19],
    'how2': [19],
    'how3': [19],
    'how4': [19],
    'invalid': [19],
    'k_label': [14, 19],
    'lab': [16],
    'lab_desc': [20],
    'lab_title': [41],
    'lang_ar': [14],
    'lang_en': [14],
    'manual_phase': [23],
    'map': [24],
    'matrix_desc': [15],
    'menu': [16],
    'menu_desc': [20],
    'menu_title': [41],
    'method': [21],
    'metric_note': [14],
    'mode': [21],
    'nearest': [16],
    'neighbors': [22],
    'new_round': [20],
    'no': [32],
    'normalize': [21],
    'not_probability': [16],
    'off': [19],
    'phase_a': [23],
    'pred': [22],
    'predict_now': [17],
    'projection': [17],
    'q_f0': [34, 42],
    'q_f1': [34, 42],
    'q_f2': [34, 42],
    'q_f3': [34, 42],
    'q_step': [15],
    'q_w0': [34, 42],
    'q_w1': [34, 42],
    'q_w10': [34, 42],
    'q_w11': [34, 42],
    'q_w12': [34, 42],
    'q_w2': [34, 42],
    'q_w3': [34, 42],
    'q_w4': [34, 42],
    'q_w5': [34, 42],
    'q_w6': [34, 42],
    'q_w7': [34, 42],
    'q_w8': [34, 42],
    'q_w9': [34, 42],
    'qmark': [53],
    'question': [19],
    'range': [17],
    'raw': [15, 16],
    'reveal': [16],
    'reveal_desc': [20],
    'reveal_title': [41],
    'scaled': [15, 16],
    'scores': [15],
    'settings': [28],
    'share': [24],
    'start': [24],
    'table': [22],
    'tested': [14],
    'theme_dark': [14],
    'theme_light': [14],
    'threshold': [16],
    'train_only': [14],
    'unit_ratio': [12],
    'votes': [23],
    'w0': [20],
    'w1': [20],
    'w10': [20],
    'w11': [20],
    'w12': [20],
    'w2': [20],
    'w3': [20],
    'w4': [20],
    'w5': [20],
    'w6': [20],
    'w7': [20],
    'w8': [20],
    'w9': [20],
    'wine_units_note': [14],
    'yes': [32],
}


def build(language='ar'):
    from PIL import Image, ImageDraw, ImageFont, features

    arabic = language == 'ar'
    copy = COPY if arabic else EN
    folder = ROOT / language
    folder.mkdir(exist_ok=True)
    if not features.check('raqm'):
        raise RuntimeError('Pillow must have RAQM for Arabic shaping.')
    missing = [key for key in TEXT if key not in copy]
    if missing:
        raise KeyError(f'No copy for: {missing}')
    if arabic:
        latin = [key for key, text in copy.items()
                 if not key.startswith('lang_') and any('a' <= ch.lower() <= 'z' for ch in text)]
        if latin:
            raise ValueError(f'NotoSansArabic has no Latin letters: {latin}')
    sprites = []
    for key, sizes in TEXT.items():
        for weight in ('Regular', 'Bold'):
            pixels = set()
            for size in sizes:
                for step in LADDER:
                    pixels.add(max(11, int(round(size * step))))
            for px in sorted(pixels):
                rtl = any('\u0600' <= ch <= '\u06ff' for ch in copy[key])
                latin_font = not rtl
                name = 'NotoSans-' if latin_font else 'NotoSansArabic-'
                font = ImageFont.truetype(str(ROOT / (name + weight + '.ttf')), px)
                img = Image.new('RGBA', (6000, px * 3))
                d = ImageDraw.Draw(img)
                d.text((30, px * 1.5), copy[key], font=font, fill=(255, 255, 255, 255),
                       direction='rtl' if rtl else 'ltr',
                       language='ar' if rtl else 'en', anchor='lm')
                sprites.append((f'{key}-{weight[0]}-{px}', img.crop(img.getbbox())))

    width, pad = 4096, 2
    bottom = pad
    shelves = []
    index = {}
    for key, sprite in sorted(sprites, key=lambda item: (-item[1].height, item[0])):
        w, h = sprite.size
        if w + 2 * pad > width:
            raise ValueError(f'Text sprite is wider than the atlas: {key}')
        available = [row for row in shelves if row[0] + w + pad <= width]
        if available:
            row = max(available, key=lambda row: row[0])
        else:
            row = [pad, bottom]
            shelves.append(row)
            bottom += h + pad
        index[key] = [*row, w, h]
        row[0] += w + pad
    if bottom > 8192:
        raise ValueError(f'Atlas is {bottom}px tall; drop a ladder step.')
    atlas = Image.new('RGBA', (width, bottom))
    for key, sprite in sprites:
        atlas.paste(sprite, tuple(index[key][:2]))
    atlas.save(folder / 'atlas.png', optimize=True)
    (folder / 'atlas.json').write_text(json.dumps(index, sort_keys=True, separators=(',', ':')) + chr(10), encoding='utf-8')
    print(f'{language}: {len(sprites)} sprites, {width}x{bottom}')


if __name__ == '__main__':
    build('ar')
    build('en')
