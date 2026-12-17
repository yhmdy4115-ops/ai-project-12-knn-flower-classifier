import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, features

ROOT = Path(__file__).resolve().parents[1] / 'assets'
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
    'curve':'الدقة مقابل عدد الجيران', 'table':'مقارنة طرق التصنيف', 'raw':'من غير توحيد المقاييس',
    'scaled':'مع توحيد المقاييس', 'matrix_desc':'الصفوف: الحقيقي، الأعمدة: المتوقع',
    'explore':'استكشاف البيانات', 'scores':'عرض الدقة', 'train_only':'بيانات التدريب',
    'tested':'الدقة على بيانات الاختبار', 'metric_note':'فواصل متساوية بين قيم عدد الجيران المختارة.',
    'entry_title':'اكتب قياسات العيّنة', 'entry_desc':'اكتب قيمة رقمية في كل خانة، وبعدها اضغط على تصنيف.',
    'classify':'صنّف العيّنة', 'example':'حمّل مثالًا', 'invalid':'اكتب رقمًا صالحًا في كل خانة.',
    'dataset_current':'البيانات المعروضة', 'continue':'إلى النتيجة',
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


def build():
    if not features.check('raqm'):
        raise RuntimeError('Pillow must have RAQM for Arabic shaping.')
    folder = ROOT / 'ar'
    folder.mkdir(exist_ok=True)
    sprites = []
    for key, text in COPY.items():
        for weight in ('Regular', 'Bold'):
            font = ImageFont.truetype(str(ROOT / f'NotoSansArabic-{weight}.ttf'), 100)
            img = Image.new('RGBA', (4600, 260))
            d = ImageDraw.Draw(img)
            d.text((25, 110), text, font=font, fill=(255, 255, 255, 255), direction='rtl', language='ar', anchor='lm')
            sprites.append((f'{key}-{weight[0]}', img.crop(img.getbbox())))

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
    atlas = Image.new('RGBA', (width, bottom))
    for key, sprite in sprites:
        atlas.paste(sprite, tuple(index[key][:2]))
    atlas.save(folder / 'atlas.png', optimize=True)
    (folder / 'atlas.json').write_text(json.dumps(index, sort_keys=True, separators=(',', ':')) + '\n', encoding='utf-8')


if __name__ == '__main__':
    build()
