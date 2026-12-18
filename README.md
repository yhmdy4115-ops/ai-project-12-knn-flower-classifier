<div dir="rtl">

# 🌸 مصنّف الزهور بـ KNN — تطبيق (GUI)

![Python](https://img.shields.io/badge/Python-3.12%20x64-3776AB?logo=python&logoColor=white)
![pygame](https://img.shields.io/badge/pygame-2.6.1-1f8a4c)
![NumPy](https://img.shields.io/badge/NumPy-2.2.6-013243?logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)
![Interface](https://img.shields.io/badge/Interface-عربي%20%2F%20English-6f42c1)
![Tests](https://img.shields.io/badge/verify.py-passing-2ea44f)

> **تطبيق واحد بسيط (GUI):** واجهة رسومية بتتضغط وتتعامل معاها بالماوس والكيبورد، بتدخل قياسات وردة أو نبيتة، والتطبيق يقولك النوع إيه، وبيقدر كمان يشرح لك إزاي وصل للقرار ده خطوة بخطوة.

**الخوارزمية:** K-Nearest Neighbors مكتوبة بـ plain Python من الأول، ومقارنة مع `scikit-learn` في نفس الـ splits ونفس الـ K.

---

## 🎯 تطبيق الـ GUI بيعمل إيه في سطر واحد؟

لعبة تعليمية تفاعلية بتخلّي الـ KNN حاجة تتشاف بعينك: بدل ما تقرا معادلة، بتجاوب أسئلة، بتشوف العينات بتقل، وبتوصل للتصنيف بنفسك.

---

## 🖼️ الشاشات

### 🏠 1. البداية

![شاشة البداية](screenshots/01-menu.png)

من هنا بتظبط كل حاجة قبل ما تبدأ: الـ dataset (`Iris` أو `Wine`)، قيمة `K`، طريقة المسافة (`Euclidean` أو `Manhattan`)، وتوحيد المقاييس (`Scaling`) أو لا. الإعدادات دي بتحكم التوقّع في كل الأوضاع.

**بتعمل إيه:** تختار الإعدادات، وتختار وضع اللعب، وتدوس ابدأ.

### 📊 2. البيانات

![شاشة البيانات - Iris](screenshots/02-data-iris.png)

![شاشة البيانات - Wine](screenshots/03-data-wine.png)

بتشوف كل `feature`: معناها، وحدتها، ونطاقها، وعدد العينات في كل `class`. والرسم بيحط كل العينات على محورين عشان تشوف الفصل والتداخل بين الأنواع.

**بتعمل إيه:** تقرا البيانات قبل ما تلعب. مفيش حاجة تتخزن أو تتعدّل، دي شاشة فهم.

> الوحدات: Iris بالسنتيمتر. ملف Wine الأصلي مش بيحدد وحدات، فالمكتوب «—»، و`OD280/OD315` نسبة بلا وحدة.

### 🎮 3. اللعبة

![اللعبة](screenshots/06-game.png)

البرنامج بيختار `feature` و`threshold`، وبيسألك سؤال: هل القياس أكبر من الرقم ده؟ بتجاوب بـ «نعم» أو «لا» (أو `Y` و`N` من الكيبورد).

**بتعمل إيه:** تجاوب. الجولة 10 أسئلة كحد أقصى، وبتخلص بدري أول ما العينات الباقية تبقى نوع واحد أو تفضل عينة واحدة. عدّاد الأسئلة بيوريك طول الجولة الحقيقي.

**المرحلتين:** الأولى بتقسّم عينات الـ Train لأقرب نصّين ممكنين. لما التقسيمات المفيدة تخلص، التانية بتضيّق نطاق القياسات نفسها.

### 🏆 4. النتيجة

![النتيجة](screenshots/09-reveal.png)

المعيّن الأبيض هو العيّنة، والخطوط بتوصلها بأقرب الجيران، والدائرة بتحدد أقرب واحد فيهم.

**بتعمل إيه:** تشوف التصنيف النهائي، والأصوات اللي بنى عليها القرار، والـ confusion بين الأنواع.

> الرقم اللي جنب النوع هو حصته من أصوات أقرب `K` جيران، **مش** احتمال إن التصنيف صح.

### ✍️ 5. إدخال القياسات

![إدخال القياسات](screenshots/05-direct-entry.png)

بتكتب الأرقام بنفسك، أو تدوس «حمّل مثالًا» يجيب لك عينة Test ما دخلتش في الـ Training.

**بتعمل إيه:** تكتب القيم، `Tab` بين الخانات، `Enter` للتصنيف.

### 🤔 6. اسأل بنفسك

![اسأل بنفسك](screenshots/04-ask-yourself.png)

إنت اللي بتختار السؤال: `feature` بالسهمين، و`threshold` بالـ slider، وتشوف العينات المتبقية والجيران بيتحدّثوا مع كل إجابة. وتقدر تدوس «توقّع دلوقتي» في أي لحظة.

### 🧪 7. المختبر

![المختبر - Wine](screenshots/08-wine-lab.png)

![المختبر - Iris](screenshots/10-iris-lab.png)

مكان المقارنة الجدّية: `Train/Test Accuracy vs. K`، و`Confusion Matrix`، وجدول نتائج لنفس `K` عبر الطرق المختلفة. وزر استكشاف البيانات بيرسم الـ Training set كـ scatter plot.

---

## 🎬 فيديو الشرح

▶️ **[شاهد الفيديو الكامل (4–5 دقائق)](video/walkthrough.mp4)**

> الفيديو بيمشي على كل شاشة في التطبيق بالعربي: البداية، البيانات، اللعبة، النتيجة، إدخال القياسات، اسأل بنفسك، والمختبر، وكمان تبديل اللغة والثيم.
> الملف موجود في الريبو في المسار `video/walkthrough.mp4`.

---

## 🧠 الخوارزمية في ثلاث خطوات

```text
1) احسب المسافة   →   distance(x, xᵢ) لكل عينة في الـ Train
2) رتّب واختار     →   sort تصاعدي، وخد أول K عينات
3) صوّت            →   أكثر class فيهم هو التصنيف
```

**Euclidean:** الجذر التربيعي لمجموع مربعات الفروق.
**Manhattan:** مجموع القيم المطلقة للفروق.
**Scaling:** كل feature بتتوحّد (mean = 0، std = 1) قبل حساب المسافة، عشان feature كبيرة الأرقام ما تسيطرش على المسافة.

> الكود مكتوب بالشكل البسيط اللي في سكشن النوتبوك: مسافة، ترتيب، أول K، ثم تصويت بـ `Counter`. الترتيب بالمسافة بس، وعند التعادل بيكسب أصغر class — وده اللي بيخلي الأرقام تطابق `scikit-learn` بالظبط.

---

## 📈 النتائج (K = 5)

| Dataset | Method | Scaling | Train | Test |
|---|---|---:|---:|---:|
| Iris | Scratch · Euclidean | لا | 0.9714 | **0.9778** |
| Iris | sklearn · Euclidean | لا | 0.9714 | **0.9778** |
| Iris | Scratch · Euclidean | نعم | 0.9810 | 0.9111 |
| Iris | sklearn · Euclidean | نعم | 0.9810 | 0.9111 |
| Wine | Scratch · Euclidean | لا | 0.8065 | 0.7222 |
| Wine | sklearn · Euclidean | لا | 0.8065 | 0.7222 |
| Wine | Scratch · Euclidean | نعم | 0.9839 | 0.9444 |
| Wine | Scratch · Manhattan | نعم | 0.9839 | **0.9815** |
| Wine | sklearn · Euclidean | نعم | 0.9839 | 0.9444 |

**Confusion Matrix — Iris، Scratch Euclidean بلا Scaling:**

| Actual \ Predicted | setosa | versicolor | virginica |
|---|---:|---:|---:|
| setosa | 15 | 0 | 0 |
| versicolor | 0 | 15 | 0 |
| virginica | 0 | 1 | 14 |

> كل رقم في الجداول دي بيتولّد من `reports/` ومتطابق معاها، ومفيش رقم مكتوب بإيد.

---

## 📂 الملفات

| الملف | بيعمل إيه |
|---|---|
| `main.py` | نقطة التشغيل، وبيطبع التقارير في الـ console |
| `gui.py` | واجهة الـ GUI: كل الشاشات والرسم والتفاعل، واللغتين والثيمين |
| `data.py` | تحميل Iris وWine من `scikit-learn` وتقسيم الـ Train/Test |
| `scratch.py` | الـ KNN بـ plain Python: مسافة، ترتيب، تصويت |
| `baseline.py` | نفس التجربة بـ `scikit-learn` للمقارنة |
| `experiments.py` | حساب الـ accuracy والـ confusion وكتابة `reports/` |
| `requirements.txt` | النسخ المثبتة: `numpy` و`scikit-learn` و`pygame` |
| `assets/` | الخطوط (Noto) وatlases النصوص للعربي والإنجليزي |
| `reports/` | كل جداول النتائج كـ CSV |
| `screenshots/` | صور الشاشات اللي فوق |
| `tools/` | سكربتات البناء والفحص: `build_text.py`، `scan_text.py`، `verify.py`، `audit.py` |

---

## ⚙️ التشغيل على Windows

> **متطلبات: Python 3.12 x64.** النسخة `numpy==2.2.6` مالهاش wheel لـ Python 3.14 على Windows x64، فلو استخدمت 3.14 الـ `pip` ممكن يحاول يبني NumPy من المصدر وده محتاج compiler.

```powershell
py -3.12 -m pip install --only-binary=:all: -r requirements.txt
py -3.12 main.py
```

> فكّ الـ ZIP بالكامل، وخلي `assets` جنب `main.py`. أول تثبيت محتاج إنترنت لو المكتبات مش عندك، وبعد كده التطبيق بيشتغل Offline. مفيش تثبيت خطوط في Windows ومفيش Pillow مطلوب للتشغيل.

**أوامر التقارير:**

```powershell
py -3.12 main.py --dataset Iris --report
py -3.12 main.py --dataset Wine --report
```

---

## 👥 تقسيم الشغل (ستة أفراد)

| الاسم | الكود | الدور | الملفات |
|---|---|---|---|
| يوسف حمدي ميخائيل فريد | 240100765 | اللعبة والأسئلة والتصويت | gui.py (شاشة اللعبة والنتيجة) |
| محمود علي محمود بدران | 240100064 | البيانات والـ EDA والرسم | data.py، وشاشة البيانات |
| يوأنس جرجس ولسن جرجس | 240100244 | المراجعة والاختبار وتجربة الاستخدام | tools/verify.py، tools/audit.py، requirements.txt، README |
| يوسف هاني ربيع علي | 240100744 | المختبر والـ accuracy والـ confusion | reports/ (كل ملفات CSV)، وشاشة المختبر |
| شهد محمد بدوي ابوسيف | 240100695 | الخوارزمية بـ plain Python والمقارنة مع sklearn، والتكامل والتوثيق | scratch.py، baseline.py، experiments.py |
| علياء خالد رمضان جابر | 240100201 | الواجهة والشاشات والتفاعل | gui.py (الشاشات واللغتين والثيمين)، assets/ |

---

**Built with plain Python, pygame, NumPy and scikit-learn.** · *Introduction to AI — KNN Flower Classifier*

</div>
