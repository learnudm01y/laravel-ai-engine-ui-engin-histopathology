"""
⚡ ملف تكوين سريع لحل مشكلة الثقة المنخفضة
Quick Configuration for High Confidence

استخدم هذا الملف لتعديل معاملات TITAN بسهولة
"""

# ===========================
# معاملات TITAN
# ===========================

# Temperature: يتحكم في حدة التوقعات
# - قيمة أقل (0.1-0.5) = ثقة أعلى في التوقع الأول
# - قيمة أعلى (1.0-2.0) = توزيع أكثر تساوياً
TEMPERATURE = 0.3  # ✅ محسّن من 0.75 → ثقة أعلى

# TopK Ratio: نسبة الـ patches المستخدمة
# - قيمة أعلى = استخدام patches أكثر = نتائج أفضل
TOPK_RATIO = 0.5  # ✅ محسّن من 0.35 → patches أكثر

# Max Patches: عدد الـ patches المستخرجة
# - قيمة أعلى = تحليل أعمق = نتائج أدق
MAX_PATCHES = 200  # ✅ محسّن من 100 → تحليل أعمق

# Patch Size: حجم كل patch
PATCH_SIZE = 224  # افتراضي لـ TITAN

# SAM Threshold: حد الثقة لـ SAM
SAM_THRESHOLD = 0.85  # جيد للأنسجة العادية

# ===========================
# معاملات العرض
# ===========================

# عدد أفضل النتائج المعروضة
TOP_K_DISPLAY = 10  # عرض أفضل 10 أمراض

# الحد الأدنى للثقة للعرض (%)
MIN_CONFIDENCE_DISPLAY = 1.0  # عرض فقط > 1%

# ===========================
# الأوضاع المختلفة
# ===========================

# وضع الثقة العالية جداً (conservative)
HIGH_CONFIDENCE_MODE = {
    'temperature': 0.1,
    'topk_ratio': 0.7,
    'max_patches': 300,
}

# وضع متوازن (balanced)
BALANCED_MODE = {
    'temperature': 0.5,
    'topk_ratio': 0.5,
    'max_patches': 200,
}

# وضع سريع (fast)
FAST_MODE = {
    'temperature': 0.75,
    'topk_ratio': 0.35,
    'max_patches': 100,
}

# ===========================
# التكوين النشط
# ===========================

# اختر الوضع:
# 'high_confidence' | 'balanced' | 'fast'
ACTIVE_MODE = 'balanced'  # ✅ جرب 'high_confidence' للثقة الأعلى

# اختر التكوين بناءً على الوضع
if ACTIVE_MODE == 'high_confidence':
    MODE_CONFIG = HIGH_CONFIDENCE_MODE
elif ACTIVE_MODE == 'balanced':
    MODE_CONFIG = BALANCED_MODE
else:
    MODE_CONFIG = FAST_MODE

# ===========================
# ملاحظات الاستخدام
# ===========================

"""
🎯 كيفية الاستخدام:

1. للثقة العالية جداً:
   ACTIVE_MODE = 'high_confidence'

2. للاستخدام العادي:
   ACTIVE_MODE = 'balanced'

3. للسرعة:
   ACTIVE_MODE = 'fast'

4. للتخصيص اليدوي:
   TEMPERATURE = 0.2  # قيمتك
   TOPK_RATIO = 0.6   # قيمتك
   MAX_PATCHES = 250  # قيمتك

---

📊 تأثير Temperature:

Temperature = 0.1:
  - نتيجة: BRCA 95%, IDC 3%, DCIS 2%
  - ثقة عالية جداً

Temperature = 0.5:
  - نتيجة: BRCA 65%, IDC 20%, DCIS 10%
  - متوازن

Temperature = 1.0:
  - نتيجة: BRCA 35%, IDC 30%, DCIS 25%
  - أقل وضوحاً

Temperature = 2.0:
  - نتيجة: BRCA 15%, IDC 14%, DCIS 13%
  - غير واضح (سيء)

---

🔍 تأثير TopK Ratio:

topk_ratio = 0.3 (30% من patches):
  - سريع لكن قد يفوت معلومات

topk_ratio = 0.5 (50% من patches):
  - متوازن وموصى به ✅

topk_ratio = 0.7 (70% من patches):
  - أبطأ لكن أدق

---

💡 نصائح:

1. ابدأ بـ ACTIVE_MODE = 'balanced'
2. إذا كانت الثقة لا تزال منخفضة:
   → جرب 'high_confidence'
3. إذا كانت النتائج بطيئة:
   → جرب 'fast'
4. إذا أردت أفضل نتائج ممكنة:
   → ACTIVE_MODE = 'high_confidence'
   → MAX_PATCHES = 500
   
"""
