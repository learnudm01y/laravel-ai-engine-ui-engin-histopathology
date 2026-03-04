# تقرير معماري: FastAPI (Python Web) مقابل Laravel — نظام TITAN السريري

**التاريخ:** 4 مارس 2026  
**المشروع:** TITAN Clinical AI — منصة تحليل الشرائح النسيجية (WSI)  
**الهدف:** اختيار الإطار الأنسب لبناء واجهة ويب عند تجاوز تقنية EXE

---

## ملخص القرار

> **الحكم النهائي الواضح: FastAPI (Python) هو الخيار الوحيد المنطقي لمشروعك.**  
> Laravel ممتاز لمشاريع ويب تقليدية، لكنه **غير مناسب تقنياً** لمنظومة AI/ML مثل TITAN.

---

## 1. طبيعة مشروعك — لماذا هذا القرار واضح

مشروعك يعتمد أساساً على:

| المكوّن          | التقنية                          | اللغة |
|-----------------|----------------------------------|-------|
| نموذج TITAN      | PyTorch + HuggingFace Transformers | Python |
| تشفير الصور CONCH | PyTorch Vision-Language Model   | Python |
| التقسيم SAM      | Facebook Segment Anything       | Python |
| معالجة WSI       | OpenSlide + CLAM                | Python |
| استخراج الميزات  | H5PY + NumPy + SciPy            | Python |

**خلاصة:** نظامك بأكمله مكتوب بـ Python. الانتقال إلى PHP (Laravel) يعني إعادة كتابة كل شيء أو إضافة طبقة تعقيد زائدة.

---

## 2. المقارنة التفصيلية

### 2.1 التكامل مع النماذج

| الميزة                         | FastAPI ✅           | Laravel ❌             |
|-------------------------------|---------------------|-----------------------|
| استدعاء PyTorch مباشرة        | ✅ مباشر في نفس العملية | ❌ يحتاج subprocess أو microservice منفصل |
| تحميل النماذج في الذاكرة       | ✅ مرة واحدة عند بدء السيرفر | ❌ مستحيل بدون بنية إضافية |
| معالجة GPU/CUDA               | ✅ مباشر             | ❌ غير ممكن من PHP      |
| استخدام TITAN/CONCH API       | ✅ `from titan import ...` | ❌ لا                  |

### 2.2 الأداء والكفاءة

| الميزة                         | FastAPI ✅           | Laravel ❌             |
|-------------------------------|---------------------|-----------------------|
| Async processing للـ WSI الكبيرة | ✅ native asyncio   | ⚠️ Queue Jobs (معقد)  |
| WebSocket للـ progress bars   | ✅ مدمج             | ⚠️ يحتاج Pusher/Echo  |
| Background Tasks              | ✅ `BackgroundTasks` | ⚠️ Laravel Queue + Worker |
| وقت استجابة                   | ✅ أسرع (ASGI)      | ⚠️ أبطأ نسبياً (PHP-FPM) |

### 2.3 التطوير والصيانة

| الميزة                         | FastAPI              | Laravel              |
|-------------------------------|---------------------|-----------------------|
| لغة النظام الأصلية            | ✅ Python (نفس اللغة) | ❌ PHP (لغة مختلفة)   |
| توثيق API تلقائي              | ✅ Swagger/OpenAPI تلقائي | ⚠️ يدوي أو مكتبات   |
| Type hints & validation       | ✅ Pydantic          | ⚠️ Form Requests      |
| اختبار ML code                | ✅ pytest مباشر      | ❌ يحتاج mock للـ subprocess |

### 2.4 متى يُفضَّل Laravel

- مشاريع ويب تقليدية (متاجر، مدونات، لوحات تحكم) بدون AI
- فريق يعرف PHP ولا يعرف Python
- مشروع يحتاج ORM قوي + authentication جاهز فقط
- **لا يوجد أي استخدام لـ ML/PyTorch**

---

## 3. البنية المقترحة — FastAPI Architecture

```
┌─────────────────────────────────────────────────┐
│                  المستخدم (Browser)              │
└──────────────────┬──────────────────────────────┘
                   │ HTTP / WebSocket
┌──────────────────▼──────────────────────────────┐
│            FastAPI Server (Python)              │
│  ┌─────────────┐  ┌──────────────┐              │
│  │  REST API   │  │  WebSocket   │              │
│  │  /upload    │  │  /ws/status  │              │
│  │  /analyze   │  └──────────────┘              │
│  │  /results   │                                │
│  └──────┬──────┘                                │
│         │ BackgroundTask                         │
│  ┌──────▼──────────────────────────────────┐   │
│  │         TITAN Pipeline (Python)          │   │
│  │  CLAM Patching → CONCH Features          │   │
│  │  → TITAN Aggregation → Clinical Report   │   │
│  └──────────────────────────────────────────┘   │
└────────────────────────┬────────────────────────┘
                         │
         ┌───────────────┼───────────────┐
         ▼               ▼               ▼
    GPU (CUDA)       Results DB      File Storage
    PyTorch        (SQLite/Postgres)  (WSI + JSON)
```

### مكونات البنية

1. **FastAPI** — الخادم الرئيسي
2. **Celery + Redis** — لمعالجة الشرائح في الخلفية (اختياري)
3. **SQLAlchemy** — قاعدة بيانات النتائج
4. **WebSocket** — تحديث تقدم المعالجة للمستخدم
5. **React/Vue أو Jinja2** — الواجهة الأمامية

---

## 4. خارطة الطريق للتطوير

### المرحلة 1 — FastAPI Core (أسبوع 1-2)
- [ ] إعداد FastAPI مع CORS
- [ ] نقطة رفع ملف `/api/upload` 
- [ ] نقطة تحليل `/api/analyze` (BackgroundTask)
- [ ] WebSocket `/ws/{job_id}` لمتابعة التقدم
- [ ] نقطة نتائج `/api/results/{job_id}`

### المرحلة 2 — TITAN + CONCH Integration (أسبوع 2-3)
- [ ] تحميل TITAN مرة واحدة عند بدء الخادم
- [ ] تحميل CONCH مرة واحدة
- [ ] ربط Pipeline الكامل كـ service
- [ ] تخزين النتائج في SQLite

### المرحلة 3 — واجهة ويب (أسبوع 3-4)
- [ ] رفع شريحة + عرض تقدم
- [ ] عرض الـ heatmap التفاعلي
- [ ] تقرير سريري قابل للطباعة
- [ ] تاريخ الحالات

### المرحلة 4 — نشر على Google Colab / Cloud (أسبوع 4)
- [ ] ngrok tunnel لعرض FastAPI من Colab
- [ ] أو نشر على Hugging Face Spaces (مجاني مع GPU)
- [ ] أو RunPod / Modal.com للإنتاج

---

## 5. مثال سريع: FastAPI + TITAN

```python
# web_api/main.py
from fastapi import FastAPI, UploadFile, BackgroundTasks, WebSocket
from fastapi.middleware.cors import CORSMiddleware
import asyncio

app = FastAPI(title="TITAN Clinical AI API")

# تحميل النموذج مرة واحدة عند البدء — المزية الكبرى
@app.on_event("startup")
async def load_models():
    from titan_service import TITANService
    app.state.titan = TITANService()
    print("✅ TITAN + CONCH models loaded in memory")

@app.post("/api/analyze")
async def analyze_slide(file: UploadFile, tasks: BackgroundTasks):
    job_id = save_slide(file)
    tasks.add_task(run_pipeline, job_id, app.state.titan)
    return {"job_id": job_id, "status": "queued"}

@app.websocket("/ws/{job_id}")
async def progress_websocket(ws: WebSocket, job_id: str):
    await ws.accept()
    # إرسال تحديثات التقدم للمستخدم في الوقت الفعلي
    while True:
        progress = get_job_progress(job_id)
        await ws.send_json(progress)
        if progress["done"]: break
        await asyncio.sleep(1)
```

---

## 6. خيار بديل مميز: Hugging Face Spaces

> إذا أردت نشراً سريعاً مجانياً مع GPU:

- **HF Spaces + Gradio** — أسرع طريقة لعرض نموذج AI
- **HF Spaces + FastAPI** — نفس الإطار مع واجهة احترافية
- SSL مجاني، GPU مجاني (محدود)، URL عام فوري

---

## 7. الخلاصة النهائية

| السؤال                              | الجواب                     |
|------------------------------------|---------------------------|
| FastAPI أم Laravel؟                | **FastAPI بدون تردد**       |
| لماذا؟                              | نموذجك Python، GPU Python، كل شيء Python |
| هل Laravel مفيد في أي جزء؟         | فقط كـ frontend مع React إذا أردت |
| أفضل خيار للنشر السريع؟            | Hugging Face Spaces أو Colab + ngrok |
| أفضل خيار للإنتاج؟                | FastAPI + Docker + RunPod/Modal |

---

*ملف: `ARCHITECTURE_REPORT.md` | مشروع TITAN Clinical AI*
