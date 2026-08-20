# 📚 دليل دراسة مشروع ResumeAI Pro (شرح شامل بالعربي)

> ملف مرجعي كامل لفهم المشروع من الألف للياء. مكتوب بحيث تقدر تذاكر منه وتشرحه لأي حد،
> وتجاوب على أي سؤال في أي جزء. كل ملف، وكل function مهمة، وكل قرار تصميمي مشروح هنا.

---

## 📑 فهرس المحتويات

1. [نظرة عامة على المشروع](#1-نظرة-عامة-على-المشروع)
2. [الـ Technology Stack (التقنيات المستخدمة)](#2-الـ-technology-stack)
3. [هيكل المشروع (Project Structure)](#3-هيكل-المشروع)
4. [شرح كل ملف بالتفصيل](#4-شرح-كل-ملف-بالتفصيل)
5. [الـ Flow الكامل للتطبيق](#5-الـ-flow-الكامل-للتطبيق)
6. [الفيتشرز الجديدة بالتفصيل](#6-الفيتشرز-الجديدة-بالتفصيل)
7. [شرح المفاهيم التقنية المبسطة](#7-شرح-المفاهيم-التقنية-المبسطة)
8. [سيناريو تشغيل تجريبي (Demo)](#8-سيناريو-تشغيل-تجريبي)

---

## 1. نظرة عامة على المشروع

### هو بيعمل إيه؟
**ResumeAI Pro** تطبيق ويب (بيشتغل في المتصفح) بيساعد الباحث عن شغل. المستخدم بيرفع **الـ CV بتاعه**
(ملف PDF) و**الـ Job Description** (وصف الوظيفة اللي عايز يقدّم عليها)، والتطبيق بيعمل مجموعة حاجات
بالذكاء الاصطناعي:

- **تحليل (Analysis):** بيقارن الـ CV بالوظيفة، ويطلع نسبة تطابق (Match Score)، ونقاط القوة،
  والمهارات الناقصة، وكلمات مفتاحية (ATS Keywords) لازم تتضاف.
- **أسئلة إنترفيو (Interview):** بيولّد أسئلة متوقعة للمقابلة (تقنية، سلوكية، HR، سيناريوهات).
- **توليد CV مخصص (Generate CV):** بيعيد كتابة الـ CV وتحسينه ليكون متوافق مع الوظيفة و مع أنظمة الـ ATS.
- **شات (Chat):** مساعد ذكي بتسأله أي سؤال عن الـ CV بتاعك وفرصتك في الوظيفة.
- **وظائف (Jobs):** بيدوّر لك على وظائف حقيقية شغّالة دلوقتي (من LinkedIn, Wuzzuf, Indeed…) بتناسب
  مهاراتك، ويديك لينكات مباشرة تقدّم منها.

### بيحل مشكلة إيه؟
الباحث عن شغل بيواجه 3 مشاكل:
1. **مش عارف الـ CV بتاعه قوي قد إيه للوظيفة دي** → التطبيق بيحلّلها ويقيّمها.
2. **الـ CV مش متوافق مع أنظمة الـ ATS** (الأنظمة اللي الشركات بتستخدمها لفلترة السير الذاتية أوتوماتيك)
   → التطبيق بيحسب نسبة تطابق الكلمات المفتاحية ويعيد كتابة الـ CV.
3. **بيضيّع وقت في البحث عن وظائف** → التطبيق بيجيبله وظائف جاهزة تناسبه.

### الفكرة الأساسية (التقنية)
المشروع مبني على تقنية اسمها **RAG = Retrieval-Augmented Generation**. باختصار:
بدل ما نبعت الـ CV والوظيفة كاملين للـ AI (وده مكلّف وبيتعدى حدود الذاكرة)، إحنا:
1. بنقسّم النصوص لقطع صغيرة (Chunks).
2. بنحوّل كل قطعة لأرقام (Embeddings / Vectors).
3. بنخزّنها في قاعدة بيانات متجهات (FAISS).
4. لما نحتاج معلومة، بنجيب أكتر القطع علاقة بالموضوع (Semantic Search) ونبعتها بس للـ AI.

ده بيخلّي الإجابات أدق والتكلفة أقل. (فيه شرح مفصّل للـ RAG في [القسم 7](#7-شرح-المفاهيم-التقنية-المبسطة)).

### مبدأ مهم في التصميم: مزوّدين مع خطة بديلة (Fallback)
المشروع مصمّم إن كل خدمة خارجية ليها بديل:
- **الـ LLM (العقل):** الأساسي **Groq** (سحابي وسريع) → لو فشل، بيستخدم **Ollama** (محلي على جهازك).
- **البحث عن وظائف:** الأساسي **JSearch** (بيغطي مصر/الشرق الأوسط) → البديل **Adzuna**.

---

## 2. الـ Technology Stack

هنا كل تقنية وليه اخترناها ودورها بالظبط:

| التقنية | النوع | دورها في المشروع | ليه هي بالذات؟ |
|---|---|---|---|
| **Streamlit** | Frontend / UI | بناء واجهة الموقع كلها بالبايثون من غير HTML/JS | سهلة جدًا، وبتحوّل كود بايثون لموقع تفاعلي بسرعة |
| **Groq** | LLM (سحابي) | العقل الأساسي اللي بيكتب التحليل والأسئلة والـ CV | **سريع جدًا** (استجابة في ثانية) وليه Free tier |
| **Ollama** | LLM (محلي) | بديل احتياطي بيشتغل على جهازك من غير إنترنت | خصوصية كاملة + شغّال أوفلاين |
| **LangChain** | Orchestration | بيربط بين الـ Prompts والـ LLM والـ Retrieval | يوحّد التعامل مع أي LLM وأي Vector DB |
| **FAISS** | Vector Database | بيخزّن الـ Embeddings ويعمل بحث دلالي سريع | مجاني، بيشتغل على الـ CPU، وسريع جدًا |
| **sentence-transformers** | Embeddings | بيحوّل النصوص لأرقام (vectors) محليًا | موديل صغير (`all-MiniLM-L6-v2`) وسريع ومجاني |
| **pdfplumber** | PDF Parsing | بيقرأ نص الـ CV من ملفات الـ PDF | أدق من غيره في التعامل مع الجداول والأعمدة |
| **reportlab** | PDF Generation | بيولّد ملفات PDF للتقرير والـ CV للتحميل | مكتبة بايثور خالصة من غير برامج خارجية |
| **JSearch (RapidAPI)** | Jobs API | بيجيب الوظائف الحقيقية (بيغطي مصر/MENA) | بيجمّع من LinkedIn/Wuzzuf/Indeed مع لينكات مباشرة |
| **Adzuna** | Jobs API (بديل) | مصدر وظائف احتياطي | مجاني، رسمي — بس مش بيغطي مصر |
| **requests** | HTTP Client | بيكلّم الـ APIs الخارجية (JSearch/Adzuna) | المكتبة القياسية لطلبات الإنترنت |
| **python-dotenv** | Config | بيقرأ المفاتيح السرية من ملف `.env` | يفصل المفاتيح عن الكود |

### تفصيل أكتر لدور كل تقنية

- **الفرق بين Embeddings و LLM:** (مهم جدًا)
  - **Embeddings** (زي `all-MiniLM-L6-v2`): وظيفتها بس تحوّل النص لأرقام عشان نقارن التشابه.
    مش بتكتب ولا بتفهم — بتقيس القُرب المعنوي بين النصوص. بتشتغل **محليًا ومجانًا**.
  - **LLM** (زي Groq): ده العقل اللي **بيكتب ويفكّر ويولّد نص جديد** (تحليل، أسئلة، CV).
  - يعني: الـ Embeddings بتلاقي المعلومة المناسبة، والـ LLM بيستخدمها ويكتب الرد.

---

## 3. هيكل المشروع

```
resume-ai/
├── app.py                      ← نقطة البداية + الراوتر (يوزّع على الصفحات)
├── requirements.txt            ← قايمة المكتبات المطلوبة
├── .env                        ← المفاتيح السرية (GROQ_API_KEY, JSEARCH_API_KEY)
├── .gitignore                  ← ملفات مستبعدة من Git
│
├── backend/                    ← العقل والمنطق (مفيهوش أي UI)
│   ├── __init__.py             ← ملف فاضي (بيخلّي backend حزمة/package)
│   ├── rag_pipeline.py         ← المايسترو اللي بينسّق كل حاجة
│   ├── pdf_processor.py        ← قراءة الـ PDF وتقطيعه
│   ├── vector_store.py         ← الـ Embeddings + FAISS
│   ├── llm_engine.py           ← التعامل مع Groq/Ollama + الـ Prompts
│   └── job_search.py           ← 🆕 البحث عن وظائف (JSearch/Adzuna)
│
├── frontend/                   ← صفحات الواجهة (كل صفحة ملف)
│   ├── styles.py               ← التنسيقات (CSS) ودوال مساعدة
│   ├── sidebar.py              ← القائمة الجانبية + حالة المزوّد
│   ├── upload_page.py          ← صفحة رفع الملفات
│   ├── analysis_page.py        ← صفحة التحليل
│   ├── interview_page.py       ← صفحة أسئلة الإنترفيو
│   ├── cv_page.py              ← صفحة توليد الـ CV
│   ├── chat_page.py            ← صفحة الشات
│   ├── jobs_page.py            ← 🆕 صفحة الوظائف
│   └── about_page.py           ← صفحة "عن التطبيق"
│
├── utils/                      ← أدوات مساعدة عامة
│   ├── __init__.py             ← ملف فاضي (package marker)
│   ├── helpers.py              ← دوال مساعدة (logging, تنظيف نص، تحقق)
│   ├── pdf_export.py           ← تحويل التقرير/الـ CV لـ PDF
│   └── ats_score.py            ← 🆕 حساب نسبة تطابق الكلمات المفتاحية
│
└── scripts/
    └── verify_cv.py            ← 🆕 أداة اختبار جودة الـ CV المولّد (Harness)
```

**قاعدة ذهبية في التصميم:** الـ `backend` **مبيعرفش حاجة عن Streamlit** خالص. ده بيخلّي المنطق
قابل لإعادة الاستخدام في أي واجهة تانية، والـ `frontend` بس هو اللي بيستدعي الـ backend.

---

## 4. شرح كل ملف بالتفصيل

### 🗂️ `app.py` — نقطة البداية والراوتر

**المسؤولية:** أول ملف بيشتغل لما تعمل `streamlit run app.py`. بيجهّز كل حاجة ويوزّع على الصفحات.

**أهم الأجزاء:**
- **تحميل الـ `.env`:** بيقرأ المفاتيح السرية أول حاجة عن طريق `load_dotenv()`.
- **`get_pipeline()`:** بيبني نسخة **واحدة** (Singleton) من الـ `RAGPipeline` ويخزّنها بـ
  `@st.cache_resource`. يعني الـ pipeline بتتبني مرة واحدة وتفضل شغّالة عبر كل الصفحات — ده مهم
  عشان الـ FAISS index وحالة المزوّد تفضل محفوظة. هنا كمان بيقرأ مفاتيح Groq و JSearch و Adzuna
  من البيئة ويمرّرها للـ pipeline.
- **`init_session_state()`:** بيهيّئ كل متغيرات الجلسة (`st.session_state`) بقيم افتراضية:
  `resume_text`, `job_text`, `analysis_report`, `match_score`, `ats_coverage`, `generated_cv`,
  `job_matches`… إلخ. الـ session_state ده هو "الذاكرة" اللي بتفضل محفوظة طول ما المستخدم فاتح التطبيق.
- **`main()`:** بيحقن الـ CSS، بيهيّئ الـ state، بيجيب الـ pipeline، بيرسم الـ sidebar (اللي بترجع
  اسم الصفحة المختارة)، وبعدين بـ `if/elif` بيستدعي دالة رسم الصفحة المناسبة:
  `upload → analysis → interview → cv → chat → jobs → about`.

**بيتكلم مع:** كل ملفات الـ `frontend` (بيستدعي دوال `render_*`) والـ `RAGPipeline`.

---

### 🧠 مجلد `backend/`

#### `backend/rag_pipeline.py` — المايسترو (المنسّق)

**المسؤولية:** ده **قلب المشروع**. الكلاس `RAGPipeline` بيجمّع المكوّنات التلاتة (PDF processor,
vector store, LLM engine) + مزوّد الوظائف، وبيقدّم دوال عالية المستوى للواجهة تستخدمها.

**أهم الـ Classes/Functions:**
- **`__init__(...)`:** بيبني المكوّنات:
  - `self.pdf_processor = PDFProcessor(...)`
  - `self.vector_store = VectorStoreManager(...)`
  - `self.llm_engine = LLMEngine(...)`
  - `self.job_search`: بيختار المزوّد — لو فيه `jsearch_api_key` يبقى **JSearchProvider** (أساسي)،
    وإلا لو فيه بيانات Adzuna يبقى **AdzunaProvider**، وإلا `None` (الفيتشر متعطّل).
- **`ingest_resume_pdf(pdf_bytes, filename)`:** بتاخد بايتات الـ PDF وترجّع `(النص الخام, قطع Document)`.
- **`ingest_job_description_pdf / ingest_job_description_text`:** نفس الفكرة للوظيفة (PDF أو نص ملصوق).
- **`build_index(resume_docs, job_docs)`:** بتدمج قطع الـ CV والوظيفة، وتبني **FAISS index** واحد
  عشان نقدر نعمل بحث دلالي عبر الاتنين.
- **`run_analysis(resume_text, job_text)`:** ⭐ (اتعدّلت في إصلاحات الـ ATS)
  1. بتجيب قطع مهمة من الـ FAISS (retrieval).
  2. بتطلب من الـ LLM تقرير تحليل نصّي.
  3. **بتحسب نسبة تطابق حقيقية محليًا** عن طريق `keyword_coverage` (مش رقم من الـ LLM).
  - بترجّع `(report, score, coverage)` حيث `coverage` فيه المطابق والناقص.
- **`generate_interview_questions(...)`:** بتجيب context وتطلب أسئلة الإنترفيو من الـ LLM.
- **`generate_cv(resume_text, job_text)`:** ⭐ (اتعدّلت)
  - بتحسب الكلمات المفتاحية **الناقصة** من الـ CV عن طريق `keyword_coverage`، وتمرّرها للـ LLM
    عشان يدمجها في الـ CV الجديد. ده بيربط توليد الـ CV بتحليل الكلمات المفتاحية.
- **`chat(question)`:** بترجّع رد المساعد الذكي (لازم الـ index يكون متبني الأول).
- **`find_jobs(resume_text, job_text, location, limit)`:** 🆕
  1. بتستخرج بروفايل بحث من الـ CV عن طريق الـ LLM.
  2. بتبني query (المسمى الوظيفي + أهم keywords).
  3. بتنادي `self.job_search.search(...)`.
  4. بترجّع dict فيه `status` و `jobs`. **بترمي أي error جوّه** (مبتوقعش) عشان الواجهة تعرض أي حالة.
- **`check_system_health()`:** بتفحص حالة المكوّنات (Ollama, embeddings, vector store).

**بيتكلم مع:** كل حاجة تقريبًا — الـ frontend بيستدعيه، وهو بيستدعي الـ 4 مكوّنات + `ats_score`.

---

#### `backend/pdf_processor.py` — قراءة وتقطيع الـ PDF

**المسؤولية:** يستخرج النص من الـ PDF ويقسّمه لقطع صغيرة (chunks) جاهزة للـ Embedding.

**أهم الدوال (كلاس `PDFProcessor`):**
- **`extract_text_from_bytes(pdf_bytes, source_name)`:** بيفتح الـ PDF بـ **pdfplumber** ويقرأ نص
  كل صفحة ويجمّعهم. لو صفحة رجعت فاضية (يعني ممكن تكون صورة/scanned) بيسجّل تحذير.
- **`create_documents_from_text(text, metadata)`:** بيستخدم `RecursiveCharacterTextSplitter` من
  LangChain عشان يقسّم النص لقطع (كل قطعة ~800 حرف مع تداخل 150 حرف بين القطع عشان المعنى ميضيعش
  عند الحواف). بيرجّع list من `Document` objects.
- **`process_pdf_bytes(...)`:** الدالة الكاملة: bytes → نص → قطع. بتحط metadata فيها
  `{source, type}` (type يبقى "resume" أو "job_description").
- **`process_plain_text(...)`:** نفس الفكرة بس لنص ملصوق (مش PDF).
- **`get_page_count(pdf_bytes)`:** بيرجّع عدد صفحات الـ PDF.

**ليه التقطيع (Chunking)؟** لأن الـ Embeddings بتشتغل أحسن على قطع صغيرة، والبحث الدلالي بيبقى أدق
لما نجيب "الفقرة المهمة" بدل الملف كله.

**بيتكلم مع:** `rag_pipeline.py` بيستخدمه في مرحلة الـ ingestion.

---

#### `backend/vector_store.py` — الـ Embeddings و FAISS

**المسؤولية:** يحوّل القطع لأرقام (vectors) ويخزّنها في FAISS ويعمل بحث دلالي.

**أهم الدوال (كلاس `VectorStoreManager`):**
- **`embeddings` (property):** بتحمّل موديل `all-MiniLM-L6-v2` **مرة واحدة** (lazy loading) وتكاش.
  الموديل بيتحمّل محليًا وبيتخزّن على الجهاز، فبعد أول مرة مش محتاج إنترنت.
- **`create_vector_store(documents)`:** بياخد القطع، يحوّلها لـ vectors (384 رقم لكل قطعة)، ويبني
  FAISS index جديد.
- **`similarity_search(query, k)`:** بيحوّل السؤال لـ vector، ويجيب أقرب `k` قطع معنويًا (Cosine similarity).
- **`get_retriever(k)`:** بيرجّع كائن Retriever متوافق مع LangChain (بيُستخدم في الشات).
- **`save_index / load_index`:** لحفظ/تحميل الـ index من على الديسك (موجودين بس مش مستخدمين في الـ flow الحالي).
- **`is_ready` (property):** بيرجّع True لو الـ index اتبنى.
- **`reset()`:** بيمسح الـ index من الذاكرة.

**ليه FAISS؟** لأنه بيشتغل على الـ CPU من غير GPU، سريع جدًا في البحث عن أقرب المتجهات، ومحتاجش سيرفر.

**بيتكلم مع:** `rag_pipeline.py` (بناء الـ index والبحث).

---

#### `backend/llm_engine.py` — عقل الذكاء الاصطناعي (Groq/Ollama)

**المسؤولية:** يتعامل مع الـ LLMs، ويحتوي على كل الـ **Prompts** (التعليمات اللي بنبعتها للموديل)،
وينفّذ منطق الـ **Fallback** (Groq → Ollama).

**الـ Prompts الموجودة (قوالب جاهزة):**
- `ANALYSIS_PROMPT`: بيطلب تقرير تحليل بصيغة محددة (Match Score, Strengths, Missing Skills…).
- `INTERVIEW_PROMPT`: بيطلب أسئلة إنترفيو مقسّمة لأقسام.
- `CV_GENERATION_PROMPT`: ⭐ (اتعدّل بالكامل في إصلاحات الـ ATS) بيطلب CV بصيغة Markdown
  بعناوين قياسية، مع قواعد صارمة (يحافظ على المصطلحات التقنية بالظبط، ممنوع أي placeholder بين أقواس).

**أهم الدوال (كلاس `LLMEngine`):**
- **`_get_groq_llm()` / `_get_ollama_llm()`:** بيحمّلوا الموديل عند الحاجة (lazy).
- **`_invoke_with_fallback(template, inputs)`:** ⭐ القلب. بيجرّب **Groq** الأول؛ لو فشل لأي سبب
  (مفيش مفتاح، نت، rate limit)، بينتقل لـ **Ollama**. لو الاتنين فشلوا بيرمي error واضح. وبيسجّل
  المزوّد النشط في `self.active_provider` عشان الـ sidebar يعرضه.
- **`analyze_resume(...)`:** بيملأ `ANALYSIS_PROMPT` وينفّذه. (دلوقتي بيبعت **النص الكامل** بعد إزالة
  التقطيع — بحد أقصى `MAX_RESUME_CHARS=18000`).
- **`generate_interview_questions(...)`:** يولّد الأسئلة.
- **`generate_cv(resume_text, job_text, context_documents, keywords)`:** ⭐ (اتعدّلت) بتاخد الآن
  **`keywords`** (الكلمات الناقصة) وتمرّرها للـ prompt، وبتبعت النص الكامل.
- **`extract_job_search_profile(resume_text, job_text)`:** 🆕 بتطلب من الـ LLM يرجّع **JSON** فيه
  `{job_title, keywords, seniority, location}` عشان نستخدمها في البحث عن وظائف. لو فشل، فيه
  **fallback محلي** بيستخرج keywords من `ats_score`.
- **`chat(question, retriever)`:** بينفّذ محادثة مع سياق من الـ retriever + تاريخ المحادثة.
- **`extract_match_score(text)`:** (قديمة) كانت بتقرأ رقم من كلام الـ LLM بـ regex — **مش مستخدمة
  دلوقتي** كمصدر للنتيجة (اتستبدلت بالحساب الحقيقي).

**ملاحظة تصميمية:** ثابتين `MAX_RESUME_CHARS=18000` و`MAX_JOB_CHARS=12000` أُضيفوا كـ "سقف أمان"
بدل التقطيع القديم القاسي — الـ CV العادي أصغر من كده بكتير فعمليًا بيتبعت كامل.

**بيتكلم مع:** `rag_pipeline.py` (بيستدعيه)، و`sidebar.py` (بيقرأ حالة المزوّد).

---

#### `backend/job_search.py` — 🆕 البحث عن وظائف

**المسؤولية:** يجيب وظائف حقيقية من مصادر خارجية، خلف واجهة مجرّدة عشان نقدر نبدّل المصدر بسهولة.

**المكوّنات:**
- **`JobPosting` (dataclass):** شكل موحّد لأي وظيفة: `title, company, location, url, source,
  snippet, salary`. وفيه `as_dict()` عشان تتخزّن في الكاش.
- **`JobSearchProvider` (ABC):** الواجهة المجرّدة — أي مصدر لازم يعمل `search(query, location, limit)`.
- **`JSearchProvider`:** ⭐ المصدر الأساسي (RapidAPI). بيغطّي **مصر/الشرق الأوسط**.
  - بينادي endpoint **`/search-v2`** (مهم: الـ `/search` القديم اتشال).
  - بيبعت الـ location جوّه الـ query، والـ country كـ parameter.
  - بيتعامل مع أكواد الأخطاء: 401/403 (مفتاح غلط)، 429 (تعدّيت الحد)، وباقي الأخطاء.
  - بيقرأ الرد من `data.jobs[]`، ويحوّل كل وظيفة لـ `JobPosting`.
- **`AdzunaProvider`:** المصدر البديل (مجاني، رسمي) — بس **مش بيغطّي مصر**.
- **ثوابت:** `JSEARCH_COUNTRIES` (قايمة دول أولها مصر/MENA)، و`ADZUNA_COUNTRIES`.

**بيتكلم مع:** `rag_pipeline.py` (بينشئه ويستخدمه)، و`jobs_page.py` (بيستخدمه مباشرة مع الكاش).

---

### 🎨 مجلد `frontend/`

#### `frontend/styles.py` — التنسيقات
**المسؤولية:** يحقن CSS للثيم الغامق والأزرار، وفيه دوال مساعدة صغيرة:
- **`inject_css()`:** بيحط كل الـ CSS.
- **`score_verdict(score)`:** بيرجّع حكم نصّي حسب النسبة ("Strong Match ✅" … إلخ).
- **`provider_badge_html(provider)`:** بيرجّع HTML badge للمزوّد النشط (Groq/Ollama).

#### `frontend/sidebar.py` — القائمة الجانبية
**المسؤولية:** التنقل بين الصفحات + عرض حالة الجلسة + حالة المزوّد.
- **`render_sidebar(pipeline)`:** بيرسم أزرار التنقل (Upload, Analysis, Interview, CV, Chat,
  **Jobs 🆕**, About)، بيعرض حالة الجلسة (Resume/Job/Index/Analysis + النسبة)، بيعرض badge المزوّد،
  وفيه خانة لإدخال مفتاح Groq وقت التشغيل، وزرار "Reset Session" (بيمسح كل الـ state). بيرجّع اسم الصفحة الحالية.

#### `frontend/upload_page.py` — صفحة رفع الملفات
**المسؤولية:** رفع الـ CV والوظيفة وبدء التحليل.
- **`render_upload_page(pipeline)`:** عمودين — رفع الـ CV، ورفع/لصق الوظيفة. لما ترفع، بينادي
  `pipeline.ingest_*` ويخزّن النتيجة في الـ state. وفيه زرار "Analyze My Profile" اللي بيبني الـ index
  (`build_index`) وبعدين ينادي `run_analysis` ويخزّن `(report, score, coverage)` وينقلك لصفحة التحليل.

#### `frontend/analysis_page.py` — صفحة التحليل
**المسؤولية:** عرض تقرير التحليل بشكل منظّم.
- **`_section(text, header)`:** دالة بتستخرج نقاط قسم معيّن من التقرير النصّي (بـ regex).
- **`render_analysis_page(pipeline)`:** بيعرض النسبة + شريط تقدّم، وتقسيم لعمودين (Strengths, Missing
  Skills, ATS Keywords…)، والتوصية النهائية، وزراير تحميل PDF/TXT. ⭐ **أُضيف قسم "Keyword coverage
  detail"** بيعرض الكلمات المطابقة والناقصة (شفافية النتيجة الحقيقية).

#### `frontend/interview_page.py` — صفحة الإنترفيو
- **`_parse(text, header)`:** بتفصل الأسئلة حسب القسم.
- **`render_interview_page(pipeline)`:** زرار توليد الأسئلة، وبيعرضها في **تابات** حسب النوع
  (Technical, Behavioral, HR, Scenario, Ask Them) + نصايح.

#### `frontend/cv_page.py` — صفحة توليد الـ CV
- **`render_cv_page(pipeline)`:** زرار توليد، بيبني الـ index لو مش متبني، وبينادي `generate_cv`،
  ويعرض النتيجة في تابين (Preview / Raw Markdown)، وزراير تحميل PDF/Markdown.

#### `frontend/chat_page.py` — صفحة الشات
- **`render_chat_page(pipeline)`:** واجهة شات، أسئلة جاهزة (starters)، بينادي `pipeline.chat`،
  ويحفظ تاريخ المحادثة، وفيه تصدير للمحادثة.

#### `frontend/jobs_page.py` — 🆕 صفحة الوظائف
**المسؤولية:** البحث عن وظائف وعرضها.
- **`_cached_search(...)`:** دالة مكاشة بـ `@st.cache_data(ttl=1800)` — بتنفّذ بحث JSearch وتخزّن
  النتيجة 30 دقيقة (عشان تحمي حصة الـ API المجانية).
- **`_has_jsearch()`:** بتتأكد إن مفتاح JSearch موجود.
- **`render_jobs_page(pipeline)`:** لو مفيش مفتاح → بتعرض تعليمات الحصول عليه + خانة إدخال. لو موجود
  → قايمة اختيار الدولة (افتراضي مصر `eg`)، خانة المدينة، وزرار البحث. لما تبحث: بتستخرج بروفايل من
  الـ CV، تبني query، تنادي `_cached_search`، وتعرض كل وظيفة في كارت مع زرار **"View & Apply →"**.

#### `frontend/about_page.py` — صفحة "عن التطبيق"
- **`render_about_page()`:** صفحة توثيق ثابتة — جدول التقنيات، مخطط الـ Fallback، خطوات الـ RAG، شرح مبسّط.

---

### 🔧 مجلد `utils/`

#### `utils/helpers.py` — أدوات عامة
- **`configure_logging(level)`:** ⭐ (المستخدمة فعليًا) بتظبط الـ logging وتكتم مكتبات مزعجة.
- دوال تانية موجودة بس **غير مستخدمة حاليًا**: `clean_text`, `truncate_text`, `count_words`,
  `extract_key_phrases`, `validate_pdf_bytes`, `validate_text_input`, `safe_get`, `format_file_size`.

#### `utils/pdf_export.py` — تصدير PDF
**المسؤولية:** يحوّل تقرير التحليل والـ CV (Markdown) لملفات PDF.
- **`_strip_placeholders(text)`:** 🆕⭐ بيشيل أي نص بين أقواس مربعة `[...]` (زي `[email]`) عشان
  الـ placeholders الفاضية عمرها ما تظهر في الـ PDF (ده جزء من إصلاح الـ ATS).
- **`text_report_to_pdf_bytes(report)`:** يحوّل تقرير التحليل لـ PDF.
- **`markdown_cv_to_pdf_bytes(cv_markdown)`:** ⭐ يحوّل الـ CV (Markdown) لـ PDF أنيق. بينظّف
  الـ placeholders الأول، وبيتعامل مع العناوين والنقاط.

#### `utils/ats_score.py` — 🆕 حساب نسبة تطابق الكلمات
**المسؤولية:** يحسب نسبة ATS **حقيقية وشفافة** محليًا (مش تخمين من الـ LLM).
- **`extract_keywords(text, max_keywords)`:** بيستخرج الكلمات المفتاحية المهمة من نص (بيشيل
  الكلمات الشائعة/الحشو عن طريق قايمة `_STOPWORDS`، وبيتعامل مع المصطلحات التقنية زي `CI/CD` و`node.js`).
- **`keyword_coverage(job_text, resume_text)`:** ⭐ القلب. بيجيب كلمات الوظيفة، يشوف كام واحدة
  موجودة في الـ CV، ويرجّع `{score, matched, missing, total}`. النسبة = المطابق ÷ الإجمالي × 100.

---

### 🧪 `scripts/verify_cv.py` — 🆕 أداة التحقق (Harness)
**المسؤولية:** أداة مستقلة (مش جزء من التطبيق) بتثبت **بالأرقام** إن الـ CV المولّد بيحافظ على المحتوى.
- بتقارن **تغطية الكلمات** (CV أصلي vs مولّد)، **الحجم** (عدد الحروف/الكلمات)، وبتعمل **إعادة استخراج
  من الـ PDF** بـ pdfplumber عشان تشوف اللي الـ ATS الحقيقي هيقراه، وتفحص لو فيه placeholders متسربة.
- بتشتغل بأمر: `python scripts/verify_cv.py --resume cv.pdf --job job.txt`.

---

### ملفات الإعداد
- **`requirements.txt`:** كل المكتبات (streamlit, langchain, groq, faiss-cpu, sentence-transformers,
  torch, pdfplumber, reportlab, python-dotenv, **requests** 🆕…).
- **`.env`:** المفاتيح السرية — `GROQ_API_KEY`, `JSEARCH_API_KEY`, `JSEARCH_COUNTRY=eg`. (مستبعد من Git).
- **`.gitignore`:** بيستبعد `.env` و`__pycache__` و`data/faiss_index/`.
- **`backend/__init__.py` و`utils/__init__.py`:** ملفات فاضية بتخلّي المجلد "package" يتـ import.

---

## 5. الـ Flow الكامل للتطبيق

### التشغيل (Startup)
1. `streamlit run app.py` → يقرأ `.env` → يظبط الـ logging → يبني `RAGPipeline` (مرة واحدة).
2. الـ pipeline بيبني: PDFProcessor + VectorStoreManager + LLMEngine + مزوّد الوظائف.
3. `main()` بيرسم الـ sidebar ويوزّع على الصفحة المختارة.

### المسار الأساسي (خطوة بخطوة)

```
[1] Upload Page
     المستخدم يرفع CV (PDF) + Job Description
       ↓ ingest_resume_pdf / ingest_job_description_*
     PDFProcessor: PDF → نص → قطع (Documents) + metadata
       ↓ يتخزّن في session_state

[2] زرار "Analyze My Profile"
       ↓ build_index(resume_docs, job_docs)
     VectorStoreManager: القطع → Embeddings → FAISS index
       ↓ run_analysis(resume_text, job_text)
     (أ) similarity_search يجيب أهم القطع
     (ب) LLMEngine.analyze_resume → Groq (أو Ollama) → تقرير نصّي
     (ج) ats_score.keyword_coverage → نسبة حقيقية + matched/missing
       ↓ يتخزّن (report, score, coverage) وينقل لصفحة Analysis

[3] Analysis Page
     يعرض النسبة + نقاط القوة/الضعف + الكلمات المطابقة والناقصة + تحميل PDF

[4] Interview Page
     generate_interview_questions → Groq → أسئلة مقسّمة في تابات

[5] Generate CV Page
     generate_cv:
       - keyword_coverage يجيب الكلمات الناقصة
       - LLMEngine.generate_cv يمرّرها للـ prompt → CV محسّن (Markdown)
       - markdown_cv_to_pdf_bytes → PDF للتحميل (بعد تنظيف placeholders)

[6] Chat Page
     pipeline.chat → retriever يجيب سياق → LLM يرد (لازم الـ index متبني)

[7] Jobs Page 🆕
     extract_job_search_profile (الـ CV → JSON) → بناء query →
     JSearchProvider.search (/search-v2) → وظائف حقيقية + لينكات تقديم
```

**نقطة مهمة:** الـ pipeline كائن واحد (Singleton)، فالـ FAISS index وحالة المزوّد وتاريخ الشات
بيفضلوا محفوظين عبر الصفحات طول الجلسة.

---

## 6. الفيتشرز الجديدة بالتفصيل

### 🆕 أ) فيتشر الوظائف (Jobs Feature) — من الألف للياء

**الهدف:** بعد ما نحلّل الـ CV، نجيب وظائف حقيقية شغّالة تناسب مهارات المستخدم مع لينكات مباشرة.

**الخطوات بالتفصيل:**

1. **استخراج بروفايل من الـ CV:**
   `LLMEngine.extract_job_search_profile(resume_text, job_text)` بيطلب من Groq يرجّع **JSON**:
   ```json
   {"job_title": "Python Developer", "keywords": ["Python","Django","SQL"],
    "seniority": "mid", "location": "Cairo"}
   ```
   لو الـ LLM فشل أو رجّع رد مش JSON، فيه **fallback** بياخد keywords من `ats_score` — يعني الفيتشر
   عمره ما بيقع.

2. **بناء الـ Query:**
   في `find_jobs` / `jobs_page`: `query = job_title + أهم 4 keywords`. مثلًا: "Python Developer Django SQL".

3. **استدعاء JSearch API:**
   `JSearchProvider.search(query, location, limit)`:
   - Endpoint: `https://jsearch.p.rapidapi.com/search-v2`
   - Headers: `X-RapidAPI-Key` + `X-RapidAPI-Host`.
   - Params: `query` (فيه الـ location)، `country` (مثلًا `eg`)، `page`.
   - الرد: `data.jobs[]` — كل وظيفة فيها `job_title, employer_name, job_apply_link, job_city…`.
   - بنحوّل كل وظيفة لـ `JobPosting` موحّد.

4. **الكاش:**
   `_cached_search` بيخزّن النتيجة **30 دقيقة** (`ttl=1800`) عشان لو بحثت نفس البحث تاني ميستهلكش
   من حصتك المجانية (~200 طلب/شهر).

5. **العرض:**
   كل وظيفة في كارت: العنوان + الشركة + المكان + المصدر (Wuzzuf/LinkedIn…) + الراتب لو موجود +
   زرار **"View & Apply →"** بيوديك للإعلان الأصلي.

**قصة تقنية مهمة (Debugging حصل فعلًا):** أول ما جرّبنا، الـ `/search` رجّع **404 "Endpoint does not
exist"**، رغم إن المفتاح صح. اكتشفنا إن JSearch **غيّر الـ endpoint لـ `/search-v2`** بشكل رد مختلف
(`data.jobs[]` بدل `data[]`). صلّحنا ده والفيتشر اشتغل ورجّع وظائف مصرية حقيقية من Wuzzuf وLinkedIn.

**ليه JSearch مش Adzuna؟** Adzuna مجاني ورسمي بس **مبيغطّيش مصر/الشرق الأوسط**. JSearch بيجمّع من
Google for Jobs (اللي بيضم Wuzzuf وLinkedIn وIndeed) فبيغطّي مصر كويس. سيبنا Adzuna كبديل في الكود.

---

### 🆕 ب) إصلاحات الـ ATS الخمسة

كانت المشكلة: المستخدم جرّب CV أصلي على فاحص ATS خارجي وجاب **85%**، وبعد ما طبّق تعديلات التطبيق،
النسبة **نزلت لـ 65%**. اكتشفنا إن التطبيق نفسه كان بيضر الـ CV. دي الإصلاحات:

#### الإصلاح 1 — إزالة التقطيع الصامت (Truncation)
- **المشكلة:** في `llm_engine.py` كان الكود بيقص الـ CV لأول ~3000 حرف (`resume_text[:3000]`)
  والوظيفة لـ 2000 حرف **قبل** ما الموديل يشوفهم. يعني نص الـ CV (مهارات، شهادات، خبرات في الآخر)
  كان بيتشال → كلمات مفتاحية بتضيع → النسبة الحقيقية تنزل.
- **الحل:** شيلنا التقطيع، وحطينا "سقف أمان" عالي جدًا (`MAX_RESUME_CHARS=18000`, `MAX_JOB_CHARS=12000`).
  الـ CV العادي أصغر من كده بكتير، فعمليًا بيتبعت **كامل**.
- **الكود اللي اتغير:** في `analyze_resume`, `generate_interview_questions`, `generate_cv` —
  استبدلنا `[:3000]/[:2500]/[:2000]` بالثوابت الجديدة.

#### الإصلاح 2 — توليد CV واعي بالكلمات المفتاحية
- **المشكلة:** كان توليد الـ CV **منفصل تمامًا** عن تحليل الكلمات المفتاحية. والـ prompt كان بيقول
  "خليك مختصر" (concise) → الاختصار بيقلّل الكلمات → يضر تطابق الـ ATS. وكمان الموديل كان بيعيد صياغة
  المصطلحات (يحوّل "JavaScript" لـ "JS") فيضيّع التطابق الحرفي.
- **الحل:**
  - `RAGPipeline.generate_cv` بقى يحسب الكلمات **الناقصة** (`coverage["missing"]`) ويمرّرها للـ LLM.
  - أعدنا كتابة `CV_GENERATION_PROMPT` بقواعد صارمة: **يحافظ على المصطلحات التقنية بالظبط** (ممنوع
    اختصار/إعادة صياغة أسماء التقنيات)، **ممنوع حذف مهارات بحجة الاختصار**، ويدمج الكلمات الناقصة
    لو الخلفية بتدعمها.
- **الكود اللي اتغير:** `generate_cv` في `llm_engine.py` (باراميتر `keywords` جديد) و`rag_pipeline.py`،
  وقالب `CV_GENERATION_PROMPT`.

#### الإصلاح 3 — إصلاح قالب الـ PDF
- **المشكلة:** القالب القديم كان بيستخدم **عناوين غير قياسية** ("Core Skills", "Certifications & Tools")
  وفواصل غريبة (`·` و`—` و`|`) — دي بتلخبط أنظمة الـ ATS. وكمان كان ممكن يظهر placeholders زي
  `[email]` و`[phone]` لو الموديل ملاش البيانات.
- **الحل:**
  - عناوين **قياسية**: `Skills`, `Work Experience`, `Education`, `Certifications`.
  - فواصل عادية (فاصلة `,` وسطور) بدل `·/—/|`.
  - دالة `_strip_placeholders` في `pdf_export.py` بتشيل أي `[...]` قبل توليد الـ PDF **كضمان نهائي**.
- **الكود اللي اتغير:** `CV_GENERATION_PROMPT` + `_strip_placeholders` + استدعاؤها في `markdown_cv_to_pdf_bytes`.

#### الإصلاح 4 — نسبة ATS حقيقية بدل التخمين
- **المشكلة:** النسبة القديمة كانت **رقم بيخترعه الـ LLM** (`extract_match_score` بيقرأ رقم من كلام
  الموديل بـ regex) — مالهاش أي علاقة بأنظمة الـ ATS الحقيقية، عشان كده مكانتش بتحذّر المستخدم.
- **الحل:** ملف جديد `utils/ats_score.py` بيحسب **تغطية الكلمات المفتاحية** محليًا:
  نسبة كلمات الوظيفة الموجودة فعلًا في الـ CV. `run_analysis` بقى يرجّع النسبة دي + قايمة المطابق
  والناقص، وصفحة التحليل بتعرضهم بشفافية.
- **الكود اللي اتغير:** `ats_score.py` (جديد)، `run_analysis` في `rag_pipeline.py`، `analysis_page.py`،
  والـ callers في `upload_page.py`.

#### الإصلاح 5 — أداة التحقق (Verification Harness)
- **المشكلة:** مكانش فيه طريقة نثبت بيها إن التعديلات فعلًا بتحسّن (أو على الأقل ما بتضرش).
- **الحل:** `scripts/verify_cv.py` — بتقارن CV أصلي vs مولّد بـ 3 مقاييس: (1) فرق تغطية الكلمات
  (إيه اتكسب وإيه اتفقد)، (2) فرق الحجم (تكتشف التقطيع)، (3) إعادة استخراج من الـ PDF بـ pdfplumber
  (اللي الـ ATS الحقيقي هيشوفه) + فحص placeholders والعناوين القياسية.

**الخلاصة:** المشكلة كانت مزيج من **فقدان محتوى** (تقطيع + اختصار + توليد مش واعي بالكلمات) +
**قالب PDF مش ودود للـ ATS** + **نسبة وهمية** مبتحذّرش. الإصلاحات عالجت الأربعة.

---

## 7. شرح المفاهيم التقنية المبسطة

### إيه هو RAG؟
**RAG = Retrieval-Augmented Generation** (توليد مدعوم بالاسترجاع). بدل ما نبعت كل النص للـ AI،
بنقسّمه لقطع، نخزّنها، ونجيب بس القطع المهمة وقت السؤال ونبعتها للـ AI. الفايدة: دقة أعلى + تكلفة أقل +
نفضل جوّه حدود ذاكرة الموديل.

### الفرق بين Embeddings و LLM؟
- **Embeddings:** موديل بيحوّل النص لأرقام (vectors) عشان نقيس التشابه المعنوي. **مبيكتبش**.
- **LLM:** الموديل اللي **بيكتب ويفكّر** (يولّد تحليل/أسئلة/CV).
- المثال: الـ Embeddings بتلاقي الفقرة المناسبة، والـ LLM بيقراها ويكتب الرد.

### إيه فايدة FAISS؟
**FAISS** قاعدة بيانات متجهات (Vector DB) من Facebook. بتخزّن الـ Embeddings وتعمل **بحث دلالي**
سريع (تجيب أقرب المتجهات معنويًا). بتشتغل على الـ CPU من غير سيرفر، فمثالية لتطبيق محلي.

### إيه الـ Cosine Similarity؟
طريقة لقياس **التشابه المعنوي** بين متجهين (زاوية بينهم). كل ما القيمة أقرب لـ 1، النصين أقرب في المعنى.

### إيه الـ ATS؟ وإيه الـ ATS Score الحقيقي وإزاي بيتحسب دلوقتي؟
- **ATS = Applicant Tracking System:** نظام الشركات بتستخدمه لفلترة السير الذاتية أوتوماتيك، وبيعتمد
  كتير على **مطابقة الكلمات المفتاحية** بين الـ CV والوظيفة، وعلى إن الـ CV يكون **سهل القراءة آليًا**.
- **النسبة الحقيقية دلوقتي (`ats_score.keyword_coverage`):**
  1. نستخرج الكلمات المفتاحية من الوظيفة (مع تجاهل كلمات الحشو).
  2. نشوف كام كلمة منهم موجودة فعلًا في الـ CV.
  3. النسبة = (المطابق ÷ الإجمالي) × 100.
  - دي **شفافة** (بنعرض المطابق والناقص) و**محلية** (مفيش تخمين من AI).

### إيه الـ Fallback؟
خطة بديلة لو الخدمة الأساسية فشلت. عندنا: Groq → Ollama (للـ AI)، و JSearch → Adzuna (للوظائف).

### إيه الـ Prompt؟
النص/التعليمات اللي بنبعتها للـ LLM عشان نقوله يعمل إيه وبأي شكل. عندنا قوالب جاهزة (Prompt Templates)
للتحليل والأسئلة والـ CV.

---

## 8. سيناريو تشغيل تجريبي (Demo)

> خطوات عرض كل فيتشر لأول مرة. (الافتراض إن التطبيق شغّال على `http://localhost:8501`).

### التحضير
1. اتأكد إن ملف `.env` فيه `GROQ_API_KEY` و`JSEARCH_API_KEY` و`JSEARCH_COUNTRY=eg`.
2. شغّل: `streamlit run app.py` → افتح `http://localhost:8501`.
3. لاحظ في الـ sidebar badge **⚡ Groq** = المزوّد شغّال.

### الخطوة 1 — رفع الملفات (Upload)
1. من القائمة الجانبية اختر **📤 Upload**.
2. ارفع ملف الـ **CV (PDF)** في العمود الأول → هتظهر رسالة نجاح بعدد الصفحات والقطع.
3. في العمود التاني: ارفع **Job Description PDF** أو اختر "Paste Text" والصق وصف الوظيفة.
4. لما الاتنين يتحمّلوا، هيظهر زرار **🚀 Analyze My Profile**.

### الخطوة 2 — التحليل (Analysis)
1. اضغط **Analyze My Profile** → هيبني الـ index وبعدين يحلّل (خطوتين).
2. هينقلك أوتوماتيك لصفحة **📊 Analysis**.
3. شوف: **Match Score** (نسبة حقيقية)، شريط التقدّم، نقاط القوة، المهارات الناقصة.
4. افتح **"🔑 Keyword coverage detail"** → هتشوف الكلمات **المطابقة** و**الناقصة** (الشفافية).
5. جرّب زرار **⬇ Download PDF**.

### الخطوة 3 — أسئلة الإنترفيو (Interview)
1. من القائمة اختر **🎤 Interview** → اضغط **Generate Interview Questions**.
2. هتظهر الأسئلة في **تابات**: Technical, Behavioral, HR, Scenario, Ask Them.

### الخطوة 4 — توليد الـ CV (Generate CV)
1. اختر **📝 Generate CV** → اضغط **Generate Tailored CV**.
2. شوف الناتج في **Preview**، والـ **Raw Markdown** في التاب التاني.
3. لاحظ إن العناوين قياسية (Skills, Work Experience…) ومفيش أي `[placeholder]`.
4. حمّل الـ **PDF** — ده اللي المفروض تجرّبه على فاحص ATS خارجي.

### الخطوة 5 — الشات (Chat)
1. اختر **💬 Chat** → اضغط سؤال جاهز أو اكتب سؤالك (مثلًا: "هل أنا مؤهل للوظيفة دي؟").
2. المساعد هيرد بناءً على الـ CV والوظيفة. (لازم تكون عملت Analyze الأول عشان الـ index يكون متبني).

### الخطوة 6 — الوظائف (Jobs) 🆕
1. اختر **💼 Jobs**.
2. اختر الدولة (**Egypt `eg`** افتراضيًا)، واكتب مدينة اختياريًا (مثلًا **Cairo**)، واظبط عدد النتايج.
3. اضغط **🔍 Find Matching Jobs**.
4. هيظهر لك وظائف حقيقية من **Wuzzuf, LinkedIn, Jooble…** مع تفاصيلها.
5. اضغط **"View & Apply →"** في أي كارت → هيوديك للإعلان الأصلي للتقديم.

### الخطوة 7 — إعادة الضبط (Reset)
- من الـ sidebar اضغط **🔄 Reset Session** لو عايز تبدأ من الأول بـ CV تاني.

### (اختياري) تشغيل أداة التحقق
```bash
python scripts/verify_cv.py --resume my_cv.pdf --job job.txt
```
هتديك تقرير بالأرقام: فرق تغطية الكلمات + فرق الحجم + فحص الـ PDF — يثبت إن الـ CV المولّد بيحافظ على المحتوى.

---

## 🎓 خلاصة سريعة للمذاكرة

- **المشروع:** مساعد ذكي للباحث عن شغل (تحليل CV + أسئلة + توليد CV + شات + وظائف) مبني على **RAG**.
- **العقل:** Groq (أساسي) → Ollama (بديل). **البحث الدلالي:** sentence-transformers + FAISS.
- **الوظائف:** JSearch (بيغطّي مصر عبر `/search-v2`) → Adzuna (بديل).
- **إصلاحات الـ ATS:** (1) شيل التقطيع، (2) CV واعي بالكلمات، (3) قالب PDF قياسي بدون placeholders،
  (4) نسبة حقيقية شفافة، (5) أداة تحقق.
- **القاعدة الذهبية:** `backend` منطق نقي، `frontend` واجهة، والـ `RAGPipeline` هو المنسّق بينهم.
