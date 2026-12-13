"""User-interface texts in English and Turkish. t(key) returns the text in the language chosen in the sidebar."""

TEXTS = {
    "title": ("🧰 Preparedness Assistant", "🧰 Deprem Hazırlık Asistanı"),
    "subtitle": ("Earthquake preparedness for households in Turkey", "Türkiye'deki haneler için deprem hazırlığı"),
    "household": ("Household (SQLite)", "Hane (SQLite)"),
    "none": ("— none —", "— seçilmedi —"),
    "rag_settings": ("RAG settings", "RAG ayarları"),
    "chunking": ("Chunking", "Parçalama (chunking)"),
    "chunking_help": ("fixed = 800-char windows with overlap; section = split at the guide's headings",
                      "fixed = 800 karakterlik örtüşen pencereler; section = kılavuz başlıklarından bölme"),
    "rewrite": ("Query rewriting + multi-query", "Soruyu yeniden yazma + çoklu sorgu"),
    "rewrite_help": ("Turkish questions are translated first (opus-mt-tr-en), then rewritten by the LLM",
                     "Türkçe sorular önce çevrilir (opus-mt-tr-en), sonra dil modeli arama için yeniden yazar"),
    "hybrid": ("Hybrid search (BM25 + vectors)", "Hibrit arama (BM25 + vektör)"),
    "rerank": ("Reranking (bge-reranker-base)", "Yeniden sıralama (bge-reranker-base)"),
    "parent": ("Parent-document context", "Komşu parçaları ekle (parent-document)"),
    "corrective": ("Corrective filter (drop irrelevant chunks)", "Düzeltici filtre (alakasız parçaları at)"),
    "prompt": ("Prompt", "Prompt"),
    "api": ("Live USGS API", "Canlı USGS API"),
    "models": ("Models: Qwen2.5-1.5B + our QLoRA adapter (checklist), Qwen2.5-3B (answers), bge-small-en "
               "(embeddings), bge-reranker-base", "Modeller: Qwen2.5-1.5B + bizim QLoRA adapter (plan), Qwen2.5-3B "
               "(cevaplar), bge-small-en (embedding), bge-reranker-base"),
    "disclaimer": ("General preparedness guidance from a public guide. It does not replace AFAD or local "
                   "authorities. Households are synthetic demo data; everything runs locally.",
                   "Kamuya açık bir kılavuza dayanan genel hazırlık bilgisidir; AFAD'ın ve yerel yetkililerin "
                   "yerini tutmaz. Haneler örnek (sentetik) veridir; her şey bu bilgisayarda çalışır."),
    "translation_note": ("", "Türkçe metinler, kaynaklı İngilizce cevabın makine çevirisidir (opus-mt-tc-big-en-tr)."),
    "loading": ("Loading models (first time only)…", "Modeller yükleniyor (yalnızca ilk açılışta)…"),
    "tab_plan": ("📋 My preparedness plan", "📋 Hazırlık planım"),
    "tab_ask": ("💬 Ask the guide", "💬 Kılavuza sor"),
    "tab_how": ("🧭 How it works", "🧭 Nasıl çalışır?"),
    "tab_data": ("🗂️ Data sources", "🗂️ Veri kaynakları"),
    "tab_eval": ("📊 Evaluation", "📊 Değerlendirme"),
    "choose_household": ("Choose a household in the sidebar to build its personalised plan.",
                         "Kişisel plan için soldaki menüden bir hane seç."),
    "profile": ("Household profile", "Hane profili"),
    "building": ("building", "bina"), "floor": ("floor", "kat"), "target": ("target", "hedef"), "days": ("days", "gün"),
    "pets": ("Pets", "Evcil hayvanlar"),
    "kit": ("Current kit (SQLite)", "Mevcut deprem çantası (SQLite)"),
    "expired": ("❌ expired", "❌ süresi geçmiş"), "ok": ("✅ ok", "✅ geçerli"),
    "generate": ("Generate my preparedness plan", "Hazırlık planımı oluştur"),
    "generating": ("Retrieving guide passages and running the fine-tuned model…",
                   "Kılavuzdan ilgili bölümler bulunuyor ve fine-tuned model çalışıyor…"),
    "invalid_json": ("The model output was not valid JSON.", "Model çıktısı geçerli JSON değil."),
    "completeness": ("Kit completeness", "Çanta tamamlanma oranı"),
    "missing": ("🛒 Missing items", "🛒 Eksik malzemeler"),
    "expired_items": ("⏰ Expired items", "⏰ Süresi geçmiş malzemeler"),
    "sql_exact": ("computed exactly in SQL", "SQL ile kesin olarak hesaplandı"),
    "nothing_expired": ("Nothing expired. 👍", "Süresi geçmiş malzeme yok. 👍"),
    "actions": ("✅ Actions", "✅ Yapılacaklar"),
    "quakes_around": ("🌍 Earthquakes around ", "🌍 Çevredeki depremler: "),
    "m4_since": ("M4+ since 2000 (≤{r} km)", "2000'den beri M4+ (≤{r} km)"),
    "live_365": ("Live: last 365 days (USGS)", "Canlı: son 365 gün (USGS)"),
    "offline": ("offline", "bağlantı yok"),
    "strongest": ("Strongest recorded (SQLite, USGS catalogue)", "Kayıtlı en güçlü depremler (SQLite, USGS kataloğu)"),
    "recent_live": ("Recent earthquakes – live from the USGS API ({s} s)", "Son depremler – USGS API'den canlı ({s} sn)"),
    "evidence": ("How this was produced (evidence)", "Bu plan nasıl üretildi? (kanıtlar)"),
    "adapter_used": ("Fine-tuned adapter used: **{a}** · generation {s} s",
                     "Fine-tuned adapter kullanıldı: **{a}** · üretim {s} sn"),
    "excerpts": ("Guide excerpts given to the model:", "Modele verilen kılavuz parçaları:"),
    "inventory": ("Usable inventory sent to the model (expired rows removed by SQL):",
                  "Modele gönderilen kullanılabilir envanter (süresi geçenler SQL ile çıkarıldı):"),
    "raw": ("Raw model output:", "Modelin ham çıktısı:"),
    "ask_caption": ("Ask in English or Turkish. Answers cite the guide page [p.N], the database [DB] or the live API "
                    "[USGS].", "Türkçe veya İngilizce sorabilirsin. Cevaplar kaynak gösterir: kılavuz sayfası [p.N], "
                    "veritabanı [DB] veya canlı API [USGS]."),
    "hh_included": (" Household data is included.", " Seçili hanenin verileri de kullanılıyor."),
    "hh_choose": (" Choose a household to include its data.", " Hane verilerinin kullanılması için bir hane seç."),
    "examples": ("Examples", "Örnek sorular"),
    "your_question": ("Your question", "Sorunu yaz"),
    "searching": ("Searching the guide…", "Kılavuzda aranıyor…"),
    "timing": ("⏱ total {total_s} s · rewrite {rewrite_s} s · retrieve {retrieve_s} s · rerank {rerank_s} s · "
               "generate {generate_s} s", "⏱ toplam {total_s} sn · yeniden yazma {rewrite_s} sn · arama {retrieve_s} sn"
               " · yeniden sıralama {rerank_s} sn · üretim {generate_s} sn · çeviri {translate_s} sn"),
    "english_original": ("English original (what the model wrote)", "İngilizce orijinal (modelin yazdığı)"),
    "step1": ("1 · Translation + query rewriting", "1 · Çeviri + soruyu yeniden yazma"),
    "step2": ("2 · Retrieval: before vs after reranking", "2 · Arama: yeniden sıralamadan önce ve sonra"),
    "before": ("**Before** (hybrid retrieval)", "**Önce** (hibrit arama)"),
    "after": ("**After** (cross-encoder reranking)", "**Sonra** (cross-encoder yeniden sıralama)"),
    "corrective_caption": ("Corrective filter: kept {kept}, dropped {dropped} chunks below relevance {threshold}",
                           "Düzeltici filtre: {kept} parça kaldı, alaka puanı {threshold} altında olan {dropped} parça atıldı"),
    "step3": ("3 · Context given to the model", "3 · Modele verilen bağlam"),
    "pdf": ("📄 PDF", "📄 PDF"), "sqlite": ("🗄️ SQLite", "🗄️ SQLite"), "usgs": ("🌐 USGS API", "🌐 USGS API"),
    "vectordb": ("🔎 Vector DB", "🔎 Vektör veritabanı"),
    "chunks": ("{s} chunks", "{s} parça"),
    "usgs_desc": ("earthquake.usgs.gov FDSN event service · no key · cached 5 min",
                  "earthquake.usgs.gov FDSN servisi · anahtar gerekmez · 5 dk önbellek"),
    "chroma_desc": ("Chroma (persistent), cosine, one collection per chunking strategy",
                    "Chroma (kalıcı), kosinüs benzerliği, her parçalama yöntemi için ayrı koleksiyon"),
    "per_province": ("Earthquakes per province in the catalogue", "Katalogda il başına deprem sayısı"),
    "ft_title": ("Fine-tuning: base vs fine-tuned (50 held-out examples)",
                 "Fine-tuning: eğitimsiz model ve bizim model (50 test örneği)"),
    "eval_caption": ("26 evaluation questions (experiments/eval_set.jsonl): English, Turkish, multi-source "
                     "(PDF + SQLite / USGS API) and out-of-scope questions that must be refused.",
                     "26 değerlendirme sorusu (experiments/eval_set.jsonl): İngilizce, Türkçe, çok kaynaklı "
                     "(PDF + SQLite / USGS API) ve reddedilmesi gereken konu dışı sorular."),
    "findings": ("Findings, iterations and failure cases", "Bulgular, iterasyonlar ve başarısız örnekler"),
    "no_experiments": ("Retrieval, RAG and prompt experiments will appear here after running the experiment scripts.",
                       "Deney scriptleri çalıştırılınca sonuçlar burada görünür."),
}

EXAMPLES = {
    "English": ["What should I do during an earthquake if I am in bed?", "What should I put in my emergency kit?",
                "How much water do we need?", "Have there been strong earthquakes near us, and is our kit ready?",
                "What is the capital of France?"],
    "Turkish": ["Deprem sırasında yataktaysam ne yapmalıyım?", "Deprem çantasına neler koymalıyım?",
                "Elektrik kesintisinde mum kullanmalı mıyım?", "Yakınımızda güçlü depremler oldu mu, çantamız hazır mı?",
                "Fransa'nın başkenti neresi?"],
}

COLUMNS_TR = {"name": "isim", "age": "yaş", "sex": "cinsiyet", "mobility_limited": "hareket kısıtı",
              "prescription_meds": "reçeteli ilaç", "wears_glasses": "gözlük", "item": "malzeme", "qty": "miktar",
              "unit": "birim", "expiry": "son kullanma", "status": "durum", "quantity": "miktar", "priority": "öncelik",
              "reason": "gerekçe", "source_page": "kaynak sayfa", "action": "yapılacak", "time": "zaman",
              "magnitude": "büyüklük", "place": "yer", "rank": "sıra", "page": "sayfa", "section": "bölüm",
              "found by": "bulan yöntem", "fused score": "birleşik puan", "text": "metin", "new rank": "yeni sıra",
              "was": "eski sıra", "rerank score": "alaka puanı", "province": "il", "n": "sayı"}


def make_t(language: str):
    i = 1 if language == "Turkish" else 0

    def t(key: str, **kw) -> str:
        s = TEXTS[key][i]
        return s.format(**kw) if kw else s
    return t


def columns(df, language: str):
    return df.rename(columns=COLUMNS_TR) if language == "Turkish" else df
