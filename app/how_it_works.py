"""'How it works' tab: a plain-language tour of the system, step by step, in English or Turkish.
If a question was asked in the 'Ask the guide' tab, each step also shows what really happened to it."""

from __future__ import annotations

import re

import streamlit as st

FLOW = """
digraph {
  rankdir=LR; node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11];
  q [label="%(q)s", fillcolor="#fff4e0"];
  tr [label="%(tr)s", fillcolor="#eef7ee"];
  s [label="%(s)s", fillcolor="#eef7ee"];
  r [label="%(r)s", fillcolor="#eef7ee"];
  f [label="%(f)s", fillcolor="#eef7ee"];
  c [label="%(c)s", fillcolor="#eef7ee"];
  g [label="%(g)s", fillcolor="#f3ecf8"];
  a [label="%(a)s", fillcolor="#fff4e0"];
  db [label="%(db)s", fillcolor="#fff4e0"];
  q -> tr -> s -> r -> f -> c -> g -> a; db -> c;
}"""

LABELS = {
    "English": dict(q="Your question", tr="1. Translate +\\nrewrite", s="2. Search\\n(meaning + keywords)",
                    r="3. Rerank\\n(best first)", f="4. Filter\\n(drop irrelevant)", c="5. Build context",
                    g="6. Write answer\\n(Qwen 3B)", a="Answer with\\nsources", db="Database +\\nlive USGS"),
    "Turkish": dict(q="Senin sorun", tr="1. Çevir +\\nyeniden yaz", s="2. Ara\\n(anlam + kelime)",
                    r="3. Yeniden sırala\\n(en iyisi üste)", f="4. Filtrele\\n(alakasızı at)",
                    c="5. Bağlamı hazırla", g="6. Cevabı yaz\\n(Qwen 3B)", a="Kaynaklı\\ncevap",
                    db="Veritabanı +\\ncanlı USGS"),
}

STEPS = {
    "Turkish": [
        ("0 · Hazırlık (bir kez yapıldı)",
         "Kılavuz PDF'i küçük parçalara bölündü (159 parça). Her parça bir **embedding modeli** ile sayılara "
         "çevrildi; bu sayılar parçanın *anlamını* temsil ediyor. Anlamca benzer metinlerin sayıları birbirine "
         "yakın olur. Sayılar Chroma vektör veritabanında saklanıyor."),
        ("1 · Çeviri ve soruyu yeniden yazma",
         "Kılavuz İngilizce olduğu için Türkçe soru önce bir çeviri modeliyle İngilizceye çevrilir. Sonra dil "
         "modeli soruyu arama için daha net hale getirir ve 2 farklı ifade daha yazar. Üçüyle birden arama "
         "yapılır; böylece tek bir kötü ifade aramayı bozamaz."),
        ("2 · Arama",
         "İki arama birden yapılır: **anlam araması** (sayıları soruya en yakın parçalar) ve **kelime araması** "
         "(BM25, 'N95', 'düdük' gibi kelimeleri birebir arar). İki liste birleştirilir, en iyi 20 parça seçilir."),
        ("3 · Yeniden sıralama (reranker)",
         "Daha yavaş ama daha akıllı bir model, soruyu ve her parçayı yan yana okuyup 0 ile 1 arasında bir "
         "**alaka puanı** verir. Parçalar bu puana göre yeniden sıralanır, en iyi 3'ü seçilir."),
        ("4 · Düzeltici filtre",
         "Alaka puanı 0.05'in altındaki parçalar atılır. Hiç parça kalmazsa dil modeli hiç çalıştırılmaz ve "
         "'Kılavuzda bu konuda bilgi yok' denir. Böylece sistem cevap uyduramaz."),
        ("5 · Bağlamı hazırlama",
         "Seçilen parçaların önündeki ve arkasındaki komşu parçalar eklenir (talimatın devamı kaybolmasın). "
         "Bir hane seçiliyse veritabanından çanta durumu ve deprem geçmişi [DB], USGS'ten son depremler [USGS] "
         "de eklenir."),
        ("6 · Cevabı yazma",
         "Qwen2.5-3B dil modeline bağlam ve kurallar verilir: *sadece bu bilgileri kullan, her maddenin sonuna "
         "kaynağını yaz*. Model cevabı İngilizce yazar. Türkçe seçiliyse cevap bir çeviri modeliyle Türkçeye "
         "çevrilir; kaynak etiketleri olduğu gibi korunur. (Dil modelinin doğrudan Türkçe yazması testte "
         "tehlikeli bir hata üretti, bu yüzden bu yolu seçtik.)"),
    ],
    "English": [
        ("0 · Preparation (done once)",
         "The guide PDF was split into small chunks (159). An **embedding model** turned each chunk into numbers "
         "that represent its *meaning*; texts with similar meaning get similar numbers. They are stored in the "
         "Chroma vector database."),
        ("1 · Translation and query rewriting",
         "Turkish questions are first translated into English, because the guide is English. Then the language "
         "model rewrites the question for search and adds 2 variants. All three are searched, so one poor "
         "wording cannot ruin the search."),
        ("2 · Search",
         "Two searches run at once: **meaning search** (chunks whose numbers are closest to the question) and "
         "**keyword search** (BM25, exact words such as 'N95' or 'whistle'). The lists are merged and the best "
         "20 chunks kept."),
        ("3 · Reranking",
         "A slower but smarter model reads the question and each chunk together and gives a **relevance score** "
         "from 0 to 1. Chunks are re-ordered by this score and the best 3 are kept."),
        ("4 · Corrective filter",
         "Chunks scoring below 0.05 are dropped. If nothing is left, the language model is not called at all "
         "and the assistant says the guide does not cover the question, so it cannot make an answer up."),
        ("5 · Building the context",
         "Neighbouring chunks are added so instructions are not cut off. With a household selected, its kit "
         "status and earthquake history [DB] and recent earthquakes from USGS [USGS] are added too."),
        ("6 · Writing the answer",
         "Qwen2.5-3B receives the context and rules: *use only this information and cite a source after every "
         "bullet*. If Turkish is selected, the English answer is machine-translated and the citation tags are "
         "kept unchanged."),
    ],
}

PLAN = {
    "Turkish": ("Hazırlık planı nasıl üretiliyor?",
                "1. Hanenin profili ve çanta envanteri **veritabanından** okunur; süresi geçmiş malzemeler SQL ile "
                "kesin olarak bulunur.\n2. Kılavuzdan ilgili bölümler (su, gıda, ilaç, belgeler, tahliye, evcil "
                "hayvan…) aranır.\n3. Hepsi **bizim eğittiğimiz modele** verilir: Qwen2.5-1.5B + QLoRA adapter. "
                "Bu model 400 örnek aile üzerinde, eksik malzemeleri miktarlarıyla ve sayfa numaralarıyla JSON "
                "formatında yazmayı öğrendi.\n4. Sonuç tablolara dönüştürülür; Türkçe seçiliyse metinler çevrilir."),
    "English": ("How is the preparedness plan produced?",
                "1. The household profile and kit inventory are read from the **database**; expired items are "
                "found exactly with SQL.\n2. Relevant guide sections (water, food, medication, documents, "
                "evacuation, pets…) are retrieved.\n3. Everything goes to **our fine-tuned model**: Qwen2.5-1.5B + "
                "QLoRA adapter, trained on 400 example households to write missing items with quantities and page "
                "numbers as JSON.\n4. The result is shown as tables; with Turkish selected, the texts are translated."),
}

LIVE = {
    "Turkish": dict(title="Son sorunun yolculuğu", none="'Kılavuza sor' sekmesinde bir soru sor; burada her adımda "
                    "o soruya gerçekte ne olduğunu göreceksin.", q="Soru", tr="İngilizce çeviri",
                    rw="Yeniden yazılmış sorgu", var="Ek sorgular", top="Aramadan sonra ilk 3",
                    rr="Yeniden sıralamadan sonra", kept="Filtreden geçen parça", refused="Hiçbir parça geçmedi: "
                    "soru reddedildi.", ctx="Modele verilen sayfalar", ans="Cevap", sec="sn"),
    "English": dict(title="Journey of your last question", none="Ask a question in the 'Ask the guide' tab; each step "
                    "here will then show what really happened to it.", q="Question", tr="English translation",
                    rw="Rewritten query", var="Extra queries", top="Top 3 after search", rr="After reranking",
                    kept="Chunks passing the filter", refused="No chunk passed: the question was refused.",
                    ctx="Pages given to the model", ans="Answer", sec="s"),
}


def render(lang: str, o: dict | None) -> None:
    st.graphviz_chart(FLOW % LABELS[lang], use_container_width=True)
    L = LIVE[lang]
    left, right = st.columns([3, 2])
    with left:
        for i, (title, text) in enumerate(STEPS[lang]):
            with st.expander(title, expanded=i in (0, 1)):
                st.markdown(text)
        title, text = PLAN[lang]
        with st.expander("📋 " + title):
            st.markdown(text)
    with right:
        st.markdown(f"#### 🔎 {L['title']}")
        if not o:
            st.info(L["none"])
            return
        rw, ret = o["rewrite"], o["retrieval"]
        st.markdown(f"**{L['q']}:** {o['question']}")
        if rw.get("translation"):
            st.markdown(f"**1 · {L['tr']}:** {rw['translation']}")
        st.markdown(f"**1 · {L['rw']}:** {rw['rewritten']}")
        if rw.get("variants"):
            st.markdown(f"**1 · {L['var']}:** " + " · ".join(rw["variants"]))
        st.markdown(f"**2 · {L['top']}:** " + ", ".join(f"p.{h.page} ({h.section})" for h in ret["before"][:3]))
        st.markdown(f"**3 · {L['rr']}:** " + ", ".join(
            f"p.{h.page} – {h.rerank_score:.2f}" if h.rerank_score is not None else f"p.{h.page}" for h in ret["after"]))
        if "corrective" in o:
            kept = o["corrective"]["kept"]
            st.markdown(f"**4 · {L['kept']}:** {kept}" if kept else f"**4 ·** {L['refused']}")
        if o["context_blocks"] or o.get("db"):
            pages = sorted({b["page"] for b in o["context_blocks"]})
            extra = (" + [DB]" if o.get("db") else "") + (" + [USGS]" if o.get("api") else "")
            st.markdown(f"**5 · {L['ctx']}:** " + ", ".join(f"p.{x}" for x in pages) + extra)
        st.markdown(f"**6 · {L['ans']}** ({o['timing']['total_s']} {L['sec']}):")
        st.success(re.sub(r"\n(Sources|Kaynaklar):", r"\n\n\1:", o["answer"]))
