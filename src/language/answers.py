"""Turn ranked evidence into a short, localized answer without another model."""

from .lexicon import BADINI, QueryPlan


_PERSON_DESCRIPTORS = {"man", "woman", "child", "baby"}
_MESSAGES = {
    "en": {
        "appearance": "In the best match, {subject} appears around {time}.",
        "person": "A person is visible around {time}. Age and gender are unverified.",
        "clothing": "A person with the requested shirt color is visible around {time}.",
        "vehicle_color": "A vehicle with the requested visible color is confirmed around {time}.",
        "caption": "The closest caption match for “{query}” starts around {time}.",
        "speech": "The closest speech match for “{query}” starts around {time}.",
        "empty": "I couldn't find a matching moment for this question.",
        "empty_appearance": "I couldn't verify {subject} in the checked frames.",
    },
    "ar": {
        "appearance": "بحسب أقرب تطابق، يبدأ ظهور {subject} عند {time} تقريبًا.",
        "person": "يظهر شخص عند {time} تقريبًا. لم يُتحقق من العمر أو الجنس.",
        "clothing": "يظهر شخص يرتدي قميصًا باللون المطلوب عند {time} تقريبًا.",
        "vehicle_color": "تظهر مركبة تحمل اللون المطلوب عند {time} تقريبًا.",
        "caption": "يبدأ أقرب نصّ للترجمة يطابق «{query}» عند {time} تقريبًا.",
        "speech": "يبدأ أقرب مقطع من الكلام يطابق «{query}» عند {time} تقريبًا.",
        "empty": "لم أجد لحظة تطابق هذا السؤال.",
        "empty_appearance": "لم أجد {subject} في الفيديوهات المفهرسة.",
    },
    "ckb": {
        "appearance": "لە نزیکترین ئەنجامدا، {subject} لە نزیکەی {time}دا دەردەکەوێت.",
        "person": "کەسێک لە نزیکەی {time}دا دەبینرێت. تەمەن و ڕەگەز پشتڕاست نەکراونەتەوە.",
        "clothing": "کەسێک بە کراسێک بە ڕەنگی داواکراو لە نزیکەی {time}دا دەبینرێت.",
        "vehicle_color": "ئۆتۆمبێلێک بە ڕەنگی داواکراو لە نزیکەی {time}دا دەبینرێت.",
        "caption": "نزیکترین ژێرنووس بۆ «{query}» لە نزیکەی {time} دەست پێدەکات.",
        "speech": "نزیکترین بەشی قسە بۆ «{query}» لە نزیکەی {time} دەست پێدەکات.",
        "empty": "هیچ ساتێکی گونجاوم بۆ ئەم پرسیارە نەدۆزییەوە.",
        "empty_appearance": "لە ڤیدیۆ پێڕستکراوەکاندا «{subject}»م نەدۆزییەوە.",
    },
    BADINI: {
        "appearance": "د نێزیکترین ئەنجام دا، {subject} نێزیکی {time} دیار دبیت.",
        "person": "کەسەک نێزیکی {time} دیار دبیت. تەمەن و ڕەگەز نەهاتینە پشتڕاستکرن.",
        "clothing": "کەسەک ب کراسەکێ ب رەنگێ هاتیە خواستن نێزیکی {time} دیار دبیت.",
        "vehicle_color": "ترۆمبێلەک ب رەنگێ هاتیە خواستن نێزیکی {time} دیار دبیت.",
        "caption": "نێزیکترین ژێرنووس بۆ «{query}» نێزیکی {time} دەست پێ دکەت.",
        "speech": "نێزیکترین پارچەیا ئاخفتنێ بۆ «{query}» نێزیکی {time} دەست پێ دکەت.",
        "empty": "من چ ساتەکا گونجای بۆ ڤێ پرسیارێ نەدیت.",
        "empty_appearance": "من «{subject}» د ڤیدیۆیێن پێرستکری دا نەدیت.",
    },
    "kmr": {
        "appearance": "Di encama herî nêzîk de, {subject} li dora {time} xuya dibe.",
        "person": "Kesek li dora {time} xuya dibe. Temen û zayend nehatine piştrastkirin.",
        "clothing": "Kesek bi kirasê rengê ku hat xwestin li dora {time} xuya dibe.",
        "vehicle_color": "Wesayîteke bi rengê ku hat xwestin li dora {time} xuya dibe.",
        "caption": "Binnivîsa herî nêzîk ji bo «{query}» li dora {time} dest pê dike.",
        "speech": "Beşa axaftinê ya herî nêzîk ji bo «{query}» li dora {time} dest pê dike.",
        "empty": "Min kêliyeke li vê pirsê peyda nekir.",
        "empty_appearance": "Min «{subject}» di vîdeoyên pêristkirî de nedît.",
    },
}


def _timecode(seconds: float) -> str:
    whole, millis = divmod(round(seconds * 1000), 1000)
    hours, rest = divmod(whole, 3600)
    minutes, seconds = divmod(rest, 60)
    fraction = f".{millis:03}".rstrip("0") if millis else ""
    return f"{hours:02}:{minutes:02}:{seconds:02}{fraction}"


def build_answer(plan: QueryPlan, hits: list[dict], verified: tuple[int, float] | None = None) -> dict:
    messages = _MESSAGES[plan.lang]
    answer = {"lang": plan.lang, "direction": "rtl" if plan.lang in {"ar", "ckb", BADINI} else "ltr"}
    if verified is not None:
        index, timestamp = verified
        kind = "appearance"
        message = "appearance"
        if plan.appearance_clothing:
            message = "clothing"
        elif _PERSON_DESCRIPTORS.intersection(plan.concept_ids):
            message = "person"
        elif set(plan.concept_ids).intersection({"car", "truck", "bus", "motorcycle"}) and any(
                c in plan.concept_ids for c in ("green", "red", "blue", "white", "black", "yellow", "brown", "orange")):
            message = "vehicle_color"
        answer["evidence"] = "source_frame"
    else:
        index = None
        if not plan.appearance_subject and (not plan.action or plan.spoken_phrase is not None):
            # Ranked visual and semantic text candidates are useful for retrieval
            # evaluation, but only a literal timed-text match can answer here.
            index = next((i for i, hit in enumerate(hits)
                          if hit.get("literal_text_match") and hit["timed_text_source"]
                          and (plan.spoken_phrase is None or hit["timed_text_source"] == "speech")), None)
        if index is None:
            message = messages["empty_appearance"] if plan.appearance_subject else messages["empty"]
            subject = plan.visual_text if plan.lang == "en" and plan.appearance_clothing else plan.appearance_subject
            return {**answer, "text": message.format(subject=subject),
                    "result_index": None, "timestamp_sec": None}
        hit = hits[index]
        kind = message = hit["timed_text_source"]
        timestamp = hit["start_sec"]

    timecode = _timecode(timestamp)
    # Keep the timecode readable inside both RTL and LTR sentences.
    display_time = f"\u2066{timecode}\u2069" if answer["direction"] == "rtl" else timecode
    before, _, after = messages[message].partition("{time}")
    fields = {"query": plan.text, "subject": plan.appearance_subject or plan.text}
    before, after = before.format(**fields), after.format(**fields)
    return {**answer, "text": before + display_time + after,
            "text_before_time": before, "text_after_time": after, "kind": kind, "result_index": index,
            "timestamp_sec": timestamp, "timecode": timecode}
