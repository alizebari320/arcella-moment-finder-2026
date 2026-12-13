const languages = ["en", "ckb", "kmr-x-badini", "kmr", "ar"];
// Badini Language Project glossary; see docs/third-party/badini-language-project.txt.
const badiniBrowser = "گەروکێ مالپەران";
const badiniInternet = "ئەنتەرنێت";
const localeRows = {
  brandName: ["Moment Finder", "دۆزەرەوەی سات", "دۆزەرێ ساتان", "Kêlîdîtin", "باحث اللحظات"],
  skipWorkspace: ["Skip to workspace", "بپەڕە بۆ ژووری کار", "بەزە جهێ کار", "Derbasî qada karê bibe", "انتقل إلى مساحة العمل"],
  subjectUnsupported: ["No verified subject box for this answer.", "چوارچێوەی پشتڕاستکراوە بۆ ئەم وەڵامە نییە.", "چ چوارچۆڤەیا پشتڕاستکری بۆ ڤێ بەرسڤێ نینە.", "Ji bo vê bersivê qutiyeke piştrastkirî tune ye.", "لا يوجد مربع متحقق منه لهذا الجواب."],
  reviewPreview: ["Review preview", "پێشبینینی پێداچوونەوە", "پێشبینینا پێداچوونێ", "Pêşdîtina nirxandinê", "معاينة المراجعة"],
  reviewStandard: ["Standard workspace", "ژووری کاری سەرەکی", "جهێ کارێ سەرەکی", "Qada karê sereke", "مساحة العمل الرئيسية"],
  reviewChecked: ["Source frame checked", "فریمی سەرچاوە پشکنرا", "فریمێ ژێدەر هاتە پشکنین", "Çarçoveya çavkaniyê hat kontrolkirin", "تم فحص الإطار الأصلي"],
  reviewCaption: ["From subtitles", "لە ژێرنووسەوە", "ژ ژێرنووسێ", "Ji binnivîsan", "من الترجمة النصية"],
  reviewSpeech: ["From speech", "لە قسەوە", "ژ ئاخفتنێ", "Ji axaftinê", "من الكلام"],
  reviewWrong: ["Wrong moment?", "ساتەکە هەڵەیە؟", "سات خەلەتە؟", "Kêlî şaş e?", "هل اللحظة غير صحيحة؟"],
  reviewInstructions: ["Scrub to the right spot, then save the playhead time.", "بچۆ بۆ ساتی ڕاست، پاشان کاتەکە هەڵبگرە.", "بچە دەمێ دروست و دەمێ تۆمار بکە.", "Biçe kêliya rast û demê tomar bike.", "انتقل إلى اللحظة الصحيحة ثم احفظ وقت التشغيل الحالي."],
  reviewSave: ["Save playhead time", "تۆمارکردنی کاتی ئێستا", "تۆمارکرنا دەمێ نوکە", "Dema niha tomar bike", "احفظ وقت التشغيل الحالي"],
  reviewAbsent: ["Not in this video", "لە ڤیدیۆکەدا نییە", "د ڤێ ڤیدیۆیێ دا نینە", "Di vê vîdeoyê de tune ye", "غير موجود في هذا الفيديو"],
  reviewSaved: ["Saved in this browser: {time}", "لەم وێبگەڕەدا تۆمار کرا: {time}", `د ڤی ${badiniBrowser} دا هاتە تۆمارکرن: {time}`, "Di vê gerokê de hat tomarkirin: {time}", "حُفظ في هذا المتصفح: {time}"],
  reviewSavedAbsent: ["Saved in this browser: not in this video.", "تۆمار کرا: لە ڤیدیۆکەدا نییە.", "هاتە تۆمارکرن: د ڤێ ڤیدیۆیێ دا نینە.", "Hat tomarkirin: di vê vîdeoyê de tune ye.", "حُفظ في هذا المتصفح: غير موجود في الفيديو."],
  reviewSaveError: ["Could not save the review in this browser.", "پێداچوونەوەکە لەم وێبگەڕەدا تۆمار نەکرا.", `پێداچوون د ڤی ${badiniBrowser} دا نەهاتە تۆمارکرن.`, "Nirxandin di vê gerokê de nehat tomarkirin.", "تعذّر حفظ المراجعة في هذا المتصفح."],
  reviewBack: ["Back 0.1 seconds", "٠٫١ چرکە بگەڕێوە", "٠٫١ چرکە پاشڤە", "0.1 çirke paş ve", "ارجع 0.1 ثانية"],
  reviewForward: ["Forward 0.1 seconds", "٠٫١ چرکە بچۆ پێشەوە", "٠٫١ چرکە پێشڤە", "0.1 çirke pêş ve", "تقدّم 0.1 ثانية"],
  answer: ["Answer", "وەڵام", "بەرسڤ", "Bersiv", "الإجابة"],
  rankedMoments: ["Ranked candidates", "ساتە ڕیزکراوەکان", "ساتێن rêzkirî", "Kêliyên rêzkirî", "اللحظات المرتبة"],
  rankedHint: ["No verified timecode yet. Review a candidate below.", "هێشتا کاتێکی پشتڕاستکراوە نییە. یەکێک لە ساتەکان لە خوارەوە بپشکنە.", "هێشتا دەمێ پشتڕاستکری نینە. ساتەکێ ژ خوارێ بپشکنە.", "Hêj demek nehat piştrastkirin. Li jêr li kandidatekê binêre.", "لا يوجد توقيت متحقق منه بعد. راجع أحد المرشحين أدناه."],
  candidateLabel: ["Candidate {rank}: {name} at {time}", "ساتەی {rank}: {name} لە {time}", "ساتا {rank}: {name} ل {time}", "Kandidat {rank}: {name} li {time}", "المرشح {rank}: {name} عند {time}"],
  playAt: ["Play from {time}", "لێدان لە {time}ەوە", "ژ {time} لێ بدە", "Ji {time} lê bide", "شغّل من {time}"],
  showSubject: ["Show subject", "بابەتەکە نیشان بدە", "بابەتی نیشان بدە", "Mijarê nîşan bide", "أظهر العنصر"],
  subjectLoading: ["Finding the subject…", "بابەتەکە دەدۆزرێتەوە…", "بابەت د هێتە ڤەدیتن…", "Li mijarê tê gerîn…", "جارٍ البحث عن العنصر…"],
  subjectMissing: ["No reliable subject box on this frame.", "لە ئەم فریمەدا چوارچێوەیەکی دڵنیابەخش بۆ بابەتەکە نەدۆزرایەوە.", "د ڤی فریمی دا چ چوارچۆڤەیا پشتپێبەستی بۆ بابەتی نەهاتە دیتن.", "Di vê çarçoveyê de qutiyeke pêbawer ji bo mijarê nehat dîtin.", "لم أجد مربعًا موثوقًا حول العنصر في هذا الإطار."],
  subjectUnavailable: ["Tracking is unavailable. Turn Show subject off and on to retry.", "شوێنکەوتن بەردەست نییە. نیشاندانی بابەتەکە ناچالاک و دووبارە چالاک بکە.", "دووڤچوون بەردەست نینە. نیشاندانا بابەتی بکوژینە و دووبارە ڤەکە.", "Şopandin ne berdest e. Nîşandana mijarê bigire û dîsa veke.", "التتبّع غير متاح. أوقف إظهار العنصر ثم شغّله للمحاولة مجددًا."],
  subjectShown: ["Subject highlighted in playback.", "بابەتەکە لە ڤیدیۆکەدا دیاری کراوە.", "بابەت د ڤیدیۆیێ دا دیارکری یە.", "Mijar di vîdeoyê de hatiye diyarkirin.", "العنصر مميّز أثناء التشغيل."],
  workspace: ["Footage workspace", "ژووری کارکردن لەسەر ڤیدیۆ", "جهێ کارکرنا ڤیدیۆیان", "Qada karê vîdeoyan", "مساحة العمل على الفيديو"],
  checking: ["Checking library", "پشکنینی کتێبخانە", "پشکنینا پەرتووکخانێ", "Pirtûkxane tê kontrolkirin", "جارٍ فحص المكتبة"],
  interface: ["Interface", "ڕووکار", "ڕووکار", "Navrû", "الواجهة"],
  challenge: ["AI Olympiad 2026", "ئۆڵۆمپیادی زیرەکی دەستکرد ٢٠٢٦", "ئۆڵیمپیادا ژیریا دەستکرد ٢٠٢٦", "Olîmpiyada Hişê Destkirî 2026", "أولمبياد الذكاء الاصطناعي ٢٠٢٦"],
  product: ["Ask the Footage", "لە ڤیدیۆکە بپرسە", "ژ ڤیدیۆی پرسیار بکە", "Ji vîdeoyê bipirse", "اسأل الفيديو"],
  searchHint: ["Find a moment and jump straight to it.", "ساتێک بدۆزەوە و ڕاستەوخۆ بچۆ بۆی.", "ساتەکی ببینە و راستەوخۆ بچە وێ ساتێ.", "Kêliyekê bibîne û rasterast biçe wê kêliyê.", "اعثر على لحظة وانتقل إليها مباشرةً."],
  titleFirst: ["Six hours.", "شەش کاتژمێر.", "شەش دەمژمێر.", "Şeş saet.", "ست ساعات."],
  titleSecond: ["One moment.", "یەک سات.", "ئێک سات.", "Yek kêlî.", "لحظة واحدة."],
  welcomeDescription: ["Search your videos with a question. Jump straight to the moment that answers it.", "بە پرسیارێک لە ڤیدیۆکانت بگەڕێ. ڕاستەوخۆ بچۆ بۆ ئەو ساتەی وەڵامەکەت تێدایە.", "ب پرسیارەکێ د ڤیدیۆیێن خۆ دا بگەڕە. راستەوخۆ بچە بۆ وێ ساتێ یا بەرسڤێ ددەت.", "Di vîdeoyên xwe de bi pirsekê bigere. Rasterast biçe kêliya ku bersivê dide.", "ابحث في فيديوهاتك بسؤال. انتقل مباشرة إلى اللحظة التي تجيب عنه."],
  openWorkspace: ["Open workspace", "کردنەوەی ژووری کار", "جهێ کار ڤەکە", "Qada kar veke", "افتح مساحة العمل"],
  question: ["What are you looking for?", "بەدوای چیدا دەگەڕێیت؟", "تو ل چ دگەڕێی؟", "Tu li çi digerî?", "عمّ تبحث؟"],
  queryLanguage: ["Query language", "زمانی پرسیار", "زمانێ پرسیارێ", "Zimanê pirsê", "لغة السؤال"],
  auto: ["Auto-detect", "ناسینەوەی خۆکار", "نیاسینا خوکار", "Nasîna bixweber", "اكتشاف تلقائي"],
  find: ["Find", "بگەڕێ", "لێ بگەڕێ", "Bigere", "ابحث"],
  playback: ["Playback", "لێدان", "لێدان", "Lêdan", "التشغيل"],
  standby: ["Monitor standby", "شاشە ئامادەیە", "شاشە ئامادەیە", "Ekran amade ye", "الشاشة جاهزة"],
  noClip: ["No clip loaded", "هیچ پارچەیەک بار نەکراوە", "چ پارچە نەهاتیە بارکرن", "Tu perçe bar nebûye", "لم يُحمّل أي مقطع"],
  seek: ["Seek video", "گواستنەوە لە ڤیدیۆ", "چوون بۆ دەمێ دیارکری", "Biçe demekê di vîdeoyê de", "انتقل داخل الفيديو"],
  replay: ["Replay match", "لێدانەوەی سات", "لێدانا دووبارە", "Kêliyê dîsa lê bide", "أعد تشغيل اللحظة"],
  copy: ["Copy timecode", "کۆپی کردنی کات", "کۆپیکرنا دەمێ", "Demê kopî bike", "انسخ التوقيت"],
  copied: ["Timecode copied", "کات کۆپی کرا", "دەم هاتە کۆپیکرن", "Dem hat kopîkirin", "نُسخ التوقيت"],
  copyFailed: ["Could not copy timecode", "کات کۆپی نەکرا", "دەم نەهاتە کۆپیکرن", "Dem nehat kopîkirin", "تعذّر نسخ التوقيت"],
  start: ["Ask a question to find a moment.", "پرسیارێک بکە بۆ دۆزینەوەی ساتێک.", "پرسیارەکێ بکە دا کو ساتەکی ببینی.", "Pirseke bike da ku kêliyekê bibînî.", "اطرح سؤالاً للعثور على لحظة في الفيديو."],
  indexed: ["Indexed locally", "پێڕستکراو لەسەر ئەم ئامێرە", "پێرستکری ل سەر ڤێ ئامیرێ", "Li ser vê amûrê hat pêristkirin", "مفهرس محلياً"],
  library: ["Library", "کتێبخانە", "پەرتووکخانە", "Pirtûkxane", "المكتبة"],
  add: ["Add footage", "ڤیدیۆ زیاد بکە", "ڤیدیۆ زێدە بکە", "Vîdeoyan zêde bike", "أضف فيديو"],
  drop: ["Drop videos here or click to choose", "ڤیدیۆکان لێرە دابنێ یان کلیک بکە", "ڤیدیۆیان ل ڤێرێ دابنێ یان هەلبژێرە", "Vîdeoyan li vir berde an hilbijêre", "أفلت الفيديوهات هنا أو انقر للاختيار"],
  filter: ["Filter videos", "پاڵاوتنی ڤیدیۆکان", "پارزێرکرنا ڤیدیۆیان", "Vîdeoyan parzûn bike", "صفِّ الفيديوهات"],
  clearcamOpen: ["Import from ClearCam", "هاوردەکردن لە ClearCam", "ئینان ژ ClearCam", "Ji ClearCam bîne", "استيراد من ClearCam"],
  clearcamHint: ["Use the camera name and recording date shown in ClearCam on this computer.", "ناوی کامێرا و بەرواری تۆمارەکە لە ClearCam لەسەر ئەم ئامێرە بنووسە.", "ناڤێ کامێرایێ و رۆژا تۆمارکرنێ ل ClearCam ل سەر ڤێ ئامیرێ بنڤیسە.", "Navê kamerayê û roja tomarkirinê ji ClearCam li ser vê amûrê binivîse.", "استخدم اسم الكاميرا وتاريخ التسجيل الظاهرين في ClearCam على هذا الجهاز."],
  clearcamCamera: ["Camera name", "ناوی کامێرا", "ناڤێ کامێرایێ", "Navê kamerayê", "اسم الكاميرا"],
  clearcamDate: ["Recording date", "بەرواری تۆمار", "رۆژا تۆمارکرنێ", "Roja tomarkirinê", "تاريخ التسجيل"],
  clearcamSubmit: ["Import recording", "هاوردەکردنی تۆمار", "تۆمارێ بینە", "Tomarê bîne", "استورد التسجيل"],
  clear: ["Clear all", "هەمووی بسڕەوە", "هەمیان ژێ ببە", "Hemûyan jê bibe", "امسح الكل"],
  cpu: ["Offline · CPU-only search", "بێ ئینتەرنێت · گەڕان بە CPU", `بێ ${badiniInternet} · لێگەڕیان ب CPU`, "Bê înternet · Lêgerîn bi CPU", "دون إنترنت · البحث على المعالج"],
  privacy: ["No face recognition", "بێ ناسینەوەی ڕووخسار", "بێ نیاسینا دەموچاڤان", "Bê naskirina rûyan", "بلا تعرّف على الوجوه"],
  ready: ["Local index ready", "پێڕست ئامادەیە", "پێرست ئامادەیە", "Pêrist amade ye", "الفهرس المحلي جاهز"],
  waiting: ["Awaiting footage", "چاوەڕوانی ڤیدیۆ", "چاڤەڕێیا ڤیدیۆیان", "Li benda vîdeoyan", "بانتظار الفيديوهات"],
  disconnected: ["Could not read the local index", "پێڕست نەخوێندرایەوە", "پێرست نەهاتە خواندن", "Pêrist nehat xwendin", "تعذّرت قراءة الفهرس المحلي"],
  statistics: ["{v} videos · {c} clips · {t} timed text segments", "{v} ڤیدیۆ · {c} پارچە · {t} دەقی کاتبەند", "{v} ڤیدیۆ · {c} پارچە · {t} دەقێ دەمبەند", "{v} vîdeo · {c} perçe · {t} nivîsên demdar", "{v} فيديو · {c} مقطع · {t} نص موقّت"],
  play: ["Play", "لێبدە", "لێ بدە", "Lê bide", "شغّل"],
  remove: ["Remove", "بسڕەوە", "ژێ ببە", "Jê bibe", "أزل"],
  noVideos: ["No videos indexed yet.", "هێشتا هیچ ڤیدیۆیەک پێڕست نەکراوە.", "هێشتا چ ڤیدیۆ نەهاتیە پێرستکرن.", "Hê tu vîdeo nehat pêristkirin.", "لم تُفهرس أي فيديوهات بعد."],
  noFilter: ["No video names match.", "هیچ ناوێکی ڤیدیۆ ناگونجێت.", "چ ناڤێ ڤیدیۆیێ ناگونجیت.", "Tu navê vîdeoyê nagunce.", "لا توجد أسماء فيديوهات مطابقة."],
  confirm: ["Remove {name}? Arcella’s uploaded copies will be deleted.", "{name} بسڕدرێتەوە؟ کۆپییە بارکراوەکان دەسڕدرێنەوە.", "{name} بهێتە ژێبرن؟ کۆپییێن بارکری دێ هێنە ژێبرن.", "{name} were jêbirin? Kopiyên barkirî dê werin jêbirin.", "أزل {name}؟ ستُحذف النسخ المرفوعة."],
  allVideos: ["all videos", "هەموو ڤیدیۆکان", "هەمی ڤیدیۆ", "hemû vîdeo", "كل الفيديوهات"],
  removed: ["Video removed.", "ڤیدیۆ سڕایەوە.", "ڤیدیۆ هاتە ژێبرن.", "Vîdeo hat jêbirin.", "أُزيل الفيديو."],
  cleared: ["Library cleared.", "کتێبخانە پاک کرایەوە.", "پەرتووکخانە هاتە پاککرن.", "Pirtûkxane hat paqijkirin.", "مُسحت المكتبة."],
  working: ["Working…", "لە کارکردندایە…", "د کارکرنێ دایە…", "Kar berdewam e…", "جارٍ العمل…"],
  loading: ["Preparing {name}…", "ئامادەکردنی {name}…", "ئامادەکرنا {name}…", "{name} tê amadekirin…", "جارٍ تجهيز {name}…"],
  fileReady: ["{name} is ready to search and play.", "{name} بۆ گەڕان و لێدان ئامادەیە.", "{name} بۆ لێگەڕیان و لێدانێ ئامادەیە.", "{name} ji bo lêgerîn û lêdanê amade ye.", "{name} جاهز للبحث والتشغيل."],
  playbackError: ["Could not play {name}.", "{name} لێ نەدرا.", "{name} نەهاتە لێدان.", "{name} nehat lêdan.", "تعذّر تشغيل {name}."],
  searching: ["Searching…", "لە گەڕاندایە…", "لێگەڕیان…", "Lêgerîn…", "جارٍ البحث…"],
};

let locale = "en";

export function text(key, fields = {}, language = locale) {
  const row = localeRows[key];
  return (row?.[languages.indexOf(language)] || row?.[0] || key)
    .replace(/\{(\w+)\}/g, (_, field) => fields[field] ?? "");
}

export function applyLocale(next) {
  locale = languages.includes(next) ? next : "en";
  localStorage.setItem("arcella.locale", locale);
  document.getElementById("locale").value = locale;
  document.documentElement.lang = locale;
  document.documentElement.dir = ["ckb", "ar", "kmr-x-badini"].includes(locale) ? "rtl" : "ltr";
  for (const node of document.querySelectorAll("[data-t]")) node.textContent = text(node.dataset.t);
  for (const node of document.querySelectorAll("[data-aria]")) node.setAttribute("aria-label", text(node.dataset.aria));
  for (const node of document.querySelectorAll("[data-placeholder]")) node.placeholder = text(node.dataset.placeholder);
}
