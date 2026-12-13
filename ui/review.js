import {text} from "./locale.js";
import {current, video} from "./player.js";
import {$, timecode} from "./shared.js";

export const reviewView = new URLSearchParams(location.search).get("view") === "review";
let result = {};

export function initReviewView() {
  if (!reviewView) return;
  document.body.classList.add("review-mode");
  $("reviewBar").hidden = false;
  $("reviewSeek").hidden = false;
  $("footageLibrary").hidden = true;

  $("reviewLibrary").addEventListener("click", () => {
    const library = $("footageLibrary");
    library.hidden = !library.hidden;
    $("reviewLibrary").setAttribute("aria-expanded", String(!library.hidden));
    $("workspace").classList.toggle("library-open", !library.hidden);
  });
  $("reviewBack").addEventListener("click", () => nudgePlayback(-.1));
  $("reviewForward").addEventListener("click", () => nudgePlayback(.1));
  $("reviewFeedback").addEventListener("toggle", event => {
    if (event.target.open && current?.video_id === result.moment?.video_id) video.pause();
  });
  $("reviewSave").addEventListener("click", () => saveReview(false));
  $("reviewAbsent").addEventListener("click", () => saveReview(true));
  for (const event of ["durationchange", "loadedmetadata", "seeking", "seeked", "play", "pause"]) {
    video.addEventListener(event, updateReviewControls);
  }
}

function nudgePlayback(delta) {
  if (!current || !Number.isFinite(video.duration)) return;
  video.pause();
  current.stopAt = null;
  video.currentTime = Math.min(video.duration, Math.max(0, video.currentTime + delta));
}

function updateReviewControls() {
  if (!reviewView) return;
  const ready = Boolean(current && video.readyState >= 1 && Number.isFinite(video.duration) && !video.seeking);
  $("reviewBack").disabled = !ready;
  $("reviewForward").disabled = !ready;
  $("reviewSave").disabled = !ready || current.video_id !== result.moment?.video_id;
}

export function renderReviewAnswer(next) {
  result = next;
  const {answer, moment, reviewNotice} = result;
  const label = $("reviewEvidenceLabel");
  const excerpt = $("reviewExcerpt");
  label.hidden = !moment;
  const feedback = $("reviewFeedback");
  feedback.hidden = !reviewView || !moment;
  if (!moment) {
    feedback.open = false;
    excerpt.hidden = true;
    return;
  }

  const checked = answer.evidence === "source_frame";
  label.textContent = text(checked ? "reviewChecked" : answer.kind === "caption" ? "reviewCaption" : "reviewSpeech");
  excerpt.textContent = ["speech", "caption"].includes(answer.kind) ? moment.speech_text : "";
  excerpt.hidden = !reviewView || !excerpt.textContent;
  $("reviewStatus").textContent = reviewNotice ? text(reviewNotice.key, reviewNotice.fields) : "";
  updateReviewControls();
}

function saveReview(absent) {
  const {answer, moment, query} = result;
  if (!moment || (!absent && $("reviewSave").disabled)) return;
  if (current?.video_id === moment.video_id) video.pause();
  const corrected = absent ? null : Math.round(video.currentTime * 1000) / 1000;
  try {
    const key = "arcella.reviews";
    const entries = JSON.parse(localStorage.getItem(key) || "[]");
    const existing = entries.findIndex(entry => entry.query === query && entry.lang === answer.lang &&
      entry.video_id === moment.video_id && entry.video_name === moment.video_name &&
      entry.answer_sec === answer.timestamp_sec);
    const entry = {query, lang: answer.lang, video_id: moment.video_id, video_name: moment.video_name,
      answer_sec: answer.timestamp_sec, corrected_sec: corrected, absent, saved_at: new Date().toISOString()};
    if (existing === -1) entries.push(entry);
    else entries[existing] = entry;
    localStorage.setItem(key, JSON.stringify(entries));
    const time = corrected === null ? "" : `\u2066${timecode(corrected)}\u2069`;
    result.reviewNotice = {key: absent ? "reviewSavedAbsent" : "reviewSaved", fields: {time}};
  } catch {
    result.reviewNotice = {key: "reviewSaveError"};
  }
  renderReviewAnswer(result);
}
