import {setupLibrary} from "./library.js";
import {applyLocale, text} from "./locale.js";
import {current, jump, renderPlayer, resetPlayer, setMarker, video} from "./player.js";
import {initReviewView, renderReviewAnswer, reviewView} from "./review.js";
import {$, api, postJSON, timecode} from "./shared.js";

let result = {message: "start"};
let searchVersion = 0;

function showView(moveFocus = false) {
  const active = reviewView || location.hash === "#workspace";
  $("welcome").hidden = active;
  $("workspace").hidden = !active;
  if (!active) video.pause();
  if (moveFocus) {
    $(active ? "search-title" : "welcome-title").focus({preventScroll: true});
    window.scrollTo(0, 0);
  }
}

function renderRankedResults(answer, moment, results) {
  const panel = $("rankedResults");
  const list = $("rankedList");
  const candidates = answer && !moment && Array.isArray(results) ? results.slice(0, 5) : [];
  panel.hidden = !candidates.length;
  list.replaceChildren(...candidates.map((hit, index) => {
    const item = document.createElement("li");
    const button = document.createElement("button");
    const rank = document.createElement("b");
    const name = document.createElement("span");
    const time = document.createElement("bdi");
    const timestamp = Number(hit.preview_sec ?? hit.start_sec);
    const displayTime = Number.isFinite(timestamp) ? timecode(timestamp, false) : "—";
    const displayName = hit.video_name || `video ${Number(hit.video_id) || ""}`.trim();

    item.className = "ranked-item";
    button.type = "button";
    button.dataset.candidate = String(index);
    button.className = "candidate";
    button.setAttribute("aria-label", text("candidateLabel", {
      rank: index + 1, name: displayName, time: displayTime,
    }, answer.lang));
    rank.className = "candidate-rank";
    rank.textContent = `#${index + 1}`;
    name.className = "candidate-name";
    name.dir = "auto";
    name.textContent = displayName;
    time.className = "candidate-time";
    time.dir = "ltr";
    time.textContent = displayTime;
    button.append(rank, name, time);
    item.append(button);
    return item;
  }));
}

function renderAnswer() {
  const {answer, moment, message, error, results = []} = result;
  renderReviewAnswer(result);
  const status = $("searchStatus");
  status.hidden = !message && !error;
  status.classList.toggle("err", Boolean(error));
  status.textContent = error || (message ? text(message) : "");

  const card = $("answer");
  card.closest(".answer-panel").classList.toggle("has-match", Boolean(moment));
  card.hidden = !answer;
  if (!answer) return;
  renderRankedResults(answer, moment, results);
  card.lang = answer.lang;
  card.dir = answer.direction;
  const button = $("answerJump");
  button.hidden = !moment;
  $("answerBefore").textContent = moment ? answer.text_before_time : answer.text;
  $("answerAfter").textContent = moment ? answer.text_after_time : "";
  button.firstElementChild.textContent = moment ? answer.timecode : "";
  if (moment) button.setAttribute("aria-label", text("playAt", {time: answer.timecode}, answer.lang));
}

$("answerJump").addEventListener("click", () => {
  if (result.moment) jump(result.moment);
});

$("rankedList").addEventListener("click", event => {
  const button = event.target.closest("button[data-candidate]");
  if (!button) return;
  const hit = result.results?.[Number(button.dataset.candidate)];
  if (!hit) return;
  const timestamp = Number(hit.preview_sec ?? hit.start_sec);
  if (!Number.isFinite(timestamp)) return;
  jump({...hit, timestamp_sec: timestamp}, {autoplay: false});
});

$("searchForm").addEventListener("submit", async event => {
  event.preventDefault();
  const query = $("q").value.trim();
  if (!query || $("go").disabled) return;
  const request = ++searchVersion;
  $("go").disabled = true;
  result = {message: "searching"};
  setMarker(null);
  renderAnswer();
  try {
    const {answer, results, subject_box: box} = await api("/api/search", postJSON({q: query, k: 5, lang: $("lang").value || null}));
    if (request !== searchVersion) return;
    const timestamp = answer.timestamp_sec;
    const hit = results[answer.result_index];
    const verified = answer.evidence === "source_frame" || ["speech", "caption"].includes(answer.kind);
    const subject = box && answer.evidence === "source_frame" ? {query, lang: answer.lang, frames: [[timestamp, box]]} : null;
    const moment = hit && verified && Number.isFinite(timestamp) && answer.timecode
      ? {...hit, subject, timestamp_sec: timestamp, timecode: answer.timecode} : null;
    result = {answer, moment, query, results};
    setMarker(moment);
    renderAnswer();
    if (moment) {
      jump(moment, {autoplay: false});
      const screen = $("screen");
      const bounds = screen.getBoundingClientRect();
      if (!$("workspace").hidden && (bounds.top >= innerHeight || bounds.bottom <= 0)) {
        screen.scrollIntoView({block: "nearest"});
      }
    }
  } catch (error) {
    if (request === searchVersion) {
      result = {error: error.message};
      renderAnswer();
    }
  } finally {
    $("go").disabled = false;
  }
});

const library = setupLibrary({
  onPlay: jump,
  onMutation(entry) {
    searchVersion++;
    result = {message: "start"};
    setMarker(null);
    if (current && (!entry || current.video_id === entry.id)) resetPlayer();
    renderAnswer();
  },
});

function changeLocale(language) {
  applyLocale(language);
  library.render();
  renderPlayer();
  renderAnswer();
}

$("locale").addEventListener("change", event => changeLocale(event.target.value));
window.addEventListener("hashchange", () => showView(true));
initReviewView();
changeLocale(localStorage.getItem("arcella.locale"));
showView();
