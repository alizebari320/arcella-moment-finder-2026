import {text} from "./locale.js";
import {$, timecode} from "./shared.js";
import {setupSubject} from "./subject.js";

export const video = $("v");
export let current = null;
let markedMoment = null;
const subject = setupSubject(video);

function renderNow() {
  if (!current) $("now").textContent = text("noClip");
  else if (video.error && current.fallback) $("now").textContent = text("playbackError", {name: current.video_name});
  else if (video.readyState < 1) $("now").textContent = text("loading", {name: current.video_name});
  else $("now").textContent = current.video_name;
}

function renderTimeline() {
  const duration = Number.isFinite(video.duration) ? video.duration : 0;
  $("scrub").disabled = !current || !duration;
  $("scrub").max = duration || 1;
  renderPlayhead();
  $("timeEnd").textContent = timecode(duration, false);
  $("replay").disabled = !current || !duration || current.end_sec == null;
  $("copy").disabled = !current?.timecode || !duration;
  const ruler = $("markers");
  ruler.replaceChildren();
  if (!current || !duration || markedMoment?.video_id !== current.video_id) return;
  const mark = document.createElement("span");
  mark.style.left = `${Math.min(100, 100 * markedMoment.timestamp_sec / duration)}%`;
  ruler.append(mark);
}

function renderPlayhead() {
  const position = current && video.readyState >= 1 ? video.currentTime : 0;
  const label = timecode(position);
  $("clock").textContent = label;
  const scrub = $("scrub");
  scrub.value = position;
  scrub.setAttribute("aria-valuetext", label);
  scrub.style.setProperty("--progress", `${100 * position / Number(scrub.max)}%`);
}

export function setMarker(moment) {
  markedMoment = moment;
  if (!moment) {
    if (current) Object.assign(current, {timecode: null, subject: null, end_sec: null, stopAt: null});
    subject.select(null);
  }
  renderTimeline();
}

export function jump(hit, {autoplay = true} = {}) {
  const src = hit.media_url || `/media/${hit.video_id}`;
  const sameVideo = current?.src === src && !video.error;
  current = {...hit, src, fallback: sameVideo && current.fallback, autoplay, stopAt: null};
  $("notice").textContent = "";
  $("screen").classList.add("loaded");
  if (!sameVideo) video.src = src;
  else if (video.readyState >= 1) playSelection();
  subject.select(current);
  renderNow();
  renderTimeline();
}

function playSelection() {
  if (!current) return;
  if (!current.autoplay) video.pause();
  current.stopAt = current.autoplay && !current.subject ? current.end_sec : null;
  video.currentTime = current.timestamp_sec ?? current.start_sec;
  renderNow();
  renderTimeline();
  if (current.autoplay && !$("workspace").hidden) video.play().catch(() => {});
}

export function resetPlayer() {
  current = null;
  subject.select(null);
  video.pause();
  video.removeAttribute("src");
  video.load();
  $("screen").classList.remove("loaded");
  $("notice").textContent = "";
  renderNow();
  renderTimeline();
}

export function renderPlayer() {
  renderNow();
  subject.render();
}

video.addEventListener("loadedmetadata", playSelection);
video.addEventListener("durationchange", renderTimeline);
video.addEventListener("timeupdate", () => {
  renderPlayhead();
  if (current?.stopAt != null && video.currentTime >= current.stopAt) {
    video.pause();
    current.stopAt = null;
  }
  if (!video.requestVideoFrameCallback) subject.update();
});
for (const event of ["seeking", "seeked", "play", "pause"]) {
  video.addEventListener(event, () => subject.update());
}
if (video.requestVideoFrameCallback) {
  function followPlayback(_, {mediaTime}) {
    subject.update(mediaTime);
    video.requestVideoFrameCallback(followPlayback);
  }
  video.requestVideoFrameCallback(followPlayback);
}
video.addEventListener("error", () => {
  if (!current) return;
  if (!current.fallback) {
    current.fallback = true;
    video.src = current.src + "?compatible=true";
    renderNow();
  } else renderNow();
});
$("scrub").addEventListener("input", () => {
  if (!current) return;
  current.stopAt = null;
  video.currentTime = Number($("scrub").value);
});
$("replay").addEventListener("click", () => {
  if (!current) return;
  current.autoplay = true;
  playSelection();
});
$("copy").addEventListener("click", async () => {
  if (!current?.timecode) return;
  try {
    await navigator.clipboard.writeText(`${current.video_name} ${current.timecode}`);
    $("notice").textContent = text("copied");
  } catch {
    $("notice").textContent = text("copyFailed");
  }
});
