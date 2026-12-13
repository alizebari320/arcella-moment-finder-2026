import {text} from "./locale.js";
import {$, api, postJSON} from "./shared.js";

export function setupSubject(video) {
  const overlay = $("subjectFrame");
  const toggle = $("showSubject");
  let enabled = localStorage.getItem("arcella.showSubject") !== "off";
  let selection;
  let pending;

  function render() {
    const subject = selection?.subject;
    toggle.setAttribute("aria-pressed", String(enabled));
    let message;
    if (enabled && subject) {
      message = !overlay.hidden ? "subjectShown" : subject.message ||
        (pending ? "subjectLoading" : subject.done ? "subjectMissing" : "");
    } else if (enabled && selection?.timecode) message = "subjectUnsupported";
    const status = $("subjectStatus");
    const label = message ? text(message) : "";
    if (status.textContent !== label) status.textContent = label;
  }

  function cancel() {
    pending?.abort();
    pending = null;
    overlay.hidden = true;
  }

  function select(moment) {
    cancel();
    selection = moment;
    update();
    render();
  }

  async function loadTrack(subject, last) {
    const controller = new AbortController();
    pending = controller;
    render();
    try {
      const data = await api(`/api/subject/${selection.video_id}/track`, postJSON({
        q: subject.query, t: last[0], lang: subject.lang, anchor: last[1],
      }, controller.signal));
      if (controller !== pending) return;
      const next = data.frames.filter(([time]) => time > last[0]);
      subject.frames.push(...next);
      subject.done = data.done || !next.length;
    } catch {
      if (controller === pending) {
        subject.message = "subjectUnavailable";
        subject.done = true;
      }
    } finally {
      if (controller === pending) {
        pending = null;
        update();
        render();
      }
    }
  }

  function update(time = video.currentTime) {
    const subject = enabled ? selection?.subject : null;
    const frames = subject?.frames || [];
    const last = frames.at(-1);
    if (last && !pending && !subject.done && (frames.length === 1 ||
        (!video.paused && !video.seeking && time >= last[0] - 2.5 && time <= last[0] + 1.25))) {
      loadTrack(subject, last);
    }
    const width = video.videoWidth;
    const height = video.videoHeight;
    const box = width && height && !video.seeking ? boxAtTime(frames, time) : null;
    if (overlay.hidden === Boolean(box)) {
      overlay.hidden = !box;
      render();
    }
    if (!box) return;
    const [x1, y1, x2, y2] = box.map((value, index) => value * (index % 2 ? height : width));
    const dx = (x2 - x1) * .21;
    const dy = (y2 - y1) * .21;
    $("subjectPicture").setAttribute("viewBox", `0 0 ${width} ${height}`);
    for (const [name, value] of Object.entries({x: x1, y: y1, width: x2 - x1, height: y2 - y1})) {
      $("subjectBox").setAttribute(name, value);
    }
    $("subjectCorners").setAttribute("d", `M${x1} ${y1 + dy}V${y1}h${dx} M${x2 - dx} ${y1}H${x2}v${dy} ` +
      `M${x2} ${y2 - dy}V${y2}h${-dx} M${x1 + dx} ${y2}H${x1}v${-dy}`);
  }

  toggle.addEventListener("click", () => {
    enabled = !enabled;
    localStorage.setItem("arcella.showSubject", enabled ? "on" : "off");
    if (!enabled) cancel();
    else {
      const subject = selection?.subject;
      if (subject?.message === "subjectUnavailable") {
        subject.message = "";
        subject.done = false;
      }
      update();
    }
    render();
  });

  return {select, update, render};
}

function boxAtTime(frames, time) {
  let start = 0;
  let end = frames.length;
  while (start < end) {
    const middle = Math.floor((start + end) / 2);
    if (frames[middle][0] <= time) start = middle + 1;
    else end = middle;
  }
  const before = frames[start - 1];
  const after = frames[start];
  if (!before?.[1] || time - before[0] > .2) return null;
  if (!after?.[1] || after[0] - before[0] > .25) return before[1];
  const fraction = (time - before[0]) / (after[0] - before[0]);
  return before[1].map((value, index) => value + (after[1][index] - value) * fraction);
}
