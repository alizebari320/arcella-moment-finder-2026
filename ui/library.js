import {text} from "./locale.js";
import {$, api, postJSON, timecode} from "./shared.js";

export function setupLibrary({onPlay, onMutation}) {
  let videos = [];
  let stats;
  let signature;
  let refreshing;
  let removing = false;
  const list = $("lib2");

  function renderStatus() {
    $("bEngine").className = `status${stats?.ready ? " ready" : stats?.error ? " failed" : ""}`;
    $("connection").textContent = text(stats?.ready ? "ready" : stats?.error ? "disconnected" : stats ? "waiting" : "checking");
    $("counts").textContent = stats?.ready ? text("statistics", {
      v: stats.videos, c: stats.clips, t: stats.speech_segments + stats.caption_segments,
    }) : "";
  }

  function renderList() {
    const filter = $("filter").value.trim().toLocaleLowerCase();
    const matching = videos.filter(row => row.name.toLocaleLowerCase().includes(filter));
    const cards = matching.map(row => {
      const card = document.createElement("div");
      card.className = "librow";
      const name = document.createElement("strong");
      name.className = "nm";
      name.dir = "auto";
      name.textContent = name.title = row.name;
      const duration = document.createElement("bdi");
      duration.className = "du";
      duration.textContent = timecode(row.duration, false);
      const actions = document.createElement("div");
      actions.className = "actions";
      for (const action of ["play", "remove"]) {
        const button = document.createElement("button");
        button.type = "button";
        button.dataset[action] = row.id;
        button.textContent = text(action);
        button.setAttribute("aria-label", `${text(action)} ${row.name}`);
        if (action === "remove") {
          button.className = "danger";
          button.disabled = removing;
        }
        actions.append(button);
      }
      card.append(name, duration, actions);
      return card;
    });
    if (!cards.length) {
      const empty = document.createElement("p");
      empty.className = "empty";
      empty.textContent = text(videos.length ? "noFilter" : "noVideos");
      cards.push(empty);
    }
    list.replaceChildren(...cards);
    $("clearLibrary").disabled = removing || !videos.length;
  }

  async function readStatus() {
    try {
      const [nextStats, {videos: rows}] = await Promise.all([api("/api/index/status"), api("/api/videos")]);
      stats = nextStats;
      const next = JSON.stringify(rows);
      if (next !== signature) {
        signature = next;
        videos = rows;
        renderList();
      }
    } catch (error) {
      stats = {error: error.message};
    }
    renderStatus();
  }

  async function refresh() {
    // A mutation may have finished while the previous read was in flight.
    const read = (refreshing || Promise.resolve()).then(readStatus);
    refreshing = read;
    await read;
    if (refreshing === read) refreshing = null;
  }

  async function remove(entry) {
    if (removing || !window.confirm(text("confirm", {name: entry?.name || text("allVideos")}))) return;
    removing = true;
    renderList();
    const status = $("libraryStatus");
    status.textContent = text("working");
    try {
      const {job_id} = await api(entry ? `/api/videos/${entry.id}` : "/api/videos", {method: "DELETE"});
      await watchJob(job_id, status);
      onMutation(entry);
      for (const notice of document.querySelectorAll("#upStatus .ok")) notice.remove();
      await refresh();
      status.textContent = text(entry ? "removed" : "cleared");
    } catch (error) {
      status.textContent = error.message;
    } finally {
      removing = false;
      renderList();
    }
  }

  async function finishUpload(jobId, name, status) {
    await watchJob(jobId, status, name);
    await refresh();
    status.classList.add("ok");
    status.textContent = text("fileReady", {name});
  }

  async function upload(files) {
    for (const file of Array.from(files)) {
      const status = uploadStatus(text("loading", {name: file.name}));
      const body = new FormData();
      body.append("file", file);
      try {
        const {job_id} = await api("/api/upload", {method: "POST", body});
        finishUpload(job_id, file.name, status).catch(error => uploadError(status, error, file.name));
      } catch (error) {
        uploadError(status, error, file.name);
      }
    }
  }

  $("clearcamForm").addEventListener("submit", async event => {
    event.preventDefault();
    const button = $("clearcamSubmit");
    if (button.disabled) return;
    button.disabled = true;
    const status = uploadStatus(text("working"));
    try {
      const data = Object.fromEntries(new FormData(event.currentTarget));
      const {job_id, name} = await api("/api/import/clearcam", postJSON(data));
      await finishUpload(job_id, name, status);
    } catch (error) {
      uploadError(status, error);
    } finally {
      button.disabled = false;
    }
  });

  $("filter").addEventListener("input", renderList);
  list.addEventListener("click", event => {
    const button = event.target.closest("button[data-play], button[data-remove]");
    if (!button) return;
    const row = videos.find(entry => entry.id === Number(button.dataset.play || button.dataset.remove));
    if (!row) return;
    if (button.dataset.play) {
      onPlay({video_id: row.id, video_name: row.name, media_url: row.media_url, start_sec: 0});
    } else remove(row);
  });
  $("clearLibrary").addEventListener("click", () => remove());
  $("libraryShortcut").addEventListener("click", () => $("library-title").focus());
  const drop = $("drop");
  for (const type of ["dragenter", "dragover", "dragleave", "drop"]) {
    drop.addEventListener(type, event => {
      event.preventDefault();
      drop.classList.toggle("over", type === "dragenter" || type === "dragover");
      if (type === "drop" && event.dataTransfer.files.length) upload(event.dataTransfer.files);
    });
  }
  $("file").addEventListener("change", event => {
    upload(event.target.files);
    event.target.value = "";
  });
  const render = () => { renderStatus(); renderList(); };
  refresh();
  setInterval(() => { if (!refreshing) refresh(); }, 5000);
  return {render};
}

function uploadStatus(message) {
  const status = document.createElement("span");
  status.className = "pill";
  status.textContent = message;
  $("upStatus").append(status);
  return status;
}

function uploadError(status, error, name) {
  status.classList.add("bad");
  status.textContent = name ? `${name}: ${error.message}` : error.message;
}

async function watchJob(id, status, name) {
  for (;;) {
    const job = await api(`/api/jobs/${encodeURIComponent(id)}`);
    if (job.state === "done") return;
    if (job.state === "error") throw new Error(job.detail || text("disconnected"));
    status.textContent = name ? text("loading", {name}) : text("working");
    await new Promise(resolve => setTimeout(resolve, 750));
  }
}
