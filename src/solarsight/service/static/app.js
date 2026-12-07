"use strict";
// SolarSight live: scrub through the tracking catalogue over Helioviewer's images.
// Outlines are in disk coordinates (x west, y north, solar radii x scale); each channel's
// matrix maps them onto that Helioviewer frame's pixels (solarsight.tracking.outlines).

const HELIOVIEWER = "https://api.helioviewer.org/v2/downloadImage/";
const WINDOW_DAYS = 27;
const SVGNS = "http://www.w3.org/2000/svg";
const SEEN = new Set(["observed", "merged"]);
const FEATURES = [["coronal_hole", "scss", "show-scss"], ["coronal_hole_nssc", "nssc", "show-nssc"]];
const SERIES = [["area_msh", "union", "Either convention"],
                ["area_coronal_hole", "scss", "SCSS-Net"],
                ["area_coronal_hole_nssc", "nssc", "NSSC"]];
const BIRTH = {
  rotated_in: "rotated in at the east limb", appeared: "appeared on the disk",
  grew: "grew from a smaller region", split: "split from", from_cap: "split from a polar cap",
  after_gap: "first frame after a data gap", record_start: "start of the record",
  uncertain: "uncertain",
};
const DEATH = {
  rotated_out: "rotated out at the west limb", disappeared: "no longer outlined",
  merged: "merged into", rejoined: "rejoined", absorbed_by_cap: "absorbed by the polar cap",
  data_gap: "data gap", uncertain: "missed, then rotated out", record_end: "still open",
};
const BIRTH_SHORT = {
  rotated_in: "rotated in", appeared: "appeared", grew: "grew", split: "split",
  from_cap: "from cap", after_gap: "after gap", record_start: "record start",
  uncertain: "uncertain",
};

const $ = (id) => document.getElementById(id);
const state = {
  status: null, timeline: [], window: null, runs: [], index: -1, run: null,
  cache: new Map(), track: null, trackId: null, play: null, imageTimer: null,
  imageFailed: false, seq: 0, channel: 193,
};

// ------------------------------------------------------------------ helpers
async function api(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response.json();
}
function svgEl(tag, attrs, parent) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}
function el(tag, text, parent, cls) {
  const e = document.createElement(tag);
  if (text !== undefined && text !== null) e.textContent = text;
  if (cls) e.className = cls;
  if (parent) parent.appendChild(e);
  return e;
}
const ms = (iso) => Date.parse(String(iso).replace(/(\.\d{3})\d+/, "$1"));
const dayMs = 86400000;
function addDays(date, n) {
  return new Date(Date.parse(date + "T00:00:00Z") + n * dayMs).toISOString().slice(0, 10);
}
function fmtTime(iso) {
  if (!iso) return "–";
  return new Date(ms(iso)).toISOString().slice(0, 16).replace("T", " ") + " UT";
}
const fmtArea = (v) => (v === null || v === undefined || Number.isNaN(v)) ? "–"
  : Math.round(v).toLocaleString("en-US");
function niceMax(v) {
  if (!(v > 0)) return 1;
  const p = 10 ** Math.floor(Math.log10(v));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= v) return m * p;
  return 10 * p;
}
function ringsToPath(rings) {
  let d = "";
  for (const ring of rings || []) {
    if (ring.length < 6) continue;
    d += `M${ring[0]} ${ring[1]}`;
    for (let k = 2; k < ring.length; k += 2) d += `L${ring[k]} ${ring[k + 1]}`;
    d += "Z";
  }
  return d;
}
function getRun(id) {
  if (!state.cache.has(id)) {
    const p = api(`/api/runs/${id}`).catch((e) => { state.cache.delete(id); throw e; });
    state.cache.set(id, p);
    if (state.cache.size > 400) state.cache.delete(state.cache.keys().next().value);
  }
  return state.cache.get(id);
}
function channelOf(run) {
  const usable = run.channels.filter((c) => c.image_id && c.matrix);
  return usable.find((c) => c.wavelength === state.channel)
    || usable.find((c) => c.wavelength === 193) || usable[0] || null;
}
function imageUrl(channel) {
  const stage = $("stage");
  const px = Math.round(stage.clientWidth * (window.devicePixelRatio || 1));
  const width = Math.min(channel.width, Math.max(512, Math.ceil(px / 256) * 256));
  return `${HELIOVIEWER}?id=${channel.image_id}&width=${width}&type=webp`;
}

// ------------------------------------------------------------------ navigation
async function loadWindow(center) {
  const start = addDays(center, -Math.floor(WINDOW_DAYS / 2));
  const end = addDays(start, WINDOW_DAYS - 1);
  const data = await api(`/api/runs?start=${start}&end=${end}`);
  state.window = { start, end };
  state.runs = data.runs;
  $("slider").max = Math.max(0, state.runs.length - 1);
  $("window-start").textContent = start;
  $("window-end").textContent = end;
  drawOverview();
}
const inWindow = (date) => state.window && date >= state.window.start && date <= state.window.end;

async function goToRun(id) {
  const run = await getRun(id);
  if (!inWindow(run.run.date) || !state.runs.some((r) => r[0] === id)) {
    await loadWindow(run.run.date);
  }
  setIndex(state.runs.findIndex((r) => r[0] === id));
}

async function goToDate(date, hour = 0, direction = 1) {
  if (!inWindow(date)) await loadWindow(date);
  let candidates = state.runs.filter((r) => r[1].slice(0, 10) === date);
  if (!candidates.length) {
    const later = state.runs.filter((r) => r[1].slice(0, 10) > date);
    const earlier = state.runs.filter((r) => r[1].slice(0, 10) < date);
    candidates = direction > 0 ? (later.length ? [later[0]] : earlier.slice(-1))
      : (earlier.length ? earlier.slice(-1) : later.slice(0, 1));
  }
  if (!candidates.length) {
    $("frame-info").textContent = `No frames between ${state.window.start} and ${state.window.end}.`;
    return;
  }
  const best = candidates.reduce((a, b) =>
    Math.abs(new Date(ms(b[1])).getUTCHours() - hour) < Math.abs(new Date(ms(a[1])).getUTCHours() - hour) ? b : a);
  setIndex(state.runs.indexOf(best));
}

function setIndex(index) {
  if (index < 0 || index >= state.runs.length) return;
  state.index = index;
  $("slider").value = index;
  showRun(state.runs[index][0]);
}

async function step(direction) {
  const next = state.index + direction;
  if (next >= 0 && next < state.runs.length) return setIndex(next);
  const id = state.run && (direction > 0 ? state.run.next : state.run.previous);
  if (id) await goToRun(id);
  else stopPlay();
}

async function stepDay(direction) {
  if (!state.run) return;
  const date = addDays(state.run.run.date, direction);
  const hour = new Date(ms(state.run.run.requested)).getUTCHours();
  await goToDate(date, hour, direction);
}

function togglePlay() {
  if (state.play) return stopPlay();
  state.play = setInterval(() => step(1), 700);
  $("play").setAttribute("aria-pressed", "true");
  $("play").textContent = "Pause";
}
function stopPlay() {
  clearInterval(state.play);
  state.play = null;
  $("play").setAttribute("aria-pressed", "false");
  $("play").textContent = "Play";
}

// ------------------------------------------------------------------ one frame
async function showRun(id) {
  const seq = ++state.seq;
  let run;
  try {
    run = await getRun(id);
  } catch (e) {
    $("frame-info").textContent = `Could not load frame ${id}: ${e.message}`;
    return;
  }
  if (seq !== state.seq) return;
  state.run = run;
  $("date").value = run.run.date;
  drawOverlay();
  frameInfo();
  holesTable();
  scheduleImage();
  writeHash();
  drawOverview();
  if (state.track) drawTrackChart();
  for (const near of [run.previous, run.next]) if (near) getRun(near).catch(() => {});
}

function frameInfo() {
  const r = state.run.run;
  const channel = channelOf(state.run);
  const used = state.run.channels.filter((c) => c.status === "used").length;
  const parts = [`Requested ${fmtTime(r.requested)}`,
    channel ? `${channel.wavelength} Å image ${fmtTime(channel.date_obs)}` : "no image id",
    `${used}/7 channels used`, r.quality === "good" ? null : `${r.quality} frame`,
    r.origin === "archive" ? "daily archive" : r.origin];
  $("frame-info").textContent = parts.filter(Boolean).join(" · ");
}

function scheduleImage() {
  clearTimeout(state.imageTimer);
  const img = $("sun");
  img.classList.add("loading");
  state.imageTimer = setTimeout(loadImage, state.play ? 0 : 150);
}

function loadImage() {
  const run = state.run;
  const channel = channelOf(run);
  const img = $("sun");
  const note = $("image-note");
  if (!channel) {
    showPlainDisk("No Helioviewer image recorded for this frame.");
    return;
  }
  const url = imageUrl(channel);
  img.onload = () => {
    if (state.run !== run) return;
    img.classList.remove("loading");
    note.hidden = true;
    if (state.imageFailed) { state.imageFailed = false; drawOverlay(); }
    preload();
  };
  img.onerror = () => {
    if (state.run === run) showPlainDisk("Image unavailable from Helioviewer: outlines on a plain disk.");
  };
  img.alt = `AIA ${channel.wavelength} Å, ${fmtTime(channel.date_obs)}`;
  img.src = url;
}

function showPlainDisk(message) {
  const img = $("sun");
  img.removeAttribute("src");
  img.classList.remove("loading");
  $("image-note").textContent = message;
  $("image-note").hidden = false;
  if (!state.imageFailed) { state.imageFailed = true; drawOverlay(); }
}

function preload() {
  if (state.play) return;
  for (const k of [1, 2, -1, -2]) {
    const r = state.runs[state.index + k];
    if (!r) continue;
    getRun(r[0]).then((run) => {
      const c = channelOf(run);
      if (c) { const im = new Image(); im.src = imageUrl(c); }
    }).catch(() => {});
  }
}

function drawOverlay() {
  const run = state.run;
  const svg = $("overlay");
  const labels = $("labels");
  svg.replaceChildren();
  labels.replaceChildren();
  const channel = channelOf(run);
  const s = run.scale;
  // Without an image id, draw on a 1024 px canonical grid (disk radius 400 px).
  const [W, H, m] = channel ? [channel.width, channel.height, channel.matrix]
    : [1024, 1024, [400, 0, 0, -400, 512, 512]];
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const g = svgEl("g", { transform: `matrix(${m[0] / s} ${m[1] / s} ${m[2] / s} ${m[3] / s} ${m[4]} ${m[5]})` }, svg);
  if (state.imageFailed || !channel) svgEl("circle", { cx: 0, cy: 0, r: s, class: "plain-disk" }, g);
  for (const [feature, cls, toggle] of FEATURES) {
    if (!$(toggle).checked || !run.outlines[feature]) continue;
    const d = ringsToPath(run.outlines[feature]);
    if (!d) continue;
    svgEl("path", { d, class: "halo" }, g);
    svgEl("path", { d, class: cls }, g);
  }
  const showIds = $("show-ids").checked;
  for (const o of run.objects) {
    const d = ringsToPath(o.outline);
    if (!d) continue;
    const chosen = o.tracks.some((t) => t.track_id === state.trackId);
    if (chosen) {
      svgEl("path", { d, class: "halo" }, g);
      svgEl("path", { d, class: "chosen" }, g);
    }
    const hit = svgEl("path", { d, class: "hit", "fill-rule": "evenodd" }, g);
    const title = svgEl("title", {}, hit);
    title.textContent = o.tracks.length ? o.tracks.map((t) => t.track_id).join(", ")
      : "not tracked (degraded frame)";
    hit.addEventListener("click", () => { if (o.tracks.length) selectTrack(o.tracks[0].track_id); });
    if (showIds && o.tracks.length) {
      const x = o.disk_x / s, y = o.disk_y / s;
      const X = m[0] * x + m[2] * y + m[4], Y = m[1] * x + m[3] * y + m[5];
      const span = el("span", o.tracks[0].track_id + (o.tracks.length > 1 ? ` +${o.tracks.length - 1}` : ""),
        labels, chosen ? "chosen" : "");
      span.style.left = `${(100 * X) / W}%`;
      span.style.top = `${(100 * Y) / H}%`;
    }
  }
  if ($("show-limb").checked) svgEl("circle", { cx: 0, cy: 0, r: s, class: "limb" }, g);
}

function holesTable() {
  const body = $("holes");
  body.replaceChildren();
  const objects = [...state.run.objects].sort((a, b) => b.area_msh - a.area_msh);
  $("no-holes").hidden = objects.length > 0;
  for (const o of objects) {
    const tr = el("tr", null, body);
    const ids = el("td", null, tr);
    if (o.tracks.length) {
      for (const t of o.tracks) {
        const b = el("button", t.track_id, ids);
        b.addEventListener("click", () => selectTrack(t.track_id));
        if (t.track_id === state.trackId) tr.className = "chosen";
      }
    } else {
      el("span", o.kind === "cap" ? "polar cap" : "not tracked", ids, "muted");
    }
    const t = o.tracks[0];
    el("td", t ? (o.kind === "cap" ? "polar cap" : (BIRTH_SHORT[t.birth] || t.birth)) : "–", tr);
    el("td", fmtArea(o.area_msh), tr, "num");
  }
}

// ------------------------------------------------------------------ tracks
async function selectTrack(id) {
  state.trackId = id;
  let track;
  try {
    track = await api(`/api/tracks/${encodeURIComponent(id)}`);
  } catch (e) {
    return;
  }
  if (state.trackId !== id) return;
  state.track = track;
  renderTrack();
  drawOverlay();
  holesTable();
  writeHash();
}

function linkButton(text, id, parent) {
  const b = el("button", text, parent);
  b.addEventListener("click", () => selectTrack(id));
  return b;
}

function renderTrack() {
  const { track: t, observations, events } = state.track;
  $("track").hidden = false;
  $("track-title").textContent = t.kind === "cap" ? `${t.track_id} (polar cap)` : t.track_id;
  const facts = $("track-facts");
  facts.replaceChildren();
  const fact = (term) => { el("dt", term, facts); return el("dd", null, facts); };
  fact("Seen").textContent = `${t.first_seen} to ${t.last_seen} (${t.observed_days} of ${t.span_days + 1} days)`;
  const born = fact("First seen as");
  born.textContent = (BIRTH[t.birth] || t.birth) + (t.split_from ? " " : "");
  if (t.split_from) linkButton(t.split_from, t.split_from, born);
  const died = fact("Ended");
  died.textContent = (DEATH[t.death] || t.death) + (t.merged_into ? " " : "")
    + (t.death !== "record_end" && t.death_date ? ` (${t.death_date})` : "");
  if (t.merged_into) linkButton(t.merged_into, t.merged_into, died);
  fact("Peak area").textContent = `${fmtArea(t.peak_area_msh)} MSH`;
  if (t.transient) fact("Note").textContent = "transient: matched on fewer than 3 days";
  const seen = observations.filter((o) => SEEN.has(o.status));
  $("track-first").onclick = () => seen.length && goToRun(seen[0].run_id);
  $("track-last").onclick = () => seen.length && goToRun(seen[seen.length - 1].run_id);
  const list = $("track-events");
  list.replaceChildren();
  for (const e of events) {
    el("li", `${e.date}: ${e.event}${e.kind ? " (" + e.kind + ")" : ""}${e.other ? " — " + e.other : ""}`, list);
  }
  const body = $("track-table");
  body.replaceChildren();
  for (const o of observations) {
    const tr = el("tr", null, body);
    el("td", fmtTime(o.time).replace(" UT", ""), tr);
    el("td", o.status, tr);
    for (const [key] of SERIES) el("td", SEEN.has(o.status) ? fmtArea(o[key]) : "–", tr, "num");
  }
  drawTrackChart();
}

function drawTrackChart() {
  const svg = $("track-chart");
  const tip = $("track-tip");
  svg.replaceChildren();
  if (!state.track) return;
  const obs = state.track.observations.map((o) => ({ ...o, t: ms(o.time) }));
  if (!obs.length) return;
  const W = svg.clientWidth || 360, H = 190;
  const margin = { l: 44, r: 10, t: 8, b: 22 };
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("aria-label", `Area of ${state.track.track.track_id} over time`);
  let t0 = obs[0].t, t1 = obs[obs.length - 1].t;
  if (t1 - t0 < dayMs) { t0 -= dayMs / 2; t1 += dayMs / 2; }
  const seen = obs.filter((o) => SEEN.has(o.status));
  const yMax = niceMax(Math.max(1, ...seen.flatMap((o) => SERIES.map(([k]) => o[k] || 0))));
  const x = (t) => margin.l + ((t - t0) / (t1 - t0)) * (W - margin.l - margin.r);
  const y = (v) => H - margin.b - (v / yMax) * (H - margin.t - margin.b);
  for (let k = 0; k <= 4; k++) {
    const v = (yMax * k) / 4;
    svgEl("line", { x1: margin.l, x2: W - margin.r, y1: y(v), y2: y(v), class: k ? "grid" : "axis" }, svg);
    const label = svgEl("text", { x: margin.l - 6, y: y(v) + 4, "text-anchor": "end" }, svg);
    label.textContent = v >= 10000 ? `${v / 1000}K` : v.toLocaleString("en-US");
  }
  const days = (t1 - t0) / dayMs;
  const stepDays = days > 60 ? 30 : days > 20 ? 7 : days > 6 ? 2 : 1;
  for (let d = Math.ceil(t0 / dayMs / stepDays) * stepDays; d * dayMs <= t1; d += stepDays) {
    const label = svgEl("text", { x: x(d * dayMs), y: H - 6, "text-anchor": "middle" }, svg);
    label.textContent = new Date(d * dayMs).toISOString().slice(5, 10);
  }
  for (const [key, cls] of SERIES) {
    let d = "", run = [];
    const flush = () => {
      if (run.length > 1) d += "M" + run.map((o) => `${x(o.t).toFixed(1)} ${y(o[key] || 0).toFixed(1)}`).join("L");
      else if (run.length === 1) svgEl("circle", { cx: x(run[0].t), cy: y(run[0][key] || 0), r: 3, class: `dot s-${cls}`, fill: `var(--series-${cls})` }, svg);
      run = [];
    };
    for (const o of obs) { if (SEEN.has(o.status)) run.push(o); else flush(); }
    flush();
    if (d) svgEl("path", { d, class: `series s-${cls}` }, svg);
  }
  for (const o of obs) {
    if (!SEEN.has(o.status)) {
      svgEl("line", { x1: x(o.t), x2: x(o.t), y1: H - margin.b, y2: H - margin.b - 8, class: "miss" }, svg);
    }
  }
  if (state.run) {
    const now = ms(state.run.run.time || state.run.run.requested);
    if (now >= t0 && now <= t1) svgEl("line", { x1: x(now), x2: x(now), y1: margin.t, y2: H - margin.b, class: "now" }, svg);
  }
  const cross = svgEl("line", { y1: margin.t, y2: H - margin.b, class: "cross", visibility: "hidden" }, svg);
  const dots = SERIES.map(([, cls]) => svgEl("circle", { r: 4, class: "dot", fill: `var(--series-${cls})`, visibility: "hidden" }, svg));
  const hit = svgEl("rect", { x: margin.l, y: 0, width: W - margin.l - margin.r, height: H, fill: "transparent" }, svg);
  const nearest = (event) => {
    const box = svg.getBoundingClientRect();
    const px = ((event.clientX - box.left) / box.width) * W;
    return obs.reduce((a, b) => (Math.abs(x(b.t) - px) < Math.abs(x(a.t) - px) ? b : a));
  };
  hit.addEventListener("pointermove", (event) => {
    const o = nearest(event);
    cross.setAttribute("x1", x(o.t)); cross.setAttribute("x2", x(o.t));
    cross.setAttribute("visibility", "visible");
    SERIES.forEach(([key], k) => {
      const show = SEEN.has(o.status) && o[key] !== null;
      dots[k].setAttribute("visibility", show ? "visible" : "hidden");
      if (show) { dots[k].setAttribute("cx", x(o.t)); dots[k].setAttribute("cy", y(o[key] || 0)); }
    });
    tip.replaceChildren();
    el("div", `${fmtTime(o.time)} · ${o.status}`, tip, "t");
    if (SEEN.has(o.status)) {
      for (const [key, cls, name] of SERIES) {
        const row = el("div", null, tip, "row");
        const key_ = el("i", null, row, `line line-${cls}`);
        key_.setAttribute("aria-hidden", "true");
        el("b", `${fmtArea(o[key])} MSH`, row);
        el("span", name, row);
      }
    }
    el("div", "click to show this frame", tip, "t");
    tip.hidden = false;
    const box = svg.getBoundingClientRect();
    const left = (x(o.t) / W) * box.width;
    tip.style.left = `${Math.min(Math.max(0, left - 80), box.width - 170)}px`;
    tip.style.top = `${box.height + 4}px`;
  });
  hit.addEventListener("pointerleave", () => {
    tip.hidden = true;
    cross.setAttribute("visibility", "hidden");
    dots.forEach((d) => d.setAttribute("visibility", "hidden"));
  });
  hit.addEventListener("click", (event) => goToRun(nearest(event).run_id));
}

// ------------------------------------------------------------------ the whole record
function drawOverview() {
  const svg = $("overview");
  const tip = $("overview-tip");
  svg.replaceChildren();
  const days = state.timeline;
  if (!days.length) return;
  const W = svg.clientWidth || 1000, H = 64;
  const margin = { l: 4, r: 4, t: 4, b: 16 };
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const t0 = Date.parse(days[0][0] + "T00:00:00Z");
  const t1 = Date.parse(days[days.length - 1][0] + "T00:00:00Z") + dayMs;
  const cols = Math.max(1, Math.floor(W - margin.l - margin.r));
  const col = (t) => Math.min(cols - 1, Math.floor(((t - t0) / (t1 - t0)) * cols));
  const holes = new Array(cols).fill(null);
  const firstDay = new Array(cols).fill(null);
  for (const d of days) {
    const c = col(Date.parse(d[0] + "T00:00:00Z"));
    holes[c] = Math.max(holes[c] ?? 0, d[2]);
    if (firstDay[c] === null) firstDay[c] = d;
  }
  const yMax = Math.max(1, ...holes.filter((v) => v !== null));
  const x = (c) => margin.l + c + 0.5;
  const xt = (t) => margin.l + ((t - t0) / (t1 - t0)) * cols;
  const y = (v) => H - margin.b - (v / yMax) * (H - margin.t - margin.b);
  let wash = "", ink = "", open = false, startCol = 0, last = 0;
  holes.forEach((v, c) => {
    if (v === null) {
      if (open) { wash += `L${x(last)} ${y(0)}L${x(startCol)} ${y(0)}Z`; open = false; }
      return;
    }
    if (!open) { wash += `M${x(c)} ${y(v)}`; ink += `M${x(c)} ${y(v)}`; open = true; startCol = c; }
    else { wash += `L${x(c)} ${y(v)}`; ink += `L${x(c)} ${y(v)}`; }
    last = c;
  });
  if (open) wash += `L${x(last)} ${y(0)}L${x(startCol)} ${y(0)}Z`;
  svgEl("line", { x1: margin.l, x2: W - margin.r, y1: y(0), y2: y(0), class: "axis" }, svg);
  svgEl("path", { d: wash, class: "wash" }, svg);
  svgEl("path", { d: ink, class: "ink" }, svg);
  const y0 = new Date(t0).getUTCFullYear(), y1 = new Date(t1).getUTCFullYear();
  const every = cols / (y1 - y0 + 1) < 40 ? 2 : 1;
  for (let year = y0 + 1; year <= y1; year++) {
    if (year % every) continue;
    const t = Date.UTC(year, 0, 1);
    const label = svgEl("text", { x: xt(t), y: H - 3, "text-anchor": "middle" }, svg);
    label.textContent = year;
  }
  if (state.window) {
    const a = xt(Date.parse(state.window.start + "T00:00:00Z"));
    const b = xt(Date.parse(state.window.end + "T00:00:00Z") + dayMs);
    svgEl("rect", { x: a, y: margin.t - 2, width: Math.max(2, b - a), height: H - margin.t - margin.b + 2, class: "window-mark" }, svg);
  }
  if (state.run) {
    const t = ms(state.run.run.requested);
    svgEl("line", { x1: xt(t), x2: xt(t), y1: margin.t - 3, y2: H - margin.b, class: "now" }, svg);
  }
  const cross = svgEl("line", { y1: margin.t, y2: H - margin.b, class: "cross", visibility: "hidden" }, svg);
  const pick = (event) => {
    const box = svg.getBoundingClientRect();
    const c = Math.min(cols - 1, Math.max(0, Math.floor(((event.clientX - box.left) / box.width) * W - margin.l)));
    for (let r = 0; r < cols; r++) {  // the nearest column with data
      for (const k of [c - r, c + r]) {
        if (k >= 0 && k < cols && firstDay[k] !== null) return { c, day: firstDay[k] };
      }
    }
    return { c, day: null };
  };
  svg.onpointermove = (event) => {
    const { c, day } = pick(event);
    cross.setAttribute("x1", x(c)); cross.setAttribute("x2", x(c));
    cross.setAttribute("visibility", "visible");
    if (!day) return;
    tip.replaceChildren();
    el("div", day[0], tip, "t");
    const row = el("div", null, tip, "row");
    el("b", `${day[2]} holes`, row);
    el("span", `largest total ${fmtArea(day[3])} MSH`, row);
    tip.hidden = false;
    const box = svg.getBoundingClientRect();
    tip.style.left = `${Math.min(Math.max(0, (x(c) / W) * box.width - 70), box.width - 200) + 20}px`;
    tip.style.top = `${box.height + 18}px`;
  };
  svg.onpointerleave = () => { tip.hidden = true; cross.setAttribute("visibility", "hidden"); };
  svg.onclick = (event) => { const { day } = pick(event); if (day) goToDate(day[0]); };
}

// ------------------------------------------------------------------ state in the URL
function writeHash() {
  const params = new URLSearchParams();
  if (state.run) params.set("run", state.run.run.run_id);
  if (state.trackId) params.set("track", state.trackId);
  if (state.channel !== 193) params.set("ch", state.channel);
  history.replaceState(null, "", `#${params}`);
}
function readHash() {
  return new URLSearchParams(location.hash.slice(1));
}

async function refreshStatus() {
  try {
    const s = await api("/api/status");
    state.status = s;
    const last = s.last_tracked;
    const live = s.origins && (s.origins.hourly || s.origins.backfill);
    $("status").textContent = last
      ? `Newest frame ${fmtTime(last.time)}${live ? "" : " (archive only so far)"} · ${(s.runs.tracked || 0).toLocaleString("en-US")} frames since ${s.first}`
      : "No frames yet.";
  } catch (e) {
    $("status").textContent = "The catalogue is not available yet.";
  }
}

// ------------------------------------------------------------------ start
function bind() {
  $("prev-run").onclick = () => step(-1);
  $("next-run").onclick = () => step(1);
  $("prev-day").onclick = () => stepDay(-1);
  $("next-day").onclick = () => stepDay(1);
  $("play").onclick = togglePlay;
  $("latest").onclick = () => state.status?.last_tracked && goToRun(state.status.last_tracked.run_id);
  $("slider").oninput = (e) => setIndex(Number(e.target.value));
  $("date").onchange = (e) => e.target.value && goToDate(e.target.value);
  const shiftWindow = (direction) => {
    if (!state.window) return;
    const center = addDays(state.window.start, Math.floor(WINDOW_DAYS / 2));
    const hour = state.run ? new Date(ms(state.run.run.requested)).getUTCHours() : 0;
    goToDate(addDays(center, direction * WINDOW_DAYS), hour, direction);
  };
  $("prev-window").onclick = () => shiftWindow(-1);
  $("next-window").onclick = () => shiftWindow(1);
  $("channel").onchange = (e) => {
    state.channel = Number(e.target.value);
    if (state.run) { drawOverlay(); frameInfo(); scheduleImage(); writeHash(); }
  };
  for (const id of ["show-scss", "show-nssc", "show-ids", "show-limb"]) {
    $(id).onchange = () => state.run && drawOverlay();
  }
  document.addEventListener("keydown", (e) => {
    const tag = (e.target.tagName || "").toLowerCase();
    if (tag === "select" || (tag === "input" && e.target.type !== "range" && e.target.type !== "checkbox")) return;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      const direction = e.key === "ArrowRight" ? 1 : -1;
      if (e.shiftKey) stepDay(direction); else step(direction);
    } else if (e.key === " " && tag !== "button") {
      e.preventDefault();
      togglePlay();
    }
  });
  let resize;
  window.addEventListener("resize", () => {
    clearTimeout(resize);
    resize = setTimeout(() => { drawOverview(); drawTrackChart(); }, 150);
  });
  setInterval(refreshStatus, 10 * 60 * 1000);
}

async function start() {
  bind();
  await refreshStatus();
  if (!state.status) return;
  try {
    state.timeline = (await api("/api/timeline")).days;
  } catch (e) {
    state.timeline = [];
  }
  const hash = readHash();
  if (hash.get("ch")) {
    state.channel = Number(hash.get("ch"));
    $("channel").value = String(state.channel);
  }
  const run = Number(hash.get("run")) || state.status.last_tracked?.run_id;
  if (run) await goToRun(run);
  if (hash.get("track")) selectTrack(hash.get("track"));
}

start();
