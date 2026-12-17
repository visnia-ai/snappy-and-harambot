// Training dashboard. Polls the server every few seconds and redraws; nothing is computed here.

const $ = (sel, root = document) => root.querySelector(sel);
const el = (tag, props = {}, ...kids) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...kids);
  return node;
};
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const pct = (v) => `${Math.round(v * 100)}%`;
const POLL_MS = 3000;

async function api(path, options) {
  const res = await fetch(path, options);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail ?? detail; } catch { /* not JSON */ }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return res.json();
}

const state = { selected: null, run: null, clip: null, view: "eval" };
const VIEWS = {
  eval: { list: "clips", note: "The policy as it would be deployed, exploration noise off: stand, forward, sideways, turn." },
  grid: { list: "grids", note: (run) => `Nine of the ${run.config.n_worlds} worlds training runs at once, each with its own random command and its own slightly different copy of the robot, exploration noise on.` },
};

// ------------------------------------------------------------------ line charts
// One series per chart: a 2px line on hairline grid, the latest value in the caption,
// and a crosshair that snaps to the nearest iteration on hover or arrow keys.

const charts = new WeakMap();

function drawChart(canvas) {
  const c = charts.get(canvas);
  const dpr = Math.min(devicePixelRatio || 1, 2), w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) { canvas.width = w * dpr; canvas.height = h * dpr; }
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  const pts = c.points, pad = { l: 6, r: 10, t: 14, b: 16 };
  g.font = "10.5px ui-monospace, Menlo, monospace";
  if (!pts.length) { g.fillStyle = css("--text-muted"); g.fillText("no data yet", pad.l, h / 2); return; }

  let lo = Math.min(...pts.map((p) => p[1])), hi = Math.max(...pts.map((p) => p[1]));
  if (c.rule) { lo = Math.min(lo, c.rule.value); hi = Math.max(hi, c.rule.value); }
  if (c.zero) lo = Math.min(lo, 0);
  if (hi - lo < 1e-9) { hi += 1; if (!c.zero) lo -= 1; }      // a flat line: give it room without inventing negatives
  const span = hi - lo;
  lo -= span * 0.06; hi += span * 0.06;
  const X = (x) => pad.l + (w - pad.l - pad.r) * (x / Math.max(c.xmax, 1));
  const Y = (y) => h - pad.b - (h - pad.t - pad.b) * ((y - lo) / (hi - lo));
  c.X = X; c.Y = Y;

  g.strokeStyle = css("--hairline"); g.lineWidth = 1;
  for (const f of [0, 0.5, 1]) { const y = Math.round(pad.t + (h - pad.t - pad.b) * f) + 0.5; g.beginPath(); g.moveTo(pad.l, y); g.lineTo(w - pad.r, y); g.stroke(); }
  g.fillStyle = css("--text-muted");
  g.fillText(c.fmt(hi - span * 0.06), pad.l, 10);
  g.fillText(c.fmt(lo + span * 0.06), pad.l, h - pad.b - 3);
  g.textAlign = "right"; g.fillText(`iteration ${c.xmax}`, w - pad.r, h - 3); g.textAlign = "left";

  if (c.rule) {
    const y = Math.round(Y(c.rule.value)) + 0.5;
    g.strokeStyle = css("--text-secondary"); g.beginPath(); g.moveTo(pad.l, y); g.lineTo(w - pad.r, y); g.stroke();
    g.fillStyle = css("--text-secondary"); g.textAlign = "right"; g.fillText(c.rule.label, w - pad.r, y - 3); g.textAlign = "left";
  }

  g.strokeStyle = css("--series-1"); g.lineWidth = 2; g.lineJoin = g.lineCap = "round";
  g.beginPath();
  pts.forEach((p, i) => (i ? g.lineTo(X(p[0]), Y(p[1])) : g.moveTo(X(p[0]), Y(p[1]))));
  g.stroke();
  const mark = (p, r) => {         // a dot with a ring in the surface colour, so it reads over the line
    g.fillStyle = css("--surface-1"); g.beginPath(); g.arc(X(p[0]), Y(p[1]), r + 2, 0, 7); g.fill();
    g.fillStyle = css("--series-1"); g.beginPath(); g.arc(X(p[0]), Y(p[1]), r, 0, 7); g.fill();
  };
  if (c.dots) for (const p of pts) mark(p, 3);
  mark(pts.at(-1), 4);

  if (c.hover != null) {
    const p = pts[c.hover], x = Math.round(X(p[0])) + 0.5;
    g.strokeStyle = css("--text-muted"); g.lineWidth = 1; g.beginPath(); g.moveTo(x, pad.t); g.lineTo(x, h - pad.b); g.stroke();
    mark(p, 4);
  }
}

function showTip(canvas) {
  const c = charts.get(canvas), tip = $("#tip");
  if (c.hover == null) { tip.hidden = true; return; }
  const p = c.points[c.hover], box = canvas.getBoundingClientRect();
  tip.replaceChildren(el("b", { textContent: c.fmt(p[1]) }), el("span", { textContent: `${c.title} · iteration ${p[0]}` }));
  tip.hidden = false;
  const x = box.left + c.X(p[0]), y = box.top + c.Y(p[1]);
  tip.style.left = `${Math.min(x + 12, innerWidth - tip.offsetWidth - 8)}px`;
  tip.style.top = `${Math.max(8, y - tip.offsetHeight - 10)}px`;
}

function chart(figure, title, points, opts = {}) {
  const canvas = $("canvas", figure);
  const prev = charts.get(canvas);
  const c = { title, points, fmt: (v) => v.toFixed(2), xmax: points.at(-1)?.[0] ?? 1, hover: null, ...opts };
  if (prev?.hover != null && prev.hover < points.length) c.hover = prev.hover;
  charts.set(canvas, c);
  $("b", figure).textContent = points.length ? c.fmt(points.at(-1)[1]) : "";
  canvas.setAttribute("aria-label", points.length ? `${title}: latest ${c.fmt(points.at(-1)[1])} at iteration ${points.at(-1)[0]}. Arrow keys step through iterations.` : `${title}: no data yet`);
  if (!prev) {
    const set = (i) => { const k = charts.get(canvas); k.hover = i; drawChart(canvas); showTip(canvas); };
    canvas.tabIndex = 0;
    canvas.addEventListener("pointermove", (e) => {
      const k = charts.get(canvas);
      if (!k.points.length || !k.X) return;
      const x = e.clientX - canvas.getBoundingClientRect().left;
      let best = 0;
      k.points.forEach((p, i) => { if (Math.abs(k.X(p[0]) - x) < Math.abs(k.X(k.points[best][0]) - x)) best = i; });
      set(best);
    });
    canvas.addEventListener("pointerleave", () => set(null));
    canvas.addEventListener("blur", () => set(null));
    canvas.addEventListener("keydown", (e) => {
      const k = charts.get(canvas), step = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
      if (!step || !k.points.length) return;
      e.preventDefault();
      set(Math.max(0, Math.min(k.points.length - 1, (k.hover ?? k.points.length - 1) + step)));
    });
  }
  drawChart(canvas);
}

// Keep a grid of figures in step with a list of keys, reusing the ones already there.
function figures(container, keys) {
  const have = new Map([...container.children].map((f) => [f.dataset.key, f]));
  const wanted = keys.map((key) => have.get(key) ?? el("figure", { }, el("figcaption", {}, el("span"), el("b")), el("canvas")));
  wanted.forEach((f, i) => { f.dataset.key = keys[i]; });
  if (wanted.length !== container.children.length || wanted.some((f, i) => container.children[i] !== f)) container.replaceChildren(...wanted);
  return wanted;
}

// ------------------------------------------------------------------ page sections

const TERM_NOTES = {
  progress: "progress toward command", track_velocity: "velocity tracking", track_turn: "turn tracking",
  air_time: "step air time", alive: "alive", tilt: "tilt", bounce: "vertical bounce", wobble: "roll and pitch rate",
  height: "height error", torque: "servo torque", over_rated: "torque over rating", joint_speed: "joint speed over limit",
  action_rate: "action change", joint_limit: "near joint limit", slip: "foot slip", posture: "pose error at rest", fell: "falls",
};

function renderRuns(runs) {
  $("#runs").replaceChildren(...runs.map((r) => el("li", {}, el("button", {
    type: "button", ariaCurrent: String(r.name === state.selected), onclick: () => select(r.name) },
    el("span", { className: "row" }, el("span", { className: "name", textContent: r.name }),
      el("span", { className: `pill ${r.status}`, textContent: r.status })),
    el("small", { textContent: `${r.robot} · ${r.task} · ${r.done}/${r.iterations}` }),
    el("span", { className: "mini" }, el("i", { style: `width:${100 * r.done / Math.max(1, r.iterations)}%` }))))));
  const resume = $("#new-run [name=resume]"), keep = resume.value;
  resume.replaceChildren(el("option", { value: "", textContent: "Scratch" }),
    ...runs.filter((r) => r.has_model).map((r) => el("option", { value: r.name, textContent: `Checkpoint of ${r.name} (${r.done} iterations)` })));
  if ([...resume.options].some((o) => o.value === keep)) resume.value = keep;
  $("#main").hidden = !runs.length;
  $("#empty").hidden = !!runs.length;
  if (!state.selected && runs.length) select(runs[0].name);
}

function renderRun(run) {
  state.run = run;
  const h = run.history, last = h.at(-1) ?? {}, total = Math.max(run.iterations ?? 1, last.it ?? 0);
  $("#run-name").textContent = run.name;
  $("#run-sub").textContent = `${run.robot} on ${run.task} · ${run.config.n_worlds} worlds · design ${run.config.model_hash ?? "unknown"}`;
  const pill = $("#run-status");
  pill.className = `pill ${run.status}`; pill.textContent = run.status;
  $("#stop").hidden = !run.stoppable;          // only runs started from this page can be stopped from it
  $("#bar").style.width = `${100 * (last.it ?? 0) / total}%`;
  $(".progress").setAttribute("aria-valuenow", Math.round(100 * (last.it ?? 0) / total));
  const left = last.sps ? (total - last.it) * run.config.n_worlds * run.config.horizon / last.sps : null;
  const facts = [["Iteration", `${last.it ?? 0} / ${run.iterations}`], ["Experience", `${((last.steps ?? 0) / 1e6).toFixed(1)}M steps`],
    ["Speed", last.sps ? `${(last.sps / 1000).toFixed(1)}k steps/s` : "–"],
    ["Time left", run.status === "running" && left != null ? (left > 90 ? `${Math.round(left / 60)} min` : `${Math.round(left)} s`) : "–"]];
  $("#facts").replaceChildren(...facts.map(([k, v]) => el("div", {}, el("dt", { textContent: k }), el("dd", { textContent: v }))));

  // clips
  const pick = $("#clip-pick"), list = run[VIEWS[state.view].list] ?? [];
  pick.max = Math.max(0, list.length - 1);
  pick.disabled = list.length < 2;
  if ($("#clip-follow").checked || +pick.value >= list.length) pick.value = pick.max;
  showClip();

  // latest evaluation table and servo bars
  const rep = run.report;
  $("#eval-when").textContent = rep ? `· iteration ${rep.iteration}` : "";
  $("#eval tbody").replaceChildren(...(rep ? rep.commands.map((c) => {
    const axis = c.command.findIndex((v) => v !== 0), turn = axis === 2, k = turn ? 1 : 100, unit = turn ? "rad/s" : "cm/s";
    const a = axis < 0 ? 0 : axis;
    return el("tr", {}, el("td", { textContent: c.label }),
      el("td", { className: "num", textContent: axis < 0 ? "still" : `${(c.commanded[a] * k).toFixed(1)} ${unit}` }),
      el("td", { className: "num", textContent: axis < 0 ? `${(Math.hypot(c.achieved[0], c.achieved[1]) * 100).toFixed(1)} cm/s` : `${(c.achieved[a] * k).toFixed(1)} ${unit}` }),
      el("td", { className: "num", textContent: pct(c.tracking) }), el("td", { className: "num", textContent: c.falls }));
  }) : [el("tr", {}, el("td", { colSpan: 5, className: "note", textContent: "The first evaluation has not run yet." }))]));

  const bars = $("#servos");
  if (rep) {
    const top = [...rep.joints].sort((a, b) => b.rms_over_rated - a.rms_over_rated).slice(0, 10);
    const scale = Math.max(1.25, ...top.map((j) => j.rms_over_rated)) * 1.05;
    bars.className = "bars padded";
    bars.replaceChildren(...top.map((j) => el("div", { className: "bar", tabIndex: 0,
      title: `${j.name}: average ${pct(j.rms_over_rated)} of rated, peak ${pct(j.peak_over_stall)} of stall, over rating ${pct(j.time_over_rated)} of the time` },
      el("span", { textContent: j.name.replace(/_joint$/, "") }),
      el("span", { className: "track" }, el("i", { style: `width:${100 * j.rms_over_rated / scale}%` })),
      el("span", { className: `value ${j.rms_over_rated > 1 ? "flag" : ""}`, textContent: `${pct(j.rms_over_rated)}${j.rms_over_rated > 1 ? " over" : ""}` }))));
    // The rating line sits over the bar column only: offset by the label column and its gap.
    const rule = el("span", { className: "rule" }, el("span", { textContent: "rated" }));
    rule.style.left = `calc(104px + (100% - 104px - 100px) * ${1 / scale})`;
    bars.append(rule);
  } else { bars.className = "bars"; bars.replaceChildren(); }

  // command tracking, one small chart per command
  const evals = h.filter((r) => r.eval);
  const labels = evals.length ? Object.keys(evals.at(-1).eval) : [];
  figures($("#tracking"), labels).forEach((f, i) => {
    $("span", f).textContent = labels[i];
    chart(f, `${labels[i]} tracking`, evals.map((r) => [r.it, r.eval[labels[i]] ?? 0]), { fmt: pct, xmax: total, dots: true, rule: { value: 1, label: "target" }, zero: true });
  });

  const series = (key) => h.filter((r) => r[key] != null).map((r) => [r.it, r[key]]);
  const training = [
    ["ret", "Return per episode", { fmt: (v) => v.toFixed(0) }],
    ["fall_rate", "Episodes ending in a fall", { fmt: pct, zero: true }],
    ["eval_worst", "Hardest-worked servo at evaluation", { fmt: pct, dots: true, zero: true, rule: { value: 1, label: "rated" } }],
    ["std", "Exploration noise", { fmt: (v) => v.toFixed(2) }],
  ];
  figures($("#training"), training.map((t) => t[0])).forEach((f, i) => {
    const [key, title, opts] = training[i];
    $("span", f).textContent = title;
    chart(f, title, series(key), { xmax: total, ...opts });
  });

  const terms = Object.keys(last).filter((k) => k.startsWith("term/")).map((k) => k.slice(5)).filter((k) => k !== "alive");
  figures($("#terms"), terms).forEach((f, i) => {
    const title = TERM_NOTES[terms[i]] ?? terms[i];
    $("span", f).textContent = title;
    chart(f, title, series(`term/${terms[i]}`), { xmax: total, fmt: (v) => (Math.abs(v) >= 10 ? v.toFixed(1) : v.toFixed(3)) });
  });

  $("#log").textContent = run.log.join("\n");
}

function showClip() {
  const run = state.run, pick = $("#clip-pick"), video = $("#clip"), view = VIEWS[state.view];
  const name = (run[view.list] ?? [])[+pick.value];
  $("#clip-label").textContent = name ? `iteration ${+name.match(/\d+/)[0]}` : "no clip yet";
  $("#clip-note").textContent = typeof view.note === "function" ? view.note(run) : view.note;
  const src = name ? `/api/runs/${run.name}/clips/${name}` : "";
  if (state.clip !== src) {
    state.clip = src;
    if (src) { video.src = src; video.play().catch(() => {}); } else video.removeAttribute("src");
  }
}

// A clip that fails to load is tried again on the next refresh instead of staying blank.
function retryClip() { state.clip = null; }

// ------------------------------------------------------------------ wiring

async function select(name) {
  state.selected = name;
  state.clip = null;
  $("#clip-follow").checked = true;
  await refresh();
}

// One refresh at a time: on a busy machine a slow answer must not pile further requests up behind it. A refresh asked
// for meanwhile (a new selection, say) runs once the current one is done.
let refreshing = null, refreshAgain = false;
async function refresh() {
  if (refreshing) { refreshAgain = true; return refreshing; }
  refreshing = (async () => {
    try {
      const runs = await api("/api/runs");
      renderRuns(runs);
      if (state.selected) renderRun(await api(`/api/runs/${state.selected}`));
    } catch (err) { console.error(err); }
  })();
  await refreshing;
  refreshing = null;
  if (refreshAgain) { refreshAgain = false; return refresh(); }
}

async function init() {
  const opts = await api("/api/options");
  const fill = (name, items) => $(`#new-run [name=${name}]`).replaceChildren(...items.map((v) => el("option", { value: v, textContent: v })));
  fill("robot", opts.robots);
  fill("task", opts.tasks);
  if (opts.tasks.includes("walk")) $("#new-run [name=task]").value = "walk";
  $("#machine").textContent = `${navigator.hardwareConcurrency ?? "?"} cores · CPU simulation`;

  for (const [id, view] of [["#view-eval", "eval"], ["#view-grid", "grid"]]) {
    $(id).addEventListener("click", () => {
      state.view = view;
      $("#view-eval").setAttribute("aria-pressed", view === "eval");
      $("#view-grid").setAttribute("aria-pressed", view === "grid");
      if (state.run) renderRun(state.run);
    });
  }
  $("#clip").addEventListener("error", retryClip);
  $("#clip-pick").addEventListener("input", () => { $("#clip-follow").checked = +$("#clip-pick").value === +$("#clip-pick").max; showClip(); });
  $("#clip-follow").addEventListener("change", () => { if ($("#clip-follow").checked) { $("#clip-pick").value = $("#clip-pick").max; showClip(); } });
  $("#stop").addEventListener("click", async () => {
    try { await api(`/api/runs/${state.selected}/stop`, { method: "POST" }); } catch (err) { alert(err.message); }
    refresh();
  });
  $("#new-run").addEventListener("submit", async (e) => {
    e.preventDefault();
    const f = e.target, status = $("#new-status"), button = $("button", f);
    button.disabled = true; status.className = "note"; status.textContent = "Starting…";
    try {
      await api("/api/runs", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({
        name: f.name.value, robot: f.robot.value, task: f.task.value, iterations: +f.iterations.value,
        worlds: +f.worlds.value, resume: f.resume.value || null }) });
      status.textContent = "Started. It appears in the list once the trainer is up.";
      const name = f.name.value;
      for (let i = 0; i < 15; i++) {
        await new Promise((r) => setTimeout(r, 1000));
        if ((await api("/api/runs")).some((r) => r.name === name)) { await select(name); break; }
      }
    } catch (err) { status.className = "note bad"; status.textContent = err.message; }
    button.disabled = false;
  });
  addEventListener("resize", () => { for (const c of document.querySelectorAll("figure canvas")) if (charts.has(c)) drawChart(c); });

  await refresh();
  setInterval(() => { if (!document.hidden) refresh(); }, POLL_MS);
  document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
}

init();
