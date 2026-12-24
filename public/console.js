(function () {
  "use strict";

  // All server text goes in through textContent; no markup is ever built from strings.
  var $ = function (id) { return document.getElementById(id); };
  var reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var state = { result: null, progress: 1, raf: 0, running: false };
  var STAGES = [
    ["endpoint", "End-of-turn wait"], ["stt", "Speech to text"], ["llm_first_token", "Model first token"],
    ["llm_first_sentence", "First sentence"], ["tts_first_audio", "Text to speech"], ["playout", "Playout"], ["total", "Total"]
  ];
  var COST_LABELS = { stt: "Speech to text", llm: "Language model", tts: "Text to speech", telephony: "Telephony" };

  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }
  function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }
  function num(v, fallback) { v = Number(v); return isFinite(v) ? v : (fallback || 0); }
  function fmtMs(v) { v = num(v); return v >= 100 ? v.toFixed(0) + " ms" : v.toFixed(1) + " ms"; }
  function fmtSec(ms) { return (num(ms) / 1000).toFixed(2) + " s"; }
  function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }

  // ---- theme ---------------------------------------------------------------
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    $("theme-label").textContent = theme === "dark" ? "Dark" : "Light";
    $("theme-toggle").setAttribute("aria-pressed", theme === "light" ? "true" : "false");
    try { window.localStorage.setItem("console-theme", theme); } catch (e) { /* storage may be blocked */ }
    drawScope();
  }
  $("theme-toggle").addEventListener("click", function () {
    applyTheme(document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark");
  });
  $("theme-label").textContent = document.documentElement.getAttribute("data-theme") === "light" ? "Light" : "Dark";
  $("theme-toggle").setAttribute("aria-pressed", document.documentElement.getAttribute("data-theme") === "light" ? "true" : "false");

  // ---- controls ------------------------------------------------------------
  var noise = $("noise");
  function showNoise() { $("noise-out").textContent = noise.value + " dBFS"; }
  noise.addEventListener("input", showNoise);
  showNoise();

  function setError(message) {
    var box = $("error");
    if (message) { box.textContent = message; box.hidden = false; } else { box.textContent = ""; box.hidden = true; }
  }

  function loadScenarios() {
    return fetch("/api/scenarios", { headers: { Accept: "application/json" } })
      .then(function (r) { if (!r.ok) throw new Error("status " + r.status); return r.json(); })
      .then(function (data) {
        var list = $("scenario-list");
        clear(list);
        (data.scenarios || []).forEach(function (s, i) {
          var wrap = el("div", "scn");
          var input = el("input");
          input.type = "radio"; input.name = "scenario"; input.value = String(s.id); input.id = "scn-" + i;
          if (i === 0) input.checked = true;
          var label = el("label");
          label.htmlFor = input.id;
          label.appendChild(el("span", "t", s.title));
          label.appendChild(el("span", "s", s.summary));
          wrap.appendChild(input); wrap.appendChild(label);
          list.appendChild(wrap);
        });
        if (data.notice) $("notice-text").textContent = String(data.notice);
        if (data.noise_db) {
          noise.min = String(num(data.noise_db.min, -80)); noise.max = String(num(data.noise_db.max, -12));
          showNoise();
        }
        if (!(data.scenarios || []).length) {
          list.appendChild(el("p", "muted", "No scenarios are available."));
          setError("The service returned no scenarios, so there is nothing to run.");
        }
        $("run").disabled = !(data.scenarios || []).length;
      })
      .catch(function () {
        clear($("scenario-list"));
        $("scenario-list").appendChild(el("p", "muted", "Could not load the scenarios."));
        setError("Could not reach the service. Reload the page to try again.");
      });
  }

  function selected(name) {
    var node = document.querySelector('input[name="' + name + '"]:checked');
    return node ? node.value : null;
  }

  $("controls").addEventListener("submit", function (ev) {
    ev.preventDefault();
    if (state.running) return;
    var scenario = selected("scenario");
    if (!scenario) return;
    run({ scenario: scenario, noise_db: Number(noise.value), detector: selected("detector") || "adaptive" });
  });
  $("replay").addEventListener("click", function () { if (state.result) play(); });

  function setRunning(on) {
    state.running = on;
    $("run").disabled = on;
    $("run").classList.toggle("busy", on);
    $("run-label").textContent = on ? "Running\u2026" : "Run call";
    $("display").setAttribute("aria-busy", on ? "true" : "false");
    $("status").textContent = on ? "Running the call through the pipeline\u2026" : $("status").textContent;
  }

  function run(body) {
    setError("");
    setRunning(true);
    var ctl = typeof AbortController === "function" ? new AbortController() : null;
    var timer = setTimeout(function () { if (ctl) ctl.abort(); }, 30000);
    fetch("/api/simulate", {
      method: "POST", headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify(body), signal: ctl ? ctl.signal : undefined
    })
      .then(function (r) {
        return r.json().catch(function () { return {}; }).then(function (data) { return { ok: r.ok, status: r.status, data: data }; });
      })
      .then(function (res) {
        if (!res.ok) {
          var why = res.status === 429 ? "Too many runs in a short time. Wait a few seconds and try again."
            : res.status === 503 ? "The service is busy. Try again in a moment."
            : (typeof res.data.error === "string" ? res.data.error : "The request failed (status " + res.status + ").");
          throw new Error(why);
        }
        state.result = res.data;
        render(res.data);
        $("status").textContent = "Done: " + fmtSec(num(res.data.duration_ms)) + " of call, simulated in " + fmtMs(res.data.wall_ms) + ".";
      })
      .catch(function (err) {
        setError(err && err.name === "AbortError" ? "The call took too long and was stopped." : (err && err.message) || "Something went wrong.");
        $("status").textContent = "";
      })
      .then(function () { clearTimeout(timer); setRunning(false); });
  }

  // ---- rendering -------------------------------------------------------------
  function render(d) {
    renderTimeline(d);
    renderTranscript(d);
    renderLatency(d);
    renderCost(d);
    $("replay").disabled = false;
    $("scope").setAttribute("aria-label", "Line level over time for the call, in dBFS, with the detector threshold and the stretches where speech was detected.");
    var segs = (d.vad && d.vad.segments) || [];
    var s = "Noise " + num(d.settings && d.settings.noise_db) + " dBFS, " + String(d.settings && d.settings.detector) + " detector. ";
    s += segs.length ? "Speech detected in " + segs.length + (segs.length === 1 ? " stretch" : " stretches") + " over " + fmtSec(d.duration_ms) + "."
      : "No speech was detected in " + fmtSec(d.duration_ms) + ".";
    $("scope-summary").textContent = s;
    play();
  }

  function renderTimeline(d) {
    var dur = Math.max(1, num(d.duration_ms, 1));
    var pct = function (ms) { return Math.max(0, Math.min(100, (num(ms) / dur) * 100)); };
    var caller = $("lane-caller"), agent = $("lane-agent"), ruler = $("ruler"), events = $("events");
    clear(caller); clear(agent); clear(ruler); clear(events);
    var rows = [];
    ((d.vad && d.vad.segments) || []).forEach(function (g) {
      var seg = el("div", "seg caller");
      seg.style.left = pct(g.start_ms) + "%"; seg.style.width = Math.max(0.4, pct(g.end_ms) - pct(g.start_ms)) + "%";
      caller.appendChild(seg);
      rows.push([num(g.start_ms), "caller speech detected, " + fmtSec(num(g.end_ms) - num(g.start_ms)) + " long", 0]);
    });
    var open = {};
    (d.timeline || []).forEach(function (e) {
      var t = num(e.t_ms), id = String(e.turn_id);
      if (e.kind === "response_started") open[id] = t;
      if ((e.kind === "interrupted" || e.kind === "response_finished") && open[id] !== undefined) {
        var seg = el("div", "seg agent" + (e.kind === "interrupted" ? " cut" : ""));
        seg.style.left = pct(open[id]) + "%"; seg.style.width = Math.max(0.4, pct(t) - pct(open[id])) + "%";
        agent.appendChild(seg);
        delete open[id];
      }
      if (e.kind !== "speaking") rows.push([t, "agent " + String(e.kind).replace(/_/g, " ") + " (turn " + id + ")", 1]);
    });
    [0, 0.5, 1].forEach(function (f) { ruler.appendChild(el("span", "", (dur * f / 1000).toFixed(1) + " s")); });
    rows.sort(function (a, b) { return a[0] - b[0] || a[2] - b[2]; });
    if (!rows.length) events.appendChild(el("li", "muted", "No events: nothing was heard."));
    rows.forEach(function (r) {
      var li = el("li");
      li.appendChild(el("span", "t", fmtSec(r[0])));
      li.appendChild(el("span", "", r[1]));
      events.appendChild(li);
    });
  }

  function renderTranscript(d) {
    var ol = $("transcript");
    clear(ol);
    var turns = d.turns || [];
    if (!turns.length) ol.appendChild(el("li", "muted", "No turns."));
    turns.forEach(function (t) {
      var ok = t.as_expected === true;
      var li = el("li", "turn " + (ok ? "ok" : "off"));
      var meta = el("div", "meta");
      meta.appendChild(el("span", "", "Turn " + (num(t.index) + 1)));
      meta.appendChild(el("span", "", "outcome: " + String(t.outcome).replace(/_/g, " ")));
      meta.appendChild(el("span", "verdict " + (ok ? "ok" : "off"),
        ok ? "as scripted" : "not as scripted (expected: " + String(t.expected_outcome).replace(/_/g, " ") + ")"));
      li.appendChild(meta);
      [["Caller said", t.caller_said], ["Agent heard", t.agent_heard], ["Agent said", t.agent_said]].forEach(function (p) {
        var line = el("p", "line");
        line.appendChild(el("span", "who", p[0]));
        if (p[1]) line.appendChild(el("span", "said", p[1])); else line.appendChild(el("span", "none", "nothing"));
        li.appendChild(line);
      });
      ol.appendChild(li);
    });
  }

  function renderLatency(d) {
    var box = $("latency");
    clear(box);
    var lat = d.latency || {};
    var max = 1;
    STAGES.forEach(function (s) { if (lat[s[0]]) max = Math.max(max, num(lat[s[0]].p95_ms)); });
    STAGES.forEach(function (s) {
      var v = lat[s[0]];
      if (!v) return;
      var row = el("div", "bar-row");
      row.appendChild(el("span", "bar-name", s[1]));
      var track = el("div", "bar-track");
      var b95 = el("div", "bar p95"); b95.style.width = (num(v.p95_ms) / max * 100) + "%";
      var b50 = el("div", "bar p50"); b50.style.width = (num(v.p50_ms) / max * 100) + "%";
      track.appendChild(b95); track.appendChild(b50);
      row.appendChild(track);
      row.appendChild(el("span", "bar-num", "p50 " + fmtMs(v.p50_ms) + " \u00b7 p95 " + fmtMs(v.p95_ms) + " \u00b7 " + num(v.turns) + (num(v.turns) === 1 ? " turn" : " turns")));
      box.appendChild(row);
    });
    $("latency-note").textContent = (d.latency_note ? String(d.latency_note) + " " : "") +
      "The end-of-turn wait is the pipeline's real silence timer; the fake providers answer in about a millisecond, so the other bars are tiny by design.";
  }

  function renderCost(d) {
    var cost = d.cost || {};
    $("cost-value").textContent = cost.per_minute === null || cost.per_minute === undefined ? "n/a" : "$" + num(cost.per_minute).toFixed(4);
    var split = $("cost-split"), legend = $("cost-legend");
    clear(split); clear(legend);
    var by = cost.by_stage || {}, total = 0, keys = Object.keys(COST_LABELS);
    keys.forEach(function (k) { total += num(by[k]); });
    keys.forEach(function (k, i) {
      var part = el("span", "c" + i); part.style.width = (total > 0 ? num(by[k]) / total * 100 : 0) + "%";
      split.appendChild(part);
      var li = el("li");
      li.appendChild(el("span", "sw c" + i));
      li.appendChild(el("span", "", COST_LABELS[k]));
      li.appendChild(el("span", "v", "$" + num(by[k]).toFixed(5) + " (" + (total > 0 ? (num(by[k]) / total * 100).toFixed(0) : "0") + "%)"));
      legend.appendChild(li);
    });
  }

  // ---- scope canvas ----------------------------------------------------------
  var DB_TOP = -6, DB_BOTTOM = -90;
  function drawScope() {
    var canvas = $("scope"), ctx = canvas.getContext("2d");
    var cssW = Math.max(240, canvas.clientWidth || 640), cssH = Math.round(cssW < 520 ? cssW * 0.62 : cssW * 0.29);
    var dpr = Math.min(3, window.devicePixelRatio || 1);
    if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
      canvas.width = Math.round(cssW * dpr); canvas.height = Math.round(cssH * dpr);
      canvas.style.aspectRatio = cssW + " / " + cssH;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    var w = cssW, h = cssH, padL = 52, padR = 10, padT = 10, padB = 24;
    var pw = w - padL - padR, ph = h - padT - padB;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = css("--bg"); ctx.fillRect(0, 0, w, h);
    var yOf = function (db) { return padT + (DB_TOP - Math.max(DB_BOTTOM, Math.min(DB_TOP, db))) / (DB_TOP - DB_BOTTOM) * ph; };
    ctx.font = (cssW < 520 ? "11px " : "12px ") + css("--mono"); ctx.textBaseline = "middle";
    ctx.strokeStyle = css("--grid"); ctx.fillStyle = css("--muted"); ctx.lineWidth = 1;
    [-10, -30, -50, -70, -90].forEach(function (db) {
      var y = Math.round(yOf(db)) + 0.5;
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
      ctx.textAlign = "right"; ctx.fillText(db + " dB", padL - 6, y);
    });
    var d = state.result;
    if (!d || !d.waveform || !d.waveform.level_db || !d.waveform.level_db.length) {
      ctx.fillStyle = css("--muted"); ctx.textAlign = "center";
      ctx.fillText("no call yet", padL + pw / 2, padT + ph / 2);
      return;
    }
    var frame = Math.max(1, num(d.waveform.step_ms, num(d.waveform.frame_ms, 20))), dur = Math.max(1, num(d.duration_ms, 1));
    var xOf = function (ms) { return padL + Math.max(0, Math.min(1, ms / dur)) * pw; };
    var p = state.progress, cut = xOf(dur * p);
    ctx.textAlign = "center"; ctx.fillStyle = css("--muted");
    [0, 0.25, 0.5, 0.75, 1].forEach(function (f) { ctx.textAlign = f === 0 ? "left" : f === 1 ? "right" : "center"; ctx.fillText((dur * f / 1000).toFixed(1) + "s", padL + f * pw, h - 10); });

    ctx.save();
    ctx.beginPath(); ctx.rect(padL, 0, Math.max(0, cut - padL), h); ctx.clip();
    ctx.fillStyle = css("--speech");
    ((d.vad && d.vad.segments) || []).forEach(function (g) {
      var x0 = xOf(num(g.start_ms)), x1 = xOf(num(g.end_ms));
      ctx.fillRect(x0, padT, Math.max(2, x1 - x0), ph);
      ctx.fillStyle = css("--speech-edge"); ctx.fillRect(x0, padT, 2, ph); ctx.fillStyle = css("--speech");
    });
    var trace = function (arr, color, width, glow, step) {
      step = step || frame;
      ctx.beginPath();
      arr.forEach(function (db, i) { var x = xOf(i * step), y = yOf(num(db, DB_BOTTOM)); if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y); });
      ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineJoin = "round";
      ctx.shadowColor = glow ? color : "transparent"; ctx.shadowBlur = glow ? 6 : 0;
      ctx.stroke(); ctx.shadowBlur = 0;
    };
    if (d.vad && d.vad.threshold_db && d.vad.threshold_db.length) {
      ctx.setLineDash([6, 4]); trace(d.vad.threshold_db, css("--threshold"), 2, false, Math.max(1, num(d.vad.step_ms, frame))); ctx.setLineDash([]);
    }
    trace(d.waveform.level_db, css("--level"), 2, css("--glow") !== "none");
    ctx.restore();
    if (p < 1) { ctx.fillStyle = css("--text"); ctx.fillRect(Math.round(cut), padT, 2, ph); }
  }

  function play() {
    cancelAnimationFrame(state.raf);
    if (reduceMotion || !state.result) { state.progress = 1; drawScope(); return; }
    var dur = Math.min(8000, Math.max(1500, num(state.result.duration_ms, 3000)));
    var start = performance.now();
    state.progress = 0;
    (function tick(now) {
      state.progress = Math.min(1, (now - start) / dur);
      drawScope();
      if (state.progress < 1) state.raf = requestAnimationFrame(tick);
    })(start);
  }

  window.addEventListener("resize", drawScope);
  drawScope();
  loadScenarios();
})();
