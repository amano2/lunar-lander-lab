(() => {
  const $ = (id) => document.getElementById(id);

  const canvas = $("gameCanvas");
  const ctx = canvas.getContext("2d");
  const hCanvas = $("horizonCanvas");
  const hCtx = hCanvas.getContext("2d");
  const cCanvas = $("curveCanvas");
  const cCtx = cCanvas.getContext("2d");

  const stars = Array.from({ length: 90 }, () => ({
    x: Math.random(),
    y: Math.random() * 0.78,
    r: Math.random() * 1.6 + 0.4,
    a: Math.random() * 0.6 + 0.3,
  }));

  let ws = null;
  let terrain = null;
  let currentMode = "manual";
  let lastLaunchVariant = "R0";
  let pausedFlag = false;
  let leftState = null;
  let rightState = null;
  let particles = [];
  let countdownTimer = null;
  let manualAction = 0;
  let keysDown = new Set();
  let leaderboardSubmitted = false;
  let runsCache = [];

  function syncManualAction() {
    let act = 0;
    if (keysDown.has("ArrowUp") || keysDown.has("KeyW")) act = 2;
    else if (keysDown.has("ArrowLeft") || keysDown.has("KeyA")) act = 1;
    else if (keysDown.has("ArrowRight") || keysDown.has("KeyD")) act = 3;

    $("btnMain").classList.toggle("active", act === 2);
    $("btnLeft").classList.toggle("active", act === 1);
    $("btnRight").classList.toggle("active", act === 3);

    if (act !== manualAction) {
      manualAction = act;
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ cmd: "action", action: act }));
      }
      if (currentMode === "manual" || currentMode === "race") {
        window.rocketAudio.setThrust(act);
      }
    }
  }

  function connectWS() {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/ws/play`);
    ws.onmessage = (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.type === "error") {
        alert(msg.message);
        return;
      }
      if (msg.type === "init") {
        terrain = msg.terrain;
        leftState = msg.left;
        rightState = msg.right;
        particles = [];
        leaderboardSubmitted = false;
        $("outcomeOverlay").classList.add("hidden");
        updateHUD();
        renderFrame();
      } else if (msg.type === "tick") {
        leftState = msg.left;
        rightState = msg.right;
        spawnParticles(leftState, 0);
        if (rightState) spawnParticles(rightState, 1);
        if (currentMode === "ai" && leftState) window.rocketAudio.setThrust(leftState.action);
        updateHUD();
        renderFrame();
        checkMissionEnd();
      }
    };
    ws.onclose = () => setTimeout(connectWS, 1500);
  }

  function customRewardParams() {
    return {
      time_fee: parseFloat($("slTimeFee").value),
      bonus: parseFloat($("slHoverBonus").value),
      upright_angle: 0.2,
      slow_speed: 0.2,
      w_d: parseFloat($("slWd").value),
      w_v: parseFloat($("slWv").value),
      w_a: parseFloat($("slWa").value),
      w_l: parseFloat($("slWl").value),
      gamma: 0.99,
      step_fee: 0.0,
    };
  }

  function startCountdownAndLaunch(forceVariant = null) {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    if (countdownTimer) clearInterval(countdownTimer);

    currentMode = $("modeSelect").value;
    const runId = $("runSelect").value || "R3_s1";
    const variant = forceVariant || (currentMode === "manual" ? "R0" : runId.split("_")[0]);
    lastLaunchVariant = variant;
    pausedFlag = false;
    const mission = $("missionSelect").value || "calm_moon";
    const seed = parseInt($("seedInput").value || "0", 10);
    const speed = parseFloat($("speedSelect").value || "1");

    $("raceCard").style.display = currentMode === "race" ? "block" : "none";
    $("outcomeOverlay").classList.add("hidden");

    // Initialize paused rocket on launchpad / entry point
    ws.send(JSON.stringify({
      cmd: "start",
      mode: currentMode,
      run_id: runId,
      variant,
      mission,
      seed,
      speed,
      paused: true,
      custom_reward: variant === "CUSTOM" ? customRewardParams() : null,
    }));

    const steps = ["T-3", "T-2", "T-1", "IGNITION!"];
    let idx = 0;
    $("countdownOverlay").classList.remove("hidden");
    $("countdownNum").textContent = steps[0];
    window.rocketAudio.beep(520, 0.08);

    countdownTimer = setInterval(() => {
      idx += 1;
      if (idx < steps.length) {
        $("countdownNum").textContent = steps[idx];
        window.rocketAudio.beep(idx === 3 ? 880 : 520, idx === 3 ? 0.18 : 0.08);
      } else {
        clearInterval(countdownTimer);
        countdownTimer = null;
        $("countdownOverlay").classList.add("hidden");
        ws.send(JSON.stringify({ cmd: "resume" }));
      }
    }, 450);
  }

  function spawnParticles(st, lane) {
    if (!st || st.done || !terrain) return;
    const act = st.action;
    if (act === 0) return;
    const count = act === 2 ? 4 : 2;
    for (let i = 0; i < count; i++) {
      const spread = (Math.random() - 0.5) * 0.28;
      const a = st.angle;
      let dx = Math.sin(a) * 0.08 + spread * 0.05;
      let dy = -Math.cos(a) * 0.12;
      if (act === 1) { dx = -0.14; dy = spread * 0.05; }
      if (act === 3) { dx = 0.14; dy = spread * 0.05; }
      particles.push({
        lane,
        wx: st.world_x,
        wy: st.world_y - (act === 2 ? 0.45 : 0.0),
        vx: dx,
        vy: dy,
        life: 1.0,
        color: act === 2 ? "#f59e0b" : "#38bdf8",
      });
    }
    if (particles.length > 260) particles = particles.slice(-260);
  }

  function drawScene(st, xOffset, width, height, label) {
    if (!terrain || !st) return;
    const sx = width / terrain.world_width;
    const sy = height / terrain.world_height;
    const toPx = (wx, wy) => [xOffset + wx * sx, height - wy * sy];

    ctx.save();
    ctx.beginPath();
    ctx.rect(xOffset, 0, width, height);
    ctx.clip();

    // Stars
    for (const s of stars) {
      ctx.fillStyle = `rgba(226, 232, 240, ${s.a})`;
      ctx.beginPath();
      ctx.arc(xOffset + s.x * width, s.y * height, s.r, 0, Math.PI * 2);
      ctx.fill();
    }

    // Terrain polygon
    const pts = terrain.terrain;
    if (pts.length > 1) {
      ctx.beginPath();
      const [x0, y0] = toPx(pts[0][0], pts[0][1]);
      ctx.moveTo(x0, y0);
      for (let i = 1; i < pts.length; i++) {
        const [px, py] = toPx(pts[i][0], pts[i][1]);
        ctx.lineTo(px, py);
      }
      ctx.lineTo(xOffset + width, height);
      ctx.lineTo(xOffset, height);
      ctx.closePath();
      ctx.fillStyle = "#162036";
      ctx.fill();
      ctx.strokeStyle = "#475569";
      ctx.lineWidth = 2;
      ctx.stroke();
    }

    // Helipad beacons
    const [hx1, hy] = toPx(terrain.helipad_x1, terrain.helipad_y);
    const [hx2] = toPx(terrain.helipad_x2, terrain.helipad_y);
    ctx.strokeStyle = "#10b981";
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(hx1, hy);
    ctx.lineTo(hx2, hy);
    ctx.stroke();
    for (const bx of [hx1, hx2]) {
      ctx.fillStyle = "#f59e0b";
      ctx.fillRect(bx - 2, hy - 22, 4, 22);
      ctx.beginPath();
      ctx.arc(bx, hy - 24, 5, 0, Math.PI * 2);
      ctx.fillStyle = "#10b981";
      ctx.fill();
    }

    // Particles
    const laneId = label === "AI AUTOPILOT" ? 1 : 0;
    for (const p of particles) {
      if (p.lane !== laneId) continue;
      p.wx += p.vx;
      p.wy += p.vy;
      p.life -= 0.06;
      if (p.life <= 0) continue;
      const [px, py] = toPx(p.wx, p.wy);
      ctx.fillStyle = p.color;
      ctx.globalAlpha = Math.max(0, p.life);
      ctx.beginPath();
      ctx.arc(px, py, 3.2 * p.life, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1.0;

    // Rocket Lander
    const [rx, ry] = toPx(st.world_x, st.world_y);
    ctx.save();
    ctx.translate(rx, ry);
    ctx.rotate(-st.angle);

    // Thruster flame cones (main + left/right RCS)
    if (!st.done && st.action === 2) {
      ctx.fillStyle = "#f59e0b";
      ctx.beginPath();
      ctx.moveTo(-7, 14);
      ctx.lineTo(7, 14);
      ctx.lineTo(0, 32 + Math.random() * 10);
      ctx.closePath();
      ctx.fill();
    } else if (!st.done && st.action === 1) {
      ctx.fillStyle = "#38bdf8";
      ctx.beginPath();
      ctx.moveTo(-12, -8);
      ctx.lineTo(-12, 0);
      ctx.lineTo(-24 - Math.random() * 6, -4);
      ctx.closePath();
      ctx.fill();
    } else if (!st.done && st.action === 3) {
      ctx.fillStyle = "#38bdf8";
      ctx.beginPath();
      ctx.moveTo(12, -8);
      ctx.lineTo(12, 0);
      ctx.lineTo(24 + Math.random() * 6, -4);
      ctx.closePath();
      ctx.fill();
    }
    // Legs
    ctx.strokeStyle = "#94a3b8";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(-9, 8); ctx.lineTo(-17, 20);
    ctx.moveTo(9, 8); ctx.lineTo(17, 20);
    ctx.stroke();

    // Body hull
    ctx.fillStyle = st.outcome === "crashed" ? "#ef4444" : "#e2e8f0";
    ctx.strokeStyle = "#22d3ee";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(0, -18);
    ctx.lineTo(12, -4);
    ctx.lineTo(10, 12);
    ctx.lineTo(-10, 12);
    ctx.lineTo(-12, -4);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    // Viewport window
    ctx.fillStyle = "#0ea5e9";
    ctx.beginPath();
    ctx.arc(0, -4, 4.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    // Lane Label
    ctx.fillStyle = "rgba(7, 11, 20, 0.72)";
    ctx.fillRect(xOffset + 10, 10, 185, 26);
    ctx.fillStyle = "#22d3ee";
    ctx.font = "bold 12px monospace";
    ctx.fillText(`${label} | ${st.outcome.toUpperCase()}`, xOffset + 18, 27);
    ctx.restore();
  }

  function renderFrame() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!leftState) return;
    if (currentMode === "race" && rightState) {
      const half = canvas.width / 2;
      drawScene(leftState, 0, half, canvas.height, "HUMAN PILOT");
      drawScene(rightState, half, half, canvas.height, "AI AUTOPILOT");
      ctx.strokeStyle = "#22d3ee";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(half, 0); ctx.lineTo(half, canvas.height); ctx.stroke();
    } else {
      const lbl = currentMode === "ai" ? ($("runSelect").value || "AI") : "HUMAN PILOT";
      drawScene(leftState, 0, canvas.width, canvas.height, lbl);
    }
  }

  function drawHorizon(angleRad) {
    const w = hCanvas.width, h = hCanvas.height, cx = w / 2, cy = h / 2;
    hCtx.clearRect(0, 0, w, h);
    hCtx.save();
    hCtx.beginPath();
    hCtx.arc(cx, cy, 48, 0, Math.PI * 2);
    hCtx.clip();

    hCtx.translate(cx, cy);
    hCtx.rotate(-angleRad);
    hCtx.fillStyle = "#0c2240";
    hCtx.fillRect(-60, -60, 120, 60);
    hCtx.fillStyle = "#261b12";
    hCtx.fillRect(-60, 0, 120, 60);
    hCtx.strokeStyle = "#22d3ee";
    hCtx.lineWidth = 2;
    hCtx.beginPath();
    hCtx.moveTo(-50, 0); hCtx.lineTo(50, 0); hCtx.stroke();
    hCtx.restore();

    hCtx.strokeStyle = "#1e2d4a";
    hCtx.lineWidth = 2;
    hCtx.beginPath();
    hCtx.arc(cx, cy, 48, 0, Math.PI * 2);
    hCtx.stroke();
  }

  function updateHUD() {
    if (!leftState) return;
    const o = leftState.obs;
    $("telAlt").textContent = o[1].toFixed(2);
    $("telVx").textContent = o[2].toFixed(2);
    $("telVy").textContent = o[3].toFixed(2);
    $("telAngle").textContent = `${(o[4] * 180 / Math.PI).toFixed(1)}°`;
    $("telStep").textContent = `STEP ${leftState.step} / 1000`;
    $("ledLeft").classList.toggle("on", o[6] > 0.5);
    $("ledRight").classList.toggle("on", o[7] > 0.5);

    $("hudRawTotal").textContent = leftState.total_raw.toFixed(1);
    $("hudShapedTotal").textContent = leftState.total_shaped.toFixed(1);
    const rSign = leftState.raw_reward >= 0 ? "+" : "";
    const sSign = leftState.shaped_bonus >= 0 ? "+" : "";
    $("hudFrameDelta").textContent = `${rSign}${leftState.raw_reward.toFixed(2)} / ${sSign}${leftState.shaped_bonus.toFixed(2)}`;

    drawHorizon(o[4]);

    const diagSrc = currentMode === "race" && rightState ? rightState : leftState;
    if (diagSrc.probs) {
      for (let i = 0; i < 4; i++) {
        const pct = Math.round(diagSrc.probs[i] * 100);
        $(`prob${i}`).style.width = `${pct}%`;
        $(`probTxt${i}`).textContent = `${pct}%`;
      }
      $("valEstimate").textContent = `V(s): ${diagSrc.value.toFixed(1)}`;
    } else {
      $("valEstimate").textContent = "V(s): MANUAL";
    }

    if (currentMode === "race" && rightState) {
      $("raceLeft").textContent = `${leftState.outcome.toUpperCase()} | ${leftState.total_raw.toFixed(1)}`;
      $("raceRight").textContent = `${rightState.outcome.toUpperCase()} | ${rightState.total_raw.toFixed(1)}`;
    }
  }

  async function checkMissionEnd() {
    if (!leftState || !leftState.done) return;
    if (currentMode === "race" && rightState && !rightState.done) return;
    if (!$("outcomeOverlay").classList.contains("hidden")) return;

    window.rocketAudio.playOutcome(leftState.outcome);
    const titleMap = {
      landed: "TOUCHDOWN!",
      crashed: "CRASHED!",
      timeout: "HOVER TIMEOUT (1000 STEPS)",
    };
    $("outcomeTitle").textContent = titleMap[leftState.outcome] || "MISSION COMPLETE";
    $("outcomeStats").textContent =
      `Raw Score: ${leftState.total_raw.toFixed(1)} | Shaped Bonus: ${leftState.total_shaped.toFixed(1)} | Steps: ${leftState.step}`;
    if (currentMode === "race" && rightState) {
      const winner = leftState.total_raw >= rightState.total_raw ? "YOU WIN!" : "AI WINS!";
      $("outcomeTitle").textContent = winner;
      $("outcomeStats").textContent =
        `YOU: ${leftState.total_raw.toFixed(1)} (${leftState.outcome}) vs AI: ${rightState.total_raw.toFixed(1)} (${rightState.outcome})`;
    }
    $("outcomeOverlay").classList.remove("hidden");

    if (!leaderboardSubmitted) {
      leaderboardSubmitted = true;
      const mission = $("missionSelect").value || "calm_moon";
      const seed = parseInt($("seedInput").value || "0", 10);
      const runId = $("runSelect").value || "R3_s1";
      await fetch("/api/leaderboard", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          pilot_name: currentMode === "ai" ? runId : ($("pilotName").value || "COMMANDER"),
          mode: currentMode,
          variant_id:
            lastLaunchVariant === "CUSTOM"
              ? "CUSTOM"
              : (currentMode === "ai" ? runId.split("_")[0] : "HUMAN"),
          mission,
          seed,
          score: leftState.total_raw,
          steps: leftState.step,
          outcome: leftState.outcome,
        }),
      });
      loadLeaderboard();
    }
  }

  async function loadConfigAndRuns() {
    const cfgRes = await fetch("/api/config").then((r) => r.json());
    const mSel = $("missionSelect");
    mSel.innerHTML = "";
    for (const [mid, m] of Object.entries(cfgRes.mission_profiles || {})) {
      const opt = document.createElement("option");
      opt.value = mid;
      opt.textContent = m.name;
      mSel.appendChild(opt);
    }

    const runsRes = await fetch("/api/runs").then((r) => r.json());
    runsCache = runsRes.runs || [];
    const rSel = $("runSelect");
    rSel.innerHTML = "";
    for (const r of runsCache) {
      if (!r.has_model) continue;
      const opt = document.createElement("option");
      opt.value = r.id;
      const tag = r.solved ? "SOLVED" : (r.hover_rate >= 0.5 ? "HACK" : "FAIL");
      const score = r.mean_score != null ? r.mean_score.toFixed(1) : "n/a";
      opt.textContent = `${r.id} (${score} | ${tag})`;
      if (r.id === "R3_s1") opt.selected = true;
      rSel.appendChild(opt);
    }

    renderAnalytics(runsRes);
  }

  function renderAnalytics(runsRes) {
    const vWrap = $("variantCards");
    vWrap.innerHTML = "";
    for (const [vid, st] of Object.entries(runsRes.variant_stats || {})) {
      const c = document.createElement("div");
      c.className = "v-card";
      c.innerHTML = `
        <h4>${vid} (${st.count} seeds)</h4>
        <div>Eval Mean: <strong>${st.score_ci.mean.toFixed(1)}</strong> (95% CI: ${st.score_ci.ci_low.toFixed(1)}..${st.score_ci.ci_high.toFixed(1)})</div>
        <div>Landing: <strong>${st.landing_ci.mean.toFixed(1)}%</strong> | Hover: <strong>${st.hover_ci.mean.toFixed(1)}%</strong></div>
      `;
      vWrap.appendChild(c);
    }

    const tbody = $("runsBody");
    tbody.innerHTML = "";
    for (const r of runsRes.runs || []) {
      const tr = document.createElement("tr");
      const sc = r.mean_score != null ? r.mean_score.toFixed(1) : "--";
      const lr = r.landing_rate != null ? `${(r.landing_rate * 100).toFixed(0)}%` : "--";
      const hr = r.hover_rate != null ? `${(r.hover_rate * 100).toFixed(0)}%` : "--";
      tr.innerHTML = `
        <td>${r.id}</td><td>${sc}</td><td>${lr}</td><td>${hr}</td>
        <td>${r.has_onnx ? "✅" : "—"}</td>
        <td><button class="btn-ghost" data-export="${r.id}">${r.has_onnx ? "Re-export" : "Export ONNX"}</button></td>
      `;
      tbody.appendChild(tr);
    }
    tbody.querySelectorAll("button[data-export]").forEach((btn) => {
      btn.onclick = async () => {
        btn.textContent = "...";
        await fetch(`/api/export/${btn.dataset.export}`, { method: "POST" });
        loadConfigAndRuns();
      };
    });
    drawCurveChart();
  }

  async function drawCurveChart() {
    const ids = ["R0_s0", "R1_s0", "R2_s0", "R3_s1"].filter((id) =>
      runsCache.some((r) => r.id === id)
    );
    const colors = { R0_s0: "#38bdf8", R1_s0: "#f59e0b", R2_s0: "#ef4444", R3_s1: "#10b981" };
    cCtx.clearRect(0, 0, cCanvas.width, cCanvas.height);
    const datasets = await Promise.all(
      ids.map((id) => fetch(`/api/runs/${id}/metrics`).then((r) => r.json()))
    );
    const allY = datasets.flatMap((d) => (d.points || []).map((p) => p.ep_rew_mean));
    if (!allY.length) return;
    const minY = Math.min(-300, ...allY), maxY = Math.max(300, ...allY);
    const maxX = Math.max(100000, ...datasets.flatMap((d) => (d.points || []).map((p) => p.timesteps)));

    datasets.forEach((d) => {
      const pts = d.points || [];
      if (!pts.length) return;
      cCtx.strokeStyle = colors[d.run_id] || "#e2e8f0";
      cCtx.lineWidth = 2;
      cCtx.beginPath();
      pts.forEach((p, idx) => {
        const x = (p.timesteps / maxX) * (cCanvas.width - 30) + 15;
        const y = cCanvas.height - ((p.ep_rew_mean - minY) / (maxY - minY)) * (cCanvas.height - 30) - 15;
        if (idx === 0) cCtx.moveTo(x, y); else cCtx.lineTo(x, y);
      });
      cCtx.stroke();
    });
  }

  async function loadLeaderboard() {
    const res = await fetch("/api/leaderboard").then((r) => r.json());
    const tbody = $("leaderboardBody");
    tbody.innerHTML = "";
    (res.entries || []).forEach((e, i) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${i + 1}</td><td>${e.pilot_name}</td><td>${e.mode}</td>
        <td>${e.variant_id || "—"}</td><td>${e.mission}</td><td>${e.seed}</td>
        <td><strong>${e.score.toFixed(1)}</strong></td><td>${e.steps}</td><td>${e.outcome}</td>
      `;
      tbody.appendChild(tr);
    });
  }

  async function pollJobs() {
    const res = await fetch("/api/jobs").then((r) => r.json());
    const box = $("jobsList");
    box.innerHTML = (res.jobs || [])
      .map((j) => `<div>[${j.status.toUpperCase()}] ${j.run_id} (${j.steps} steps, ${j.mission})</div>`)
      .join("");
    if ((res.jobs || []).some((j) => j.status === "running")) {
      setTimeout(pollJobs, 3000);
    } else if ((res.jobs || []).length) {
      loadConfigAndRuns();
    }
  }

  // Event bindings
  window.addEventListener("keydown", (e) => {
    const tag = document.activeElement ? document.activeElement.tagName : "";
    if (["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Space"].includes(e.code)) {
      if (tag !== "INPUT" && tag !== "SELECT") e.preventDefault();
    }
    if (e.code === "Space" && !e.repeat && tag !== "INPUT") {
      $("pauseBtn").click();
      return;
    }
    keysDown.add(e.code);
    syncManualAction();
  });
  window.addEventListener("keyup", (e) => {
    keysDown.delete(e.code);
    syncManualAction();
  });

  const bindCockpit = (id, code) => {
    const el = $(id);
    const down = () => { keysDown.add(code); syncManualAction(); };
    const up = () => { keysDown.delete(code); syncManualAction(); };
    el.addEventListener("mousedown", down);
    el.addEventListener("mouseup", up);
    el.addEventListener("mouseleave", up);
    el.addEventListener("touchstart", (e) => { e.preventDefault(); down(); });
    el.addEventListener("touchend", up);
  };
  bindCockpit("btnLeft", "ArrowLeft");
  bindCockpit("btnMain", "ArrowUp");
  bindCockpit("btnRight", "ArrowRight");

  $("launchBtn").onclick = () => startCountdownAndLaunch();
  $("relaunchBtn").onclick = () => startCountdownAndLaunch();
  $("randSeedBtn").onclick = () => { $("seedInput").value = Math.floor(Math.random() * 1000); };
  $("speedSelect").onchange = () => {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ cmd: "speed", speed: parseFloat($("speedSelect").value) }));
    }
  };
  $("pauseBtn").onclick = () => {
    pausedFlag = !pausedFlag;
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ cmd: pausedFlag ? "pause" : "resume" }));
    }
  };
  let muted = false;
  $("muteBtn").onclick = () => {
    muted = !muted;
    window.rocketAudio.setMuted(muted);
    $("muteBtn").textContent = muted ? "🔇" : "🔊";
  };

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
    };
  });

  [
    ["slTimeFee", "lblTimeFee", 2],
    ["slHoverBonus", "lblHoverBonus", 2],
    ["slWd", "lblWd", 1],
    ["slWv", "lblWv", 1],
    ["slWa", "lblWa", 1],
    ["slWl", "lblWl", 1],
  ].forEach(([sl, lbl, d]) => {
    $(sl).oninput = () => { $(lbl).textContent = parseFloat($(sl).value).toFixed(d); };
  });

  $("applyCustomBtn").onclick = () => startCountdownAndLaunch("CUSTOM");
  $("trainCustomBtn").onclick = async () => {
    await fetch("/api/train", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        variant: "CUSTOM",
        seed: parseInt($("seedInput").value || "0", 10),
        steps: parseInt($("trainSteps").value || "25000", 10),
        mission: $("missionSelect").value || "calm_moon",
        custom_params: customRewardParams(),
      }),
    });
    pollJobs();
  };

  connectWS();
  loadConfigAndRuns();
  loadLeaderboard();
})();
