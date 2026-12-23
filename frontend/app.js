/**
 * ಲ್ಯಾಬ್‌ರಕ್ಷಕ್ ಎಐ — Simplified Complete Kannada Mission Control App
 * Dynamic host resolution (works on both laptop localhost:3000 & Galaxy F15 phone IP:3000)
 */

(function () {
  "use strict";

  const HOST = window.location.hostname || "localhost";
  const API_BASE = `http://${HOST}:8000`;
  const POLL_MS = 1000;

  let latestState = null;
  let lastPersonCount = null;
  let studentFlashTimer = null;
  let toastTimer = null;
  let knVoice = null;

  const el = {
    body: document.body,
    topSafetyDot: document.getElementById("top-safety-dot"),
    topSafetyText: document.getElementById("top-safety-text"),
    pillStudents: document.getElementById("pill-students"),
    dotStudents: document.getElementById("dot-students"),
    textStudents: document.getElementById("text-students"),
    dotCam: document.getElementById("dot-cam"),
    textCam: document.getElementById("text-cam"),
    dotPi: document.getElementById("dot-pi"),
    textPi: document.getElementById("text-pi"),

    // Camera
    videoFeed: document.getElementById("video-feed"),
    videoOfflineVeil: document.getElementById("video-offline-veil"),
    offlineStreamUrl: document.getElementById("offline-stream-url"),
    btnRetryStream: document.getElementById("btn-retry-stream"),
    dotStream: document.getElementById("dot-stream"),
    textStreamTag: document.getElementById("text-stream-tag"),
    hudStatusKn: document.getElementById("hud-status-kn"),
    srcWebcam: document.getElementById("src-webcam"),
    srcBackup: document.getElementById("src-backup"),
    srcIpToggle: document.getElementById("src-ip-toggle"),
    ipPopoverForm: document.getElementById("ip-popover-form"),
    ipSourceInput: document.getElementById("ip-source-input"),

    // 4 Sensor Cards
    cardTemp: document.getElementById("card-temp"),
    dotTemp: document.getElementById("dot-temp"),
    valTemp: document.getElementById("val-temp"),
    subTemp: document.getElementById("sub-temp"),

    cardHum: document.getElementById("card-hum"),
    dotHum: document.getElementById("dot-hum"),
    valHum: document.getElementById("val-hum"),
    subHum: document.getElementById("sub-hum"),

    cardGas: document.getElementById("card-gas"),
    dotGas: document.getElementById("dot-gas"),
    valGas: document.getElementById("val-gas"),
    subGas: document.getElementById("sub-gas"),

    cardPir: document.getElementById("card-pir"),
    dotPir: document.getElementById("dot-pir"),
    valPir: document.getElementById("val-pir"),
    subPir: document.getElementById("sub-pir"),

    // Quick Controls
    controlFeedback: document.getElementById("control-feedback"),
    btnModeSuspicious: document.getElementById("btn-mode-suspicious"),
    dotModeSuspicious: document.getElementById("dot-mode-suspicious"),
    subSuspicious: document.getElementById("sub-suspicious"),
    btnAllOff: document.getElementById("btn-all-off"),
    btnRelay: document.getElementById("btn-relay"),
    dotRelay: document.getElementById("dot-relay"),
    subRelay: document.getElementById("sub-relay"),
    btnBuzzer: document.getElementById("btn-buzzer"),
    dotBuzzer: document.getElementById("dot-buzzer"),
    subBuzzer: document.getElementById("sub-buzzer"),
    btnAutoCutoff: document.getElementById("btn-auto-cutoff"),
    dotAutoCutoff: document.getElementById("dot-auto-cutoff"),
    subAutoCutoff: document.getElementById("sub-auto-cutoff"),

    // Incident Timeline Black Box
    btnOpenIncidents: document.getElementById("btn-open-incidents"),
    incidentsBadgeCount: document.getElementById("incidents-badge-count"),
    incidentBackdrop: document.getElementById("incident-backdrop"),
    btnExportIncidents: document.getElementById("btn-export-incidents"),
    btnClearIncidents: document.getElementById("btn-clear-incidents"),
    btnCloseIncidents: document.getElementById("btn-close-incidents"),
    incidentList: document.getElementById("incident-list"),

    // Kannada Voice Assistant Panel
    voiceStatusBadge: document.getElementById("voice-status-badge"),
    btnKnStart: document.getElementById("btn-kn-start"),
    btnKnListen: document.getElementById("btn-kn-listen"),
    micBtnText: document.getElementById("mic-btn-text"),
    btnKnExit: document.getElementById("btn-kn-exit"),
    micLevelFill: document.getElementById("mic-level-fill"),
    micStateText: document.getElementById("mic-state-text"),
    voiceTranscript: document.getElementById("voice-transcript"),
    voiceForm: document.getElementById("voice-form"),
    voiceInput: document.getElementById("voice-input"),

    toast: document.getElementById("toast"),
  };

  function setDotClass(dotEl, mode) {
    if (!dotEl) return;
    dotEl.classList.remove("ok", "info", "warn", "crit");
    if (mode) dotEl.classList.add(mode);
  }

  function showToast(msg) {
    el.toast.textContent = msg;
    el.toast.classList.remove("hidden");
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.toast.classList.add("hidden"), 2500);
  }

  async function fetchJson(path, options = {}, timeoutMs = 3000) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const resp = await fetch(`${API_BASE}${path}`, {
        ...options,
        signal: controller.signal,
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      return await resp.json();
    } finally {
      clearTimeout(timer);
    }
  }

  function appendBubble(role, text) {
    const div = document.createElement("div");
    div.className = `chat-bubble ${role}`;
    div.textContent = text;
    el.voiceTranscript.appendChild(div);
    while (el.voiceTranscript.children.length > 30) {
      el.voiceTranscript.removeChild(el.voiceTranscript.firstChild);
    }
    el.voiceTranscript.scrollTop = el.voiceTranscript.scrollHeight;
    return div;
  }

  // -------------------------------------------------------------------------
  // Render Live Fused Telemetry (100% Kannada)
  // -------------------------------------------------------------------------
  function renderState(data) {
    latestState = data;
    const level = Number(data.alert_level) || 0;
    el.body.setAttribute("data-alert-level", String(level));
    document.documentElement.setAttribute("data-alert-level", String(level));

    // Overall safety pill
    const safetyLabels = ["ಸುರಕ್ಷಿತವಾಗಿದೆ", "ಚಟುವಟಿಕೆ", "ಎಚ್ಚರಿಕೆ", "ಗಂಭೀರ ಅಪಾಯ"];
    const safetyDots = ["ok", "info", "warn", "crit"];
    el.topSafetyText.textContent = safetyLabels[level] || "ಸುರಕ್ಷಿತವಾಗಿದೆ";
    setDotClass(el.topSafetyDot, safetyDots[level] || "ok");

    // Kannada status line
    el.hudStatusKn.textContent = data.status_kn || "ಪ್ರಯೋಗಾಲಯ ಸುರಕ್ಷಿತವಾಗಿದೆ";

    // Student count with change flash
    const streamOk = Boolean(data.stream_ok);
    const persons = streamOk ? Number(data.person_count || 0) : 0;
    el.textStudents.textContent = String(persons);
    setDotClass(el.dotStudents, persons > 0 ? "info" : "ok");
    if (lastPersonCount !== null && persons !== lastPersonCount) {
      el.pillStudents.classList.add("flash");
      if (studentFlashTimer) clearTimeout(studentFlashTimer);
      studentFlashTimer = setTimeout(
        () => el.pillStudents.classList.remove("flash"),
        650
      );
    }
    lastPersonCount = persons;

    // Camera status
    setDotClass(el.dotCam, streamOk ? "ok" : "warn");
    el.textCam.textContent = streamOk ? "ಕ್ಯಾಮೆರಾ ಆನ್" : "ಕ್ಯಾಮೆರಾ ಆಫ್";
    setDotClass(el.dotStream, streamOk ? "ok" : "warn");

    const src = String(data.video_source || "0");
    const srcLabel =
      src === "0"
        ? "ಲ್ಯಾಪ್‌ಟಾಪ್ ಕ್ಯಾಮೆರಾ"
        : src === "demo_backup.mp4"
          ? "ಬ್ಯಾಕಪ್ ವಿಡಿಯೋ"
          : "ಫೋನ್ 5G ಕ್ಯಾಮೆರಾ";
    el.textStreamTag.textContent = streamOk
      ? `ಲೈವ್ · ${srcLabel}`
      : `ಕಾಯಲಾಗುತ್ತಿದೆ · ${srcLabel}`;

    el.srcWebcam.classList.toggle("active", src === "0");
    el.srcBackup.classList.toggle("active", src === "demo_backup.mp4");
    el.srcIpToggle.classList.toggle("active", src !== "0" && src !== "demo_backup.mp4");
    if (streamOk) el.videoOfflineVeil.classList.add("hidden");

    // Pi status
    const piOnline = Boolean(data.pi_online);
    setDotClass(el.dotPi, piOnline ? "ok" : "warn");
    el.textPi.textContent = piOnline ? "ಪೈ ಆನ್‌ಲೈನ್" : "ಪೈ ಆಫ್‌ಲೈನ್";

    // Card 1: Temperature
    const thermalAlert = Boolean(data.thermal_alert);
    if (data.temp_c !== null && data.temp_c !== undefined) {
      el.valTemp.textContent = `${Number(data.temp_c).toFixed(1)} °C`;
      el.subTemp.textContent = thermalAlert ? "ಹೆಚ್ಚಿನ ತಾಪಮಾನ!" : "ಸಾಮಾನ್ಯ";
      setDotClass(el.dotTemp, thermalAlert ? "crit" : "ok");
    } else {
      el.valTemp.textContent = "-- °C";
      el.subTemp.textContent = "ಮಾಹಿತಿ ಲಭ್ಯವಿಲ್ಲ";
      setDotClass(el.dotTemp, "");
    }
    el.cardTemp.classList.toggle("alert", thermalAlert);

    // Card 2: Humidity
    if (data.humidity !== null && data.humidity !== undefined) {
      el.valHum.textContent = `${Math.round(Number(data.humidity))} %`;
      el.subHum.textContent = "ಸಾಮಾನ್ಯ";
      setDotClass(el.dotHum, "ok");
    } else {
      el.valHum.textContent = "-- %";
      el.subHum.textContent = "ಮಾಹಿತಿ ಲಭ್ಯವಿಲ್ಲ";
      setDotClass(el.dotHum, "");
    }

    // Card 3: Gas / Smoke
    const gasAlert = Boolean(data.gas_alert);
    el.valGas.textContent = !piOnline
      ? "ಆಫ್‌ಲೈನ್"
      : gasAlert
        ? "ಸೋರಿಕೆ ಎಚ್ಚರಿಕೆ!"
        : "ಸುರಕ್ಷಿತ";
    el.subGas.textContent =
      data.gas_raw !== null && data.gas_raw !== undefined ? String(data.gas_raw) : "--";
    setDotClass(el.dotGas, !piOnline ? "" : gasAlert ? "crit" : "ok");
    el.cardGas.classList.toggle("alert", gasAlert);

    // Card 4: PIR Motion
    const pir = Boolean(data.pir);
    el.valPir.textContent = pir ? "ಚಲನೆ ಇದೆ" : "ಶಾಂತವಾಗಿದೆ";
    el.subPir.textContent = piOnline ? "ಸೆನ್ಸಾರ್ ಸಕ್ರಿಯ" : "ಪೈ ಆಫ್‌ಲೈನ್";
    setDotClass(el.dotPir, pir ? "info" : piOnline ? "ok" : "");

    // Quick Controls state
    const suspMode = Boolean(data.suspicious_mode);
    el.btnModeSuspicious.classList.toggle("active", suspMode);
    el.btnModeSuspicious.setAttribute("aria-pressed", String(suspMode));
    setDotClass(
      el.dotModeSuspicious,
      streamOk && data.suspicious_detected ? "warn" : suspMode ? "ok" : ""
    );
    el.subSuspicious.textContent = suspMode ? "ಆನ್ ಆಗಿದೆ" : "ಆಫ್ ಆಗಿದೆ";

    const relay = Boolean(data.relay);
    el.btnRelay.classList.toggle("active", relay);
    el.btnRelay.setAttribute("aria-pressed", String(relay));
    setDotClass(el.dotRelay, relay ? "warn" : "");
    el.subRelay.textContent = relay ? "ಆನ್ ಆಗಿದೆ" : "ಆಫ್ ಆಗಿದೆ";

    const buzzer = Boolean(data.buzzer);
    const silenced = Boolean(data.silenced);
    el.btnBuzzer.classList.toggle("active", buzzer);
    el.btnBuzzer.setAttribute("aria-pressed", String(buzzer));
    setDotClass(el.dotBuzzer, buzzer ? "crit" : silenced ? "warn" : "");
    el.subBuzzer.textContent = buzzer ? "ಚಾಲನೆಯಲ್ಲಿದೆ" : silenced ? "ಮೌನವಾಗಿದೆ" : "ಆಫ್ ಆಗಿದೆ";

    const autoCutoff = Boolean(data.auto_cutoff_enabled);
    const cutoffTriggered = Boolean(data.auto_cutoff_triggered);
    el.btnAutoCutoff.classList.toggle("active", autoCutoff);
    el.btnAutoCutoff.setAttribute("aria-pressed", String(autoCutoff));
    setDotClass(el.dotAutoCutoff, cutoffTriggered ? "crit" : autoCutoff ? "warn" : "");
    el.subAutoCutoff.textContent = cutoffTriggered
      ? "ಕಟ್‌ಆಫ್ ಚಾಲನೆಗೊಂಡಿದೆ — ರಿಲೇ ಆನ್ ಆಗಿದೆ"
      : autoCutoff
        ? "ಆನ್ ಆಗಿದೆ — ಅನಿಲ 5 ಸೆ. ಮುಂದುವರಿದರೆ ಸ್ವಯಂ ಕಟ್‌ಆಫ್"
        : "ಆಫ್ ಆಗಿದೆ — ಅನಿಲ 5 ಸೆ. ಮುಂದುವರಿದರೆ ರಿಲೇ ಕಟ್‌ಆಫ್";

    // Edge-triggered Kannada voice alerts (strictly gated inside useKannadaVoice.js)
    if (knVoice) {
      knVoice.processTelemetry(data);
    }
  }

  function renderOfflineBackend() {
    setDotClass(el.dotPi, "");
    el.textPi.textContent = "ಸರ್ವರ್ ಆಫ್‌ಲೈನ್";
    setDotClass(el.dotCam, "warn");
    el.textCam.textContent = "ಕ್ಯಾಮೆರಾ ಆಫ್";
    el.videoOfflineVeil.classList.remove("hidden");
    if (knVoice) {
      knVoice.processTelemetry({ stream_ok: false, suspicious_detected: false });
    }
  }

  async function pollFusedState() {
    try {
      const data = await fetchJson("/api/fused_state", {}, 2200);
      renderState(data);
    } catch (_err) {
      renderOfflineBackend();
    }
  }

  // -------------------------------------------------------------------------
  // Hardware & Camera Actions
  // -------------------------------------------------------------------------
  async function sendPiControl(device, value) {
    el.controlFeedback.textContent = "ಕಳುಹಿಸಲಾಗುತ್ತಿದೆ…";
    try {
      const body = value === undefined ? { device } : { device, value };
      const res = await fetchJson(
        "/api/control",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        },
        3000
      );
      if (res && res.ok) {
        el.controlFeedback.textContent = "ಯಶಸ್ವಿ";
        pollFusedState();
      } else {
        el.controlFeedback.textContent = "ಪೈ ಸಂಪರ್ಕವಿಲ್ಲ";
      }
    } catch (_err) {
      el.controlFeedback.textContent = "ಸರ್ವರ್ ಆಫ್‌ಲೈನ್";
    }
  }

  async function setModes(payload) {
    try {
      const res = await fetchJson(
        "/api/set_modes",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        },
        3000
      );
      if (res && res.ok) pollFusedState();
    } catch (_err) {
      showToast("ಮೋಡ್ ಬದಲಾಯಿಸಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ");
    }
  }

  async function setSafetyPolicy(enabled) {
    try {
      const res = await fetchJson(
        "/api/safety_policy",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ auto_cutoff_enabled: Boolean(enabled) }),
        },
        3000
      );
      if (res && res.ok) {
        showToast(
          enabled
            ? "ಸ್ವಯಂ ಸುರಕ್ಷತಾ ಕಟ್‌ಆಫ್ ಆನ್ ಮಾಡಲಾಗಿದೆ"
            : "ಸ್ವಯಂ ಸುರಕ್ಷತಾ ಕಟ್‌ಆಫ್ ಆಫ್ ಮಾಡಲಾಗಿದೆ"
        );
        pollFusedState();
      }
    } catch (_err) {
      showToast("ಸುರಕ್ಷತಾ ನೀತಿ ನವೀಕರಿಸಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ");
    }
  }

  async function refreshIncidents() {
    try {
      const res = await fetchJson("/api/incidents", {}, 3000);
      const items = Array.isArray(res.incidents) ? res.incidents : [];
      el.incidentsBadgeCount.textContent = String(items.length);

      if (el.incidentBackdrop.classList.contains("hidden")) return;

      if (items.length === 0) {
        el.incidentList.innerHTML =
          '<div class="incident-empty">ಇನ್ನೂ ಯಾವುದೇ ಘಟನೆಗಳು ದಾಖಲಾಗಿಲ್ಲ.</div>';
        return;
      }

      const frag = document.createDocumentFragment();
      for (const item of items) {
        const card = document.createElement("div");
        card.className = "incident-item";

        const left = document.createElement("div");
        const meta = document.createElement("div");
        meta.className = "incident-item-meta";
        const dot = document.createElement("span");
        const dotMode =
          item.event_type === "auto_cutoff_triggered" || item.event_type === "gas_alert"
            ? "crit"
            : item.event_type === "thermal_alert" || item.event_type === "suspicious_detected"
              ? "warn"
              : "info";
        dot.className = `status-dot ${dotMode}`;
        const ts = document.createElement("span");
        ts.className = "num";
        ts.textContent = item.timestamp || "";
        meta.appendChild(dot);
        meta.appendChild(ts);

        const title = document.createElement("div");
        title.className = "incident-item-title";
        title.textContent = item.title_kn || item.event_type || "";

        const spoken = document.createElement("div");
        spoken.className = "incident-item-spoken";
        spoken.textContent = item.spoken_kn || "";

        const sensors = document.createElement("div");
        sensors.className = "incident-item-sensors";
        const tempTxt =
          item.temp_c !== null && item.temp_c !== undefined
            ? `ತಾಪಮಾನ: ${item.temp_c} °C`
            : "ತಾಪಮಾನ: --";
        const gasTxt =
          item.gas_raw !== null && item.gas_raw !== undefined
            ? `ಅನಿಲ: ${item.gas_raw}`
            : "ಅನಿಲ: --";
        const pTxt = `ವಿದ್ಯಾರ್ಥಿಗಳು: ${item.person_count || 0}`;
        sensors.textContent = `${tempTxt} · ${gasTxt} · ${pTxt}`;

        left.appendChild(meta);
        left.appendChild(title);
        left.appendChild(spoken);
        left.appendChild(sensors);
        card.appendChild(left);

        if (item.snapshot_url) {
          const img = document.createElement("img");
          img.className = "incident-thumb";
          img.src = `${API_BASE}${item.snapshot_url}`;
          img.alt = "ಘಟನೆಯ ಚಿತ್ರ";
          card.appendChild(img);
        }

        frag.appendChild(card);
      }

      el.incidentList.innerHTML = "";
      el.incidentList.appendChild(frag);
    } catch (_err) {
      // Ignore while offline
    }
  }

  function toggleIncidentDrawer(forceOpen) {
    const open =
      typeof forceOpen === "boolean"
        ? forceOpen
        : el.incidentBackdrop.classList.contains("hidden");
    el.incidentBackdrop.classList.toggle("hidden", !open);
    if (open) refreshIncidents();
  }

  async function clearIncidents() {
    try {
      await fetchJson("/api/incidents", { method: "DELETE" }, 3000);
      showToast("ಘಟನೆಗಳ ಇತಿಹಾಸ ಅಳಿಸಲಾಗಿದೆ");
      refreshIncidents();
    } catch (_err) {
      showToast("ಅಳಿಸಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ");
    }
  }

  function reconnectVideoFeed() {
    el.videoOfflineVeil.classList.add("hidden");
    el.videoFeed.src = `${API_BASE}/video_feed?t=${Date.now()}`;
  }

  async function setVideoSource(source) {
    const cleaned = String(source || "").trim();
    if (!cleaned) return;
    try {
      const res = await fetchJson(
        "/api/set_source",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ source: cleaned }),
        },
        3000
      );
      if (res && res.ok) {
        showToast("ಕ್ಯಾಮೆರಾ ಬದಲಾಯಿಸಲಾಗಿದೆ");
        el.ipPopoverForm.classList.add("hidden");
        el.srcIpToggle.setAttribute("aria-expanded", "false");
        setTimeout(() => reconnectVideoFeed(), 400);
        pollFusedState();
      }
    } catch (_err) {
      showToast("ಕ್ಯಾಮೆರಾ ಸಂಪರ್ಕ ವಿಫಲವಾಗಿದೆ");
    }
  }

  // -------------------------------------------------------------------------
  // Interactive Kannada Voice Query & TTS Playback
  // -------------------------------------------------------------------------
  async function submitVoiceQuery(queryText) {
    const q = String(queryText || "").trim();
    if (!q) return;

    appendBubble("user", q);
    const pending = appendBubble("assistant", "ಅರ್ಥಮಾಡಿಕೊಳ್ಳುತ್ತಿದೆ…");

    try {
      const res = await fetchJson(
        "/api/voice_query",
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query: q }),
        },
        10000
      );

      const rawReply = res.reply_kn || "ಪ್ರತಿಕ್ರಿಯೆ ಲಭ್ಯವಿಲ್ಲ.";
      const cleanKn =
        typeof window.sanitizeKannadaSpeech === "function"
          ? window.sanitizeKannadaSpeech(rawReply)
          : rawReply;

      pending.textContent = cleanKn;

      if (res.action) {
        if (res.action === "exit" && knVoice) {
          knVoice.deactivateQuietly();
        }
        pollFusedState();
      }

      if (knVoice) {
        knVoice.speak(cleanKn);
      }
    } catch (_err) {
      pending.textContent = "ಸರ್ವರ್ ಸಂಪರ್ಕ ಲಭ್ಯವಿಲ್ಲ. ದಯವಿಟ್ಟು ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ.";
    }
  }

  function initKannadaAssistant() {
    if (typeof window.useKannadaVoice !== "function") return;
    knVoice = window.useKannadaVoice({
      apiBase: API_BASE,
      voice: "kn-IN-SapnaNeural",
      gainBoost: 1.9,
      routeSpeechToBackend: true,
      onSuspiciousModeChange: async (enabled) => {
        await setModes({ suspicious_mode: enabled });
      },
      onAllOff: async () => {
        await sendPiControl("all_off", true);
        showToast("ಎಲ್ಲಾ ಅಲಾರ್ಮ್‌ಗಳನ್ನು ನಿಲ್ಲಿಸಲಾಗಿದೆ");
      },
      onLevel: (level) => {
        el.micLevelFill.style.width = `${Math.round(level * 100)}%`;
      },
      onStateChange: ({ active, listening, processing, speaking, statusText }) => {
        el.btnKnStart.classList.toggle("active", active);
        el.btnKnListen.classList.toggle("listening", listening);
        el.micBtnText.textContent = listening ? "ನಿಲ್ಲಿಸಿ" : "ಮಾತನಾಡಿ";

        el.voiceStatusBadge.textContent = statusText || "ಸಿದ್ಧವಾಗಿದೆ";
        el.voiceStatusBadge.classList.remove("ok", "rec", "busy");
        if (listening) {
          el.voiceStatusBadge.classList.add("rec");
          el.micStateText.textContent = "ರೆಕಾರ್ಡ್ ಆಗುತ್ತಿದೆ…";
        } else if (processing) {
          el.voiceStatusBadge.classList.add("busy");
          el.micStateText.textContent = "ಅರ್ಥಮಾಡಿಕೊಳ್ಳುತ್ತಿದೆ…";
        } else if (speaking) {
          el.voiceStatusBadge.classList.add("busy");
          el.micStateText.textContent = "ಮಾತನಾಡುತ್ತಿದೆ…";
        } else {
          el.voiceStatusBadge.classList.add("ok");
          el.micStateText.textContent = active
            ? "ಸಹಾಯಕ ಸಕ್ರಿಯವಾಗಿದೆ"
            : "ಮಾತನಾಡಲು ಬಟನ್ ಒತ್ತಿ";
        }
      },
      onTranscript: () => {
        // Handled smoothly inside submitVoiceQuery via onUnmatchedCommand
      },
      onUnmatchedCommand: (transcript) => {
        submitVoiceQuery(transcript);
      },
      onError: (err) => {
        if (err === "no_speech") {
          showToast("ಮಾತು ಸ್ಪಷ್ಟವಾಗಿ ಕೇಳಿಸಲಿಲ್ಲ, ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ");
        } else if (err === "unsupported") {
          showToast("ಈ ಬ್ರೌಸರ್‌ನಲ್ಲಿ ಮೈಕ್ ಬೆಂಬಲವಿಲ್ಲ, ಟೈಪ್ ಮಾಡಿ");
        } else {
          showToast("ಮೈಕ್ ಅನುಮತಿ ಪರಿಶೀಲಿಸಿ");
        }
      },
    });
  }

  // -------------------------------------------------------------------------
  // Event Bindings
  // -------------------------------------------------------------------------
  function bindEvents() {
    el.videoFeed.addEventListener("error", () => {
      el.videoOfflineVeil.classList.remove("hidden");
    });
    el.videoFeed.addEventListener("load", () => {
      el.videoOfflineVeil.classList.add("hidden");
    });
    el.btnRetryStream.addEventListener("click", reconnectVideoFeed);

    el.srcWebcam.addEventListener("click", () => setVideoSource("0"));
    el.srcBackup.addEventListener("click", () => setVideoSource("demo_backup.mp4"));
    el.srcIpToggle.addEventListener("click", () => {
      const hidden = el.ipPopoverForm.classList.toggle("hidden");
      el.srcIpToggle.setAttribute("aria-expanded", String(!hidden));
      if (!hidden) {
        el.ipSourceInput.focus();
        el.ipSourceInput.select();
      }
    });
    el.ipPopoverForm.addEventListener("submit", (e) => {
      e.preventDefault();
      setVideoSource(el.ipSourceInput.value);
    });

    // Quick Controls routed through unified Kannada confirmation
    el.btnModeSuspicious.addEventListener("click", () => {
      const nextVal = !(latestState && latestState.suspicious_mode);
      if (knVoice) {
        knVoice.executeAction(nextVal ? "suspicious_on" : "suspicious_off");
      } else {
        setModes({ suspicious_mode: nextVal });
      }
    });

    el.btnAllOff.addEventListener("click", () => {
      if (knVoice) {
        knVoice.executeAction("all_off");
      } else {
        sendPiControl("all_off", true);
      }
    });

    el.btnRelay.addEventListener("click", () => {
      const nextVal = !(latestState && latestState.relay);
      sendPiControl("relay", nextVal);
      showToast(nextVal ? "ರಿಲೇ ಆನ್ ಮಾಡಲಾಗಿದೆ" : "ರಿಲೇ ಆಫ್ ಮಾಡಲಾಗಿದೆ");
    });

    el.btnBuzzer.addEventListener("click", () => {
      const nextVal = !(latestState && latestState.buzzer);
      sendPiControl("buzzer", nextVal);
      showToast(nextVal ? "ಬಜರ್ ಆನ್ ಮಾಡಲಾಗಿದೆ" : "ಬಜರ್ ಆಫ್ ಮಾಡಲಾಗಿದೆ");
    });

    el.btnAutoCutoff.addEventListener("click", () => {
      const nextVal = !(latestState && latestState.auto_cutoff_enabled);
      setSafetyPolicy(nextVal);
    });

    // Incident Timeline Black Box drawer
    el.btnOpenIncidents.addEventListener("click", () => toggleIncidentDrawer(true));
    el.btnCloseIncidents.addEventListener("click", () => toggleIncidentDrawer(false));
    el.incidentBackdrop.addEventListener("click", (e) => {
      if (e.target === el.incidentBackdrop) toggleIncidentDrawer(false);
    });
    el.btnExportIncidents.addEventListener("click", () => {
      window.location.href = `${API_BASE}/api/incidents/export`;
      showToast("ವರದಿ ಡೌನ್‌ಲೋಡ್ ಪ್ರಾರಂಭವಾಗಿದೆ");
    });
    el.btnClearIncidents.addEventListener("click", () => clearIncidents());

    // Kannada Voice Assistant controls
    el.btnKnStart.addEventListener("click", () => {
      if (knVoice) {
        knVoice.startAssistant(latestState);
        showToast("ಕನ್ನಡ ಸಹಾಯಕ ಪ್ರಾರಂಭವಾಗಿದೆ");
      }
    });

    el.btnKnListen.addEventListener("click", () => {
      if (knVoice) knVoice.startListening();
    });

    el.btnKnExit.addEventListener("click", () => {
      if (knVoice) {
        knVoice.exitAssistant();
        showToast("ಸಹಾಯಕ ಮುಗಿಸಲಾಗಿದೆ");
      }
    });

    document.querySelectorAll(".q-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        const q = chip.getAttribute("data-query");
        if (q) submitVoiceQuery(q);
      });
    });

    el.voiceForm.addEventListener("submit", (e) => {
      e.preventDefault();
      submitVoiceQuery(el.voiceInput.value);
      el.voiceInput.value = "";
    });

    document.addEventListener("click", (e) => {
      if (
        !el.ipPopoverForm.classList.contains("hidden") &&
        !el.ipPopoverForm.contains(e.target) &&
        e.target !== el.srcIpToggle
      ) {
        el.ipPopoverForm.classList.add("hidden");
        el.srcIpToggle.setAttribute("aria-expanded", "false");
      }
    });
  }

  function init() {
    el.videoFeed.src = `${API_BASE}/video_feed`;
    if (el.offlineStreamUrl) {
      el.offlineStreamUrl.textContent = "ಲೈವ್ ಕ್ಯಾಮೆರಾ ಸಂಪರ್ಕಕ್ಕಾಗಿ ಕಾಯಲಾಗುತ್ತಿದೆ…";
    }
    initKannadaAssistant();
    bindEvents();
    pollFusedState();
    refreshIncidents();
    setInterval(pollFusedState, POLL_MS);
    setInterval(refreshIncidents, 4000);
  }

  init();
})();
