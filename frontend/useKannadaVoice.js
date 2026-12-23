/**
 * LabRakshak AI - Upgraded Kannada Voice Hook (useKannadaVoice)
 * - High-sensitivity mic capture via Web Audio GainNode (~1.9x boost) + live volume meter
 * - Hybrid Kannada STT: MediaRecorder -> POST /api/stt/kn (Gemini / faster-whisper),
 *   with browser Web Speech API (kn-IN) only as last-resort fallback
 * - Neural Kannada TTS via GET {API_BASE}/api/tts/kn?text=... (Edge TTS + MD5 cache)
 * - Strict edge-triggered gating + 20s cooldown for suspicious_detected & pir
 *   (gas_alert & thermal_alert remain active at all times for safety)
 */

(function (global) {
  "use strict";

  const KANNADA_PHRASES = Object.freeze({
    WELCOME:
      "ನಮಸ್ಕಾರ! ಲ್ಯಾಬ್ ರಕ್ಷಕ್ ಎಐ ಗೆ ಸ್ವಾಗತ. ಎಲ್ಲಾ ಸೆನ್ಸರ್‌ಗಳು ಸಿದ್ಧವಾಗಿವೆ.",
    SUSPICIOUS_ON: "ಅನುಮಾನಾಸ್ಪದ ಚಟುವಟಿಕೆ ಮೋಡ್ ಆನ್ ಆಗಿದೆ.",
    SUSPICIOUS_OFF: "ಅನುಮಾನಾಸ್ಪದ ಚಟುವಟಿಕೆ ಮೋಡ್ ಆಫ್ ಆಗಿದೆ.",
    SUSPICIOUS_DETECTED: "ಎಚ್ಚರಿಕೆ! ಅನುಮಾನಾಸ್ಪದ ಚಟುವಟಿಕೆ ಪತ್ತೆಯಾಗಿದೆ.",
    HIGH_TEMP: "ಎಚ್ಚರಿಕೆ! ಹೆಚ್ಚಿನ ತಾಪಮಾನ ಪತ್ತೆಯಾಗಿದೆ.",
    GAS_LEAK:
      "ಎಚ್ಚರಿಕೆ! ಅನಿಲ ಸೋರಿಕೆ ಪತ್ತೆಯಾಗಿದೆ. ದಯವಿಟ್ಟು ತಕ್ಷಣ ಪರಿಶೀಲಿಸಿ.",
    AUTO_CUTOFF:
      "ಎಚ್ಚರಿಕೆ! ಅನಿಲ ಸೋರಿಕೆ 5 ಸೆಕೆಂಡ್‌ಗಿಂತ ಹೆಚ್ಚು ಮುಂದುವರಿದಿದೆ. ಸುರಕ್ಷತೆಗಾಗಿ ರಿಲೇ ಮೂಲಕ ವಿದ್ಯುತ್ ಕಡಿತಗೊಳಿಸಲಾಗಿದೆ.",
    MOTION_PIR: "ಚಲನೆ ಪತ್ತೆಯಾಗಿದೆ.",
    ALL_OFF: "ಅಲಾರ್ಮ್ ನಿಲ್ಲಿಸಲಾಗಿದೆ. ಎಲ್ಲಾ ಉಪಕರಣಗಳು ಆಫ್ ಆಗಿವೆ.",
    EXIT: "ಈ ಸೈಟ್ ಬಳಸಿದ್ದಕ್ಕಾಗಿ ಧನ್ಯವಾದಗಳು. ಮತ್ತೆ ಭೇಟಿಯಾಗೋಣ!",
  });

  function sanitizeKannadaSpeech(text) {
    if (!text) return "";
    return String(text)
      .replace(/```[\s\S]*?```/g, " ")
      .replace(/`[^`]*`/g, " ")
      .replace(/<[^>]+>/g, " ")
      .replace(/https?:\/\/\S+|www\.\S+/gi, " ")
      .replace(/\b[a-zA-Z_][a-zA-Z0-9_\s]{0,18}\s*=\s*[^\s,;]+/g, " ")
      .replace(/\b(?:[a-z]+_[a-z0-9_]+|[a-z]+[A-Z][a-zA-Z0-9]*)\b/g, " ")
      .replace(/[\{\}\[\]]/g, " ")
      .replace(/[*_#~>|\\^=]+/g, " ")
      .replace(/\(\s*\)/g, "")
      .replace(/\s+/g, " ")
      .trim();
  }

  function useKannadaVoice(options) {
    const opts = options || {};
    const apiBase = String(opts.apiBase || "").replace(/\/+$/, "");
    let selectedVoice = opts.voice || "kn-IN-SapnaNeural";
    const gainBoost = Number(opts.gainBoost || 1.9);

    const callbacks = {
      onSuspiciousModeChange: opts.onSuspiciousModeChange || null,
      onAllOff: opts.onAllOff || null,
      onStateChange: opts.onStateChange || null,
      onTranscript: opts.onTranscript || null,
      onUnmatchedCommand: opts.onUnmatchedCommand || null,
      onLevel: opts.onLevel || null,
      onError: opts.onError || null,
    };

    // Assistant state
    let active = false;
    let listening = false;
    let processing = false;
    let speaking = false;
    let statusText = "ಸಿದ್ಧವಾಗಿದೆ";
    let currentAudio = null;
    let currentAudioKind = null;
    let seededRefs = false;
    let prevStreamOk = false;

    // Cooldowns (20s for both suspicious and PIR; gas/thermal always active)
    const SUSPICIOUS_COOLDOWN_MS = 20000;
    const PIR_COOLDOWN_MS = 20000;
    let lastSuspiciousAnnouncementMs = 0;
    let lastPirAnnouncementMs = 0;

    const prevAlertRefs = {
      thermal_alert: false,
      gas_alert: false,
      auto_cutoff_triggered: false,
      pir: false,
      suspicious_detected: false,
    };

    // High-sensitivity GainNode + MediaRecorder state
    let recStream = null;
    let recAudioCtx = null;
    let recRecorder = null;
    let recChunks = [];
    let recMeterRaf = null;
    let recMaxTimer = null;
    let browserRecognition = null;

    function emitState() {
      if (typeof callbacks.onStateChange === "function") {
        callbacks.onStateChange({
          active,
          listening,
          processing,
          speaking,
          statusText,
          voice: selectedVoice,
        });
      }
    }

    function setLevel(v) {
      if (typeof callbacks.onLevel === "function") {
        callbacks.onLevel(Math.max(0, Math.min(1, Number(v) || 0)));
      }
    }

    function stopAudio() {
      if (currentAudio) {
        try {
          currentAudio.onended = null;
          currentAudio.onerror = null;
          currentAudio.pause();
          currentAudio.currentTime = 0;
        } catch (_e) {}
        currentAudio = null;
      }
      currentAudioKind = null;
      if ("speechSynthesis" in window) {
        try {
          window.speechSynthesis.cancel();
        } catch (_e) {}
      }
      speaking = false;
      if (!listening && !processing) {
        statusText = active ? "ಸಕ್ರಿಯವಾಗಿದೆ" : "ಸಿದ್ಧವಾಗಿದೆ";
      }
      emitState();
    }

    function fallbackBrowserSpeak(text) {
      if (!("speechSynthesis" in window) || !text) return;
      try {
        window.speechSynthesis.cancel();
        const utter = new SpeechSynthesisUtterance(text);
        utter.lang = "kn-IN";
        utter.rate = 0.98;
        const voices = window.speechSynthesis.getVoices();
        const knVoice = voices.find(
          (v) => v.lang && v.lang.toLowerCase().startsWith("kn")
        );
        if (knVoice) utter.voice = knVoice;
        utter.onend = () => {
          speaking = false;
          currentAudioKind = null;
          if (!listening && !processing) {
            statusText = active ? "ಸಕ್ರಿಯವಾಗಿದೆ" : "ಸಿದ್ಧವಾಗಿದೆ";
          }
          emitState();
        };
        utter.onerror = () => {
          speaking = false;
          currentAudioKind = null;
          emitState();
        };
        speaking = true;
        statusText = "ಮಾತನಾಡುತ್ತಿದೆ…";
        emitState();
        window.speechSynthesis.speak(utter);
      } catch (_e) {
        speaking = false;
        currentAudioKind = null;
        emitState();
      }
    }

    function speak(text, kind) {
      const cleaned = sanitizeKannadaSpeech(text);
      if (!cleaned) return Promise.resolve(false);

      stopAudio();

      const params = new URLSearchParams({ text: cleaned });
      if (selectedVoice) params.set("voice", selectedVoice);
      const url = `${apiBase}/api/tts/kn?${params.toString()}`;

      return new Promise((resolve) => {
        const audio = new Audio(url);
        currentAudio = audio;
        currentAudioKind = kind || "general";
        speaking = true;
        statusText = "ಮಾತನಾಡುತ್ತಿದೆ…";
        emitState();

        audio.onended = () => {
          if (currentAudio === audio) {
            currentAudio = null;
            currentAudioKind = null;
            speaking = false;
            if (!listening && !processing) {
              statusText = active ? "ಸಕ್ರಿಯವಾಗಿದೆ" : "ಸಿದ್ಧವಾಗಿದೆ";
            }
            emitState();
          }
          resolve(true);
        };

        audio.onerror = () => {
          if (currentAudio === audio) {
            currentAudio = null;
          }
          fallbackBrowserSpeak(cleaned);
          resolve(false);
        };

        const playPromise = audio.play();
        if (playPromise && typeof playPromise.catch === "function") {
          playPromise.catch(() => {
            if (currentAudio === audio) {
              currentAudio = null;
            }
            fallbackBrowserSpeak(cleaned);
            resolve(false);
          });
        }
      });
    }

    // -----------------------------------------------------------------------
    // Unified Command Actions
    // -----------------------------------------------------------------------
    async function executeAction(actionName) {
      if (actionName === "suspicious_on") {
        if (typeof callbacks.onSuspiciousModeChange === "function") {
          await callbacks.onSuspiciousModeChange(true);
        }
        speak(KANNADA_PHRASES.SUSPICIOUS_ON, "command");
        return { matched: true, action: "suspicious_on", phrase: KANNADA_PHRASES.SUSPICIOUS_ON };
      }

      if (actionName === "suspicious_off") {
        if (typeof callbacks.onSuspiciousModeChange === "function") {
          await callbacks.onSuspiciousModeChange(false);
        }
        speak(KANNADA_PHRASES.SUSPICIOUS_OFF, "command");
        return { matched: true, action: "suspicious_off", phrase: KANNADA_PHRASES.SUSPICIOUS_OFF };
      }

      if (actionName === "all_off") {
        if (typeof callbacks.onAllOff === "function") {
          await callbacks.onAllOff();
        } else {
          try {
            await fetch(`${apiBase}/api/control`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ device: "all_off", value: true }),
            });
          } catch (_e) {}
        }
        speak(KANNADA_PHRASES.ALL_OFF, "command");
        return { matched: true, action: "all_off", phrase: KANNADA_PHRASES.ALL_OFF };
      }

      if (actionName === "exit") {
        stopListening();
        active = false;
        seededRefs = false;
        statusText = "ಸಿದ್ಧವಾಗಿದೆ";
        emitState();
        speak(KANNADA_PHRASES.EXIT, "exit");
        return { matched: true, action: "exit", phrase: KANNADA_PHRASES.EXIT };
      }

      return { matched: false, action: null, phrase: null };
    }

    async function handleCommand(rawText) {
      const lower = String(rawText || "").trim().toLowerCase();
      if (!lower) return { matched: false, action: null, phrase: null };

      if (
        lower.includes("ಮುಗಿಸು") ||
        lower.includes("ಬೈ") ||
        lower.includes("ಧನ್ಯವಾದ") ||
        /\b(exit|stop)\b/i.test(lower)
      ) {
        return executeAction("exit");
      }

      if (
        lower.includes("ನಿಲ್ಲಿಸು") ||
        lower.includes("ಸೈಲೆನ್ಸ್") ||
        lower.includes("ಮುಚ್ಚು") ||
        /\bsilence\b/i.test(lower)
      ) {
        return executeAction("all_off");
      }

      if (lower.includes("ಆಫ್") || /\boff\b/i.test(lower)) {
        return executeAction("suspicious_off");
      }

      if (
        lower.includes("ಮೋಡ್ ಆನ್") ||
        lower.includes("ಆನ್") ||
        lower.includes("ಶುರು") ||
        /\bon\b/i.test(lower)
      ) {
        return executeAction("suspicious_on");
      }

      return { matched: false, action: null, phrase: null };
    }

    // -----------------------------------------------------------------------
    // Assistant Lifecycle
    // -----------------------------------------------------------------------
    function startAssistant(currentState) {
      active = true;
      statusText = "ಸಕ್ರಿಯವಾಗಿದೆ";
      if (currentState) {
        prevStreamOk = Boolean(currentState.stream_ok);
        prevAlertRefs.thermal_alert = Boolean(currentState.thermal_alert);
        prevAlertRefs.gas_alert = Boolean(currentState.gas_alert);
        prevAlertRefs.auto_cutoff_triggered = Boolean(
          currentState.auto_cutoff_triggered
        );
        prevAlertRefs.pir = Boolean(currentState.pir);
        prevAlertRefs.suspicious_detected =
          prevStreamOk && Boolean(currentState.suspicious_detected);
        seededRefs = true;
      } else {
        seededRefs = false;
      }
      emitState();
      return speak(KANNADA_PHRASES.WELCOME, "welcome");
    }

    function exitAssistant() {
      return executeAction("exit");
    }

    function deactivateQuietly() {
      stopListening();
      active = false;
      seededRefs = false;
      statusText = "ಸಿದ್ಧವಾಗಿದೆ";
      emitState();
    }

    // -----------------------------------------------------------------------
    // Strict Edge-Triggered Alerts (No False Suspicious / No Poll Spam)
    // -----------------------------------------------------------------------
    function processTelemetry(state) {
      if (!state) return;

      const streamOk = Boolean(state.stream_ok);
      const suspiciousArmed =
        Boolean(state.suspicious_mode) || Boolean(state.after_hours_mode);

      // When camera stream goes offline: immediately cancel any pending suspicious audio & reset ref
      if (!streamOk) {
        if (prevStreamOk || currentAudioKind === "suspicious") {
          if (currentAudioKind === "suspicious") {
            stopAudio();
          }
        }
        prevAlertRefs.suspicious_detected = false;
      }
      prevStreamOk = streamOk;

      const cur = {
        thermal_alert: Boolean(state.thermal_alert),
        gas_alert: Boolean(state.gas_alert),
        auto_cutoff_triggered: Boolean(state.auto_cutoff_triggered),
        pir: Boolean(state.pir),
        suspicious_detected:
          streamOk && suspiciousArmed && Boolean(state.suspicious_detected),
      };

      if (!active || !seededRefs) {
        prevAlertRefs.thermal_alert = cur.thermal_alert;
        prevAlertRefs.gas_alert = cur.gas_alert;
        prevAlertRefs.auto_cutoff_triggered = cur.auto_cutoff_triggered;
        prevAlertRefs.pir = cur.pir;
        prevAlertRefs.suspicious_detected = cur.suspicious_detected;
        seededRefs = true;
        return;
      }

      const risingCutoff =
        cur.auto_cutoff_triggered && !prevAlertRefs.auto_cutoff_triggered;
      const risingGas = cur.gas_alert && !prevAlertRefs.gas_alert;
      const risingThermal = cur.thermal_alert && !prevAlertRefs.thermal_alert;
      const risingSuspicious =
        cur.suspicious_detected && !prevAlertRefs.suspicious_detected;
      const risingPir = cur.pir && !prevAlertRefs.pir;

      prevAlertRefs.thermal_alert = cur.thermal_alert;
      prevAlertRefs.gas_alert = cur.gas_alert;
      prevAlertRefs.auto_cutoff_triggered = cur.auto_cutoff_triggered;
      prevAlertRefs.pir = cur.pir;
      prevAlertRefs.suspicious_detected = cur.suspicious_detected;

      const nowMs = Date.now();

      // Safety alerts (auto-cutoff, gas & thermal) ALWAYS fire regardless of camera state
      if (risingCutoff) {
        speak(KANNADA_PHRASES.AUTO_CUTOFF, "cutoff");
      } else if (risingGas) {
        speak(KANNADA_PHRASES.GAS_LEAK, "gas");
      } else if (risingThermal) {
        speak(KANNADA_PHRASES.HIGH_TEMP, "thermal");
      } else if (risingSuspicious) {
        // Strictly gated: stream_ok === true && suspicious_mode === true && 20s cooldown
        if (nowMs - lastSuspiciousAnnouncementMs >= SUSPICIOUS_COOLDOWN_MS) {
          lastSuspiciousAnnouncementMs = nowMs;
          speak(KANNADA_PHRASES.SUSPICIOUS_DETECTED, "suspicious");
        }
      } else if (risingPir) {
        // PIR gated on live camera or suspicious mode + 20s cooldown
        if (
          (streamOk || suspiciousArmed) &&
          nowMs - lastPirAnnouncementMs >= PIR_COOLDOWN_MS
        ) {
          lastPirAnnouncementMs = nowMs;
          speak(KANNADA_PHRASES.MOTION_PIR, "pir");
        }
      }
    }

    // -----------------------------------------------------------------------
    // High-Sensitivity GainNode + MediaRecorder -> POST /api/stt/kn
    // -----------------------------------------------------------------------
    function cleanupRecorder() {
      if (recMeterRaf) {
        cancelAnimationFrame(recMeterRaf);
        recMeterRaf = null;
      }
      if (recMaxTimer) {
        clearTimeout(recMaxTimer);
        recMaxTimer = null;
      }
      if (recStream) {
        recStream.getTracks().forEach((t) => t.stop());
        recStream = null;
      }
      if (recAudioCtx) {
        try {
          recAudioCtx.close();
        } catch (_e) {}
        recAudioCtx = null;
      }
      recRecorder = null;
      setLevel(0);
    }

    async function dispatchTranscript(transcript) {
      const clean = String(transcript || "").trim();
      if (!clean) return;
      if (typeof callbacks.onTranscript === "function") {
        callbacks.onTranscript(clean);
      }
      if (typeof callbacks.onUnmatchedCommand === "function" && opts.routeSpeechToBackend) {
        callbacks.onUnmatchedCommand(clean);
        return;
      }
      const res = await handleCommand(clean);
      if (!res.matched && typeof callbacks.onUnmatchedCommand === "function") {
        callbacks.onUnmatchedCommand(clean);
      }
    }

    async function sendAudioToBackendStt(blob) {
      processing = true;
      statusText = "ಅರ್ಥಮಾಡಿಕೊಳ್ಳುತ್ತಿದೆ…";
      emitState();

      try {
        const fd = new FormData();
        const ext = blob.type && blob.type.includes("wav") ? "wav" : "webm";
        fd.append("file", blob, `speech.${ext}`);

        const resp = await fetch(`${apiBase}/api/stt/kn`, {
          method: "POST",
          body: fd,
        });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const data = await resp.json();

        processing = false;
        statusText = active ? "ಸಕ್ರಿಯವಾಗಿದೆ" : "ಸಿದ್ಧವಾಗಿದೆ";
        emitState();

        if (data && data.transcript && data.transcript.trim()) {
          await dispatchTranscript(data.transcript.trim());
          return;
        }

        if (data && data.source === "unavailable") {
          // Last-resort fallback to browser Web Speech API
          startBrowserSpeechFallback();
          return;
        }

        if (typeof callbacks.onError === "function") {
          callbacks.onError("no_speech");
        }
      } catch (_err) {
        processing = false;
        statusText = active ? "ಸಕ್ರಿಯವಾಗಿದೆ" : "ಸಿದ್ಧವಾಗಿದೆ";
        emitState();
        startBrowserSpeechFallback();
      }
    }

    function startBrowserSpeechFallback() {
      const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (!SR) {
        if (typeof callbacks.onError === "function") {
          callbacks.onError("unsupported");
        }
        return false;
      }
      if (!browserRecognition) {
        const rec = new SR();
        rec.lang = "kn-IN";
        rec.interimResults = false;
        rec.maxAlternatives = 1;
        rec.onstart = () => {
          listening = true;
          statusText = "ರೆಕಾರ್ಡ್ ಆಗುತ್ತಿದೆ…";
          emitState();
        };
        rec.onend = () => {
          listening = false;
          statusText = active ? "ಸಕ್ರಿಯವಾಗಿದೆ" : "ಸಿದ್ಧವಾಗಿದೆ";
          emitState();
        };
        rec.onerror = (ev) => {
          listening = false;
          statusText = active ? "ಸಕ್ರಿಯವಾಗಿದೆ" : "ಸಿದ್ಧವಾಗಿದೆ";
          emitState();
          if (typeof callbacks.onError === "function") {
            callbacks.onError(ev && ev.error ? ev.error : "speech_error");
          }
        };
        rec.onresult = async (ev) => {
          const t =
            ev.results && ev.results[0] && ev.results[0][0]
              ? String(ev.results[0][0].transcript || "").trim()
              : "";
          if (t) await dispatchTranscript(t);
        };
        browserRecognition = rec;
      }
      try {
        browserRecognition.start();
        return true;
      } catch (_e) {
        return false;
      }
    }

    async function startListening() {
      if (listening) {
        stopListening();
        return false;
      }
      if (processing) return false;

      if (!active) active = true;
      stopAudio();

      if (
        !navigator.mediaDevices ||
        !navigator.mediaDevices.getUserMedia ||
        typeof MediaRecorder === "undefined"
      ) {
        return startBrowserSpeechFallback();
      }

      try {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        recAudioCtx = new AudioCtx();
        if (recAudioCtx.state === "suspended") {
          await recAudioCtx.resume();
        }

        recStream = await navigator.mediaDevices.getUserMedia({
          audio: {
            channelCount: 1,
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
          },
        });

        // Soft GainNode boost (~1.9x) + AnalyserNode for live mic meter
        const source = recAudioCtx.createMediaStreamSource(recStream);
        const gainNode = recAudioCtx.createGain();
        gainNode.gain.value = gainBoost;

        const analyser = recAudioCtx.createAnalyser();
        analyser.fftSize = 512;

        const dest = recAudioCtx.createMediaStreamDestination();
        source.connect(gainNode);
        gainNode.connect(analyser);
        gainNode.connect(dest);

        const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
          ? "audio/webm;codecs=opus"
          : MediaRecorder.isTypeSupported("audio/webm")
            ? "audio/webm"
            : "";

        recChunks = [];
        recRecorder = mimeType
          ? new MediaRecorder(dest.stream, { mimeType })
          : new MediaRecorder(dest.stream);

        recRecorder.ondataavailable = (ev) => {
          if (ev.data && ev.data.size > 0) recChunks.push(ev.data);
        };

        recRecorder.onstop = () => {
          const blob = new Blob(recChunks, {
            type: recRecorder && recRecorder.mimeType ? recRecorder.mimeType : "audio/webm",
          });
          listening = false;
          cleanupRecorder();
          emitState();
          if (blob.size > 400) {
            sendAudioToBackendStt(blob);
          } else {
            statusText = active ? "ಸಕ್ರಿಯವಾಗಿದೆ" : "ಸಿದ್ಧವಾಗಿದೆ";
            emitState();
          }
        };

        recRecorder.start();
        listening = true;
        statusText = "ರೆಕಾರ್ಡ್ ಆಗುತ್ತಿದೆ…";
        emitState();

        // Live volume meter + smart silence auto-stop
        const timeData = new Uint8Array(analyser.fftSize);
        let heardSpeech = false;
        let silenceSince = 0;
        const recordStart = performance.now();

        const tickMeter = () => {
          if (!listening || !recRecorder) return;
          analyser.getByteTimeDomainData(timeData);
          let sumSq = 0;
          for (let i = 0; i < timeData.length; i++) {
            const norm = (timeData[i] - 128) / 128;
            sumSq += norm * norm;
          }
          const rms = Math.sqrt(sumSq / timeData.length);
          const visualLevel = Math.min(1, rms * 4.5);
          setLevel(visualLevel);

          const now = performance.now();
          if (rms > 0.028) {
            heardSpeech = true;
            silenceSince = 0;
          } else if (heardSpeech && now - recordStart > 900) {
            if (silenceSince === 0) silenceSince = now;
            if (now - silenceSince >= 1500) {
              stopListening();
              return;
            }
          }
          recMeterRaf = requestAnimationFrame(tickMeter);
        };
        recMeterRaf = requestAnimationFrame(tickMeter);

        // Safety max capture cap (8 seconds)
        recMaxTimer = setTimeout(() => {
          if (listening) stopListening();
        }, 8000);

        return true;
      } catch (err) {
        cleanupRecorder();
        listening = false;
        statusText = active ? "ಸಕ್ರಿಯವಾಗಿದೆ" : "ಸಿದ್ಧವಾಗಿದೆ";
        emitState();
        if (typeof callbacks.onError === "function") {
          callbacks.onError(err && err.message ? err.message : "mic_denied");
        }
        return false;
      }
    }

    function stopListening() {
      if (recRecorder && recRecorder.state !== "inactive") {
        try {
          recRecorder.stop();
        } catch (_e) {
          cleanupRecorder();
        }
      } else {
        cleanupRecorder();
      }
      if (browserRecognition && listening) {
        try {
          browserRecognition.stop();
        } catch (_e) {}
      }
      listening = false;
      emitState();
    }

    function setVoice(voiceName) {
      if (voiceName) {
        selectedVoice = voiceName;
        emitState();
      }
    }

    return {
      PHRASES: KANNADA_PHRASES,
      sanitizeKannadaSpeech,
      speak,
      stopAudio,
      startAssistant,
      exitAssistant,
      deactivateQuietly,
      startListening,
      stopListening,
      handleCommand,
      executeAction,
      processTelemetry,
      setVoice,
      isActive: () => active,
      isListening: () => listening,
      isProcessing: () => processing,
      isSpeaking: () => speaking,
      getStatusText: () => statusText,
    };
  }

  global.KANNADA_PHRASES = KANNADA_PHRASES;
  global.sanitizeKannadaSpeech = sanitizeKannadaSpeech;
  global.useKannadaVoice = useKannadaVoice;
})(window);
