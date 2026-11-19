/**
 * Voice & Text-Controlled AI Appointment & Support Agent
 * Pure Vanilla JavaScript Client Logic (XSS Safe)
 *
 * NOTE: getUserMedia requires a secure context (localhost or HTTPS).
 * On plain HTTP origins other than localhost, the browser blocks mic access.
 * Text chat continues to work normally in that case.
 */

document.addEventListener("DOMContentLoaded", () => {
    const chatMessages = document.getElementById("chatMessages");
    const chatForm = document.getElementById("chatForm");
    const messageInput = document.getElementById("messageInput");
    const typingIndicator = document.getElementById("typingIndicator");
    const escalationBanner = document.getElementById("escalationBanner");
    const servicePills = document.getElementById("servicePills");
    const voiceBtn = document.getElementById("voiceBtn");
    const recordingStatus = document.getElementById("recordingStatus");
    const recordingTimer = document.getElementById("recordingTimer");
    const sendBtn = document.getElementById("sendBtn");

    // Session storage for session_id persistence
    const SESSION_KEY = "appointment_agent_session_id";
    let sessionId = sessionStorage.getItem(SESSION_KEY);

    // =========================================================================
    // Utilities
    // =========================================================================

    function scrollToBottom() {
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    function formatTime() {
        const d = new Date();
        return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    }

    // Safely append a text message bubble (CRITICAL XSS Defense: uses textContent only)
    function appendMessage(sender, text) {
        const wrapper = document.createElement("div");
        wrapper.className = `message-wrapper ${sender}`;

        const bubble = document.createElement("div");
        bubble.className = "message-bubble";

        const textEl = document.createElement("p");
        textEl.className = "message-text";
        textEl.textContent = text; // Safe textContent — never innerHTML

        const timeEl = document.createElement("span");
        timeEl.className = "message-time";
        timeEl.textContent = formatTime();

        bubble.appendChild(textEl);
        bubble.appendChild(timeEl);
        wrapper.appendChild(bubble);
        chatMessages.appendChild(wrapper);

        scrollToBottom();
        return bubble; // returned so caller can append replay button, etc.
    }

    // Add a replay button to an assistant bubble
    function addReplayButton(bubble, audioB64, mime) {
        if (!audioB64) return;
        const btn = document.createElement("button");
        btn.className = "btn-replay";
        btn.type = "button";
        btn.textContent = "▶ Replay";
        btn.addEventListener("click", () => {
            playBase64Audio(audioB64, mime);
        });
        bubble.appendChild(btn);
    }

    // Play base64-encoded audio (MP3)
    function playBase64Audio(b64, mime) {
        try {
            const src = `data:${mime || "audio/mpeg"};base64,${b64}`;
            const audio = new Audio(src);
            audio.play().catch(() => {}); // Ignore autoplay policy errors silently
        } catch (e) {
            // Non-fatal
        }
    }

    // Fallback: use browser speechSynthesis when no audio_base64
    function speakFallback(text) {
        if (!window.speechSynthesis || !text) return;
        const utt = new SpeechSynthesisUtterance(text);
        utt.rate = 1.0;
        window.speechSynthesis.speak(utt);
    }

    // Safely append a booking confirmation card (CRITICAL XSS Defense)
    function appendBookingCard(booking) {
        if (!booking || !booking.reference_code) return;

        const card = document.createElement("div");
        card.className = "booking-card";

        // Header
        const header = document.createElement("div");
        header.className = "booking-card-header";

        const title = document.createElement("span");
        title.className = "booking-title";
        title.textContent = "Appointment Confirmed";

        const badge = document.createElement("span");
        badge.className = "booking-ref-badge";
        badge.textContent = booking.reference_code;

        header.appendChild(title);
        header.appendChild(badge);
        card.appendChild(header);

        function createRow(labelStr, valStr) {
            const row = document.createElement("div");
            row.className = "booking-detail-row";

            const lbl = document.createElement("span");
            lbl.className = "booking-label";
            lbl.textContent = labelStr;

            const val = document.createElement("span");
            val.className = "booking-val";
            val.textContent = valStr;

            row.appendChild(lbl);
            row.appendChild(val);
            return row;
        }

        if (booking.service_type) card.appendChild(createRow("Service", booking.service_type));
        if (booking.date) card.appendChild(createRow("Date", booking.date));
        if (booking.time_slot) card.appendChild(createRow("Time Slot", booking.time_slot));
        if (booking.rescheduled_from) card.appendChild(createRow("Rescheduled From", booking.rescheduled_from));

        chatMessages.appendChild(card);
        scrollToBottom();
    }

    // Show / Hide Typing Indicator
    function showTyping(show) {
        typingIndicator.style.display = show ? "flex" : "none";
        if (show) scrollToBottom();
    }

    // Lock / Unlock inputs during a request
    function setInputsLocked(locked) {
        messageInput.disabled = locked;
        sendBtn.disabled = locked;
        voiceBtn.disabled = locked;
    }

    // Handle /chat or /voice-chat error status codes
    function handleErrorStatus(status, headers) {
        if (status === 429) {
            const retryAfter = (headers && headers.get("Retry-After")) || 5;
            return `You are sending messages too quickly. Please try again in ${retryAfter} seconds.`;
        }
        if (status === 400) return "I couldn't process that input. Please try again.";
        if (status === 422) return "I couldn't hear that clearly. Please speak again or type your message.";
        return "Server error occurred. Please try again.";
    }

    // =========================================================================
    // Text Chat Submit
    // =========================================================================
    chatForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const rawText = messageInput.value.trim();
        if (!rawText) return;

        appendMessage("user", rawText);
        messageInput.value = "";
        messageInput.focus();

        setInputsLocked(true);
        showTyping(true);

        try {
            const payload = { message: rawText };
            if (sessionId) payload.session_id = sessionId;

            const response = await fetch("/chat", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(payload),
            });

            showTyping(false);

            if (!response.ok) {
                const msg = handleErrorStatus(response.status, response.headers);
                appendMessage("assistant", msg);
                return;
            }

            const data = await response.json();

            if (data.session_id) {
                sessionId = data.session_id;
                sessionStorage.setItem(SESSION_KEY, sessionId);
            }

            appendMessage("assistant", data.reply || "");

            if (data.booking) appendBookingCard(data.booking);

            escalationBanner.style.display = data.escalated ? "flex" : "none";

        } catch (netErr) {
            showTyping(false);
            appendMessage("assistant", "Network connection lost. Please check your internet connection and try again.");
        } finally {
            setInputsLocked(false);
        }
    });

    // =========================================================================
    // Voice Recording Pipeline
    // =========================================================================

    let mediaRecorder = null;
    let audioChunks = [];
    let recordingTimerInterval = null;
    let recordingSeconds = 0;
    const MAX_RECORDING_SECONDS = 30;

    // Choose best supported mime type
    function chooseMimeType() {
        const candidates = [
            "audio/webm;codecs=opus",
            "audio/webm",
            "audio/mp4",
            "audio/ogg",
        ];
        for (const mt of candidates) {
            if (typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported(mt)) {
                return mt;
            }
        }
        return ""; // browser default
    }

    function mimeToExt(mime) {
        if (mime.includes("ogg")) return "ogg";
        if (mime.includes("mp4")) return "mp4";
        return "webm"; // default
    }

    function startRecordingTimer() {
        recordingSeconds = 0;
        recordingTimer.textContent = "0:00";
        recordingStatus.style.display = "flex";
        recordingTimerInterval = setInterval(() => {
            recordingSeconds++;
            const m = Math.floor(recordingSeconds / 60);
            const s = String(recordingSeconds % 60).padStart(2, "0");
            recordingTimer.textContent = `${m}:${s}`;
            if (recordingSeconds >= MAX_RECORDING_SECONDS) {
                stopRecording(); // auto-stop at 30s
            }
        }, 1000);
    }

    function stopRecordingTimer() {
        clearInterval(recordingTimerInterval);
        recordingTimerInterval = null;
        recordingStatus.style.display = "none";
    }

    async function startRecording() {
        // getUserMedia requires localhost or HTTPS
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            appendMessage("assistant", "Voice recording is not supported in this browser. Please type your message instead.");
            return;
        }

        let stream;
        try {
            stream = await navigator.mediaDevices.getUserMedia({ audio: true });
        } catch (err) {
            if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
                appendMessage("assistant", "Microphone access was denied. Please allow mic permission in your browser settings and try again. You can still type your messages.");
            } else {
                appendMessage("assistant", "Could not access your microphone. Please check your device settings and try again.");
            }
            return;
        }

        const mimeType = chooseMimeType();
        const options = mimeType ? { mimeType } : {};
        try {
            mediaRecorder = new MediaRecorder(stream, options);
        } catch (e) {
            mediaRecorder = new MediaRecorder(stream); // fallback: browser default
        }

        audioChunks = [];
        mediaRecorder.addEventListener("dataavailable", (event) => {
            if (event.data && event.data.size > 0) {
                audioChunks.push(event.data);
            }
        });

        mediaRecorder.addEventListener("stop", async () => {
            stream.getTracks().forEach((t) => t.stop());
            stopRecordingTimer();
            const finalMime = mediaRecorder.mimeType || mimeType || "audio/webm";
            const ext = mimeToExt(finalMime);
            const blob = new Blob(audioChunks, { type: finalMime });
            await sendVoiceBlob(blob, ext);
        });

        mediaRecorder.start();
        voiceBtn.classList.add("recording");
        voiceBtn.setAttribute("aria-label", "Stop recording");
        voiceBtn.title = "Click to stop recording";
        startRecordingTimer();
    }

    function stopRecording() {
        if (mediaRecorder && mediaRecorder.state !== "inactive") {
            mediaRecorder.stop();
        }
        voiceBtn.classList.remove("recording");
        voiceBtn.setAttribute("aria-label", "Record voice message");
        voiceBtn.title = "Click to record voice message";
    }

    async function sendVoiceBlob(blob, ext) {
        setInputsLocked(true);
        showTyping(true);

        try {
            const formData = new FormData();
            formData.append("audio", blob, `recording.${ext}`);
            if (sessionId) formData.append("session_id", sessionId);

            const response = await fetch("/voice-chat", {
                method: "POST",
                body: formData,
            });

            showTyping(false);

            if (!response.ok) {
                const msg = handleErrorStatus(response.status, response.headers);
                appendMessage("assistant", msg);
                return;
            }

            const data = await response.json();

            if (data.session_id) {
                sessionId = data.session_id;
                sessionStorage.setItem(SESSION_KEY, sessionId);
            }

            // Show transcript as user bubble
            if (data.transcript) {
                appendMessage("user", data.transcript);
            }

            // Show assistant reply bubble and attach replay button
            const replyText = data.reply || "";
            const bubble = appendMessage("assistant", replyText);

            if (data.audio_base64) {
                // Auto-play TTS audio
                playBase64Audio(data.audio_base64, data.audio_mime || "audio/mpeg");
                // Add replay button
                addReplayButton(bubble, data.audio_base64, data.audio_mime || "audio/mpeg");
            } else if (replyText) {
                // Fallback: browser speechSynthesis
                speakFallback(replyText);
            }

            if (data.booking) appendBookingCard(data.booking);

            escalationBanner.style.display = data.escalated ? "flex" : "none";

        } catch (netErr) {
            showTyping(false);
            appendMessage("assistant", "Network connection lost. Please check your internet connection and try again.");
        } finally {
            setInputsLocked(false);
        }
    }

    // Toggle recording on mic button click
    voiceBtn.addEventListener("click", () => {
        if (mediaRecorder && mediaRecorder.state === "recording") {
            stopRecording();
        } else {
            startRecording();
        }
    });

    // =========================================================================
    // Quick-action service pills
    // =========================================================================
    if (servicePills) {
        servicePills.addEventListener("click", (e) => {
            const pill = e.target.closest(".pill");
            if (!pill) return;
            const serviceName = pill.getAttribute("data-service");
            if (serviceName) {
                messageInput.value = `I want to book an appointment for ${serviceName}`;
                messageInput.focus();
            }
        });
    }
});
