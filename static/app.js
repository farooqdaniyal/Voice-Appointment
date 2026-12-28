/**
 * Apex AI Solutions — Customer Chat UI
 * Voice & Text-Controlled AI Appointment Agent
 * XSS-Safe: textContent only for user/model/API text. Never innerHTML for data.
 *
 * NOTE: getUserMedia requires a secure context (localhost or HTTPS).
 * On plain HTTP origins other than localhost the browser blocks mic access.
 * Text chat continues to work normally in that case.
 */

document.addEventListener("DOMContentLoaded", () => {
  // =========================================================================
  // DOM refs
  // =========================================================================
  const chatMessages = document.getElementById("chatMessages");
  const chatForm = document.getElementById("chatForm");
  const messageInput = document.getElementById("messageInput");
  const typingIndicator = document.getElementById("typingIndicator");
  const escalationBanner = document.getElementById("escalationBanner");
  const voiceBtn = document.getElementById("voiceBtn");
  const recordingStatus = document.getElementById("recordingStatus");
  const recordingTimer = document.getElementById("recordingTimer");
  const sendBtn = document.getElementById("sendBtn");
  const statusBadge = document.getElementById("statusBadge");
  const statusText = document.getElementById("statusText");
  const heroCard = document.getElementById("heroCard");

  // Quick-action buttons
  const qaBook = document.getElementById("qaBook");
  const qaSlots = document.getElementById("qaSlots");
  const qaCancel = document.getElementById("qaCancel");
  const qaReschedule = document.getElementById("qaReschedule");
  const servicePills = document.getElementById("servicePills");

  // Slot picker
  const slotPicker = document.getElementById("slotPicker");
  const slotDateInput = document.getElementById("slotDateInput");
  const slotCheckBtn = document.getElementById("slotCheckBtn");
  const slotChips = document.getElementById("slotChips");
  const slotMetaRow = document.getElementById("slotMetaRow");
  const slotSummaryText = document.getElementById("slotSummaryText");
  const slotActionRow = document.getElementById("slotActionRow");
  const slotSelectedText = document.getElementById("slotSelectedText");
  const slotBookBtn = document.getElementById("slotBookBtn");
  let selectedCheckSlot = null;
  let selectedCheckDate = null;
  let isBookingHandoff = false;

  // =========================================================================
  // Session storage
  // =========================================================================
  const SESSION_KEY = "appointment_agent_session_id";
  let sessionId = sessionStorage.getItem(SESSION_KEY);

  // =========================================================================
  // Hero card — hide once first user message is sent
  // =========================================================================
  let heroHidden = false;

  function hideHero() {
    if (!heroHidden && heroCard) {
      heroCard.style.display = "none";
      heroCard.setAttribute("aria-hidden", "true");
      heroHidden = true;
    }
  }

  // =========================================================================
  // Health check (with 5s timeout so badge never hangs on "Checking...")
  // =========================================================================
  async function checkHealth() {
    if (!statusBadge || !statusText) return;
    const controller = typeof AbortController !== "undefined" ? new AbortController() : null;
    const timeoutId = controller ? setTimeout(() => controller.abort(), 5000) : null;
    try {
      const r = await fetch("/health", {
        cache: "no-store",
        signal: controller ? controller.signal : undefined,
      });
      if (!r.ok) {
        statusBadge.className = "status-badge offline";
        statusText.textContent = "Offline";
        return;
      }
      const d = await r.json();
      if (d && d.status === "healthy") {
        statusBadge.className = "status-badge online";
        statusText.textContent = "Online";
      } else {
        statusBadge.className = "status-badge offline";
        statusText.textContent = "Offline";
      }
    } catch {
      statusBadge.className = "status-badge offline";
      statusText.textContent = "Offline";
    } finally {
      if (timeoutId) clearTimeout(timeoutId);
    }
  }
  checkHealth();

  // =========================================================================
  // Utilities
  // =========================================================================
  function scrollToBottom() {
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }

  function formatTime() {
    return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }

  /** Convert "13:00" → "1:00 PM", "09:30" → "9:30 AM" */
  function formatTo12h(t) {
    const [h, m] = t.split(":").map(Number);
    const ampm = h < 12 ? "AM" : "PM";
    const hour = h % 12 || 12;
    return `${hour}:${String(m).padStart(2, "0")} ${ampm}`;
  }

  /** Build the assistant avatar element (inline SVG, no external images) */
  function makeAssistantAvatar() {
    const av = document.createElement("div");
    av.className = "assistant-avatar";
    av.setAttribute("aria-hidden", "true");
    // Robot face SVG — matches hero avatar, scaled for 30px circle
    av.innerHTML =
      '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="white"' +
      ' stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
      '<path d="M12 2a4 4 0 0 1 4 4v2H8V6a4 4 0 0 1 4-4z"/>' +
      '<rect x="4" y="8" width="16" height="12" rx="3"/>' +
      '<circle cx="9" cy="14" r="1.5" fill="white" stroke="none"/>' +
      '<circle cx="15" cy="14" r="1.5" fill="white" stroke="none"/>' +
      '</svg>';
    return av;
  }

  function disableOlderChoiceCards() {
    if (!chatMessages) return;
    chatMessages.querySelectorAll(".inline-service-card, .inline-time-card").forEach((card) => {
      card.dataset.locked = "1";
      card.querySelectorAll("button.inline-service-chip, button.inline-time-chip").forEach((btn) => {
        btn.disabled = true;
      });
    });
  }

  /**
   * Safely append a text message bubble.
   * CRITICAL XSS DEFENSE: uses textContent for ALL user/model/API text.
   * Returns { bubble, contentCol } so caller can append extra elements directly under the bubble.
   */
  function appendMessage(sender, text) {
    disableOlderChoiceCards();

    const wrapper = document.createElement("div");
    wrapper.className = `message-wrapper ${sender}`;

    if (sender === "assistant") {
      wrapper.appendChild(makeAssistantAvatar());
    }

    const contentCol = document.createElement("div");
    contentCol.className = "message-content-col";

    const bubble = document.createElement("div");
    bubble.className = "message-bubble";

    const textEl = document.createElement("p");
    textEl.className = "message-text";
    textEl.textContent = text; // Safe — never innerHTML

    const timeEl = document.createElement("span");
    timeEl.className = "message-time";
    timeEl.textContent = formatTime();

    bubble.appendChild(textEl);
    bubble.appendChild(timeEl);
    contentCol.appendChild(bubble);
    wrapper.appendChild(contentCol);
    chatMessages.appendChild(wrapper);

    scrollToBottom();
    return { bubble, contentCol };
  }

  /**
   * Render inline clickable service chips directly under an assistant bubble
   * when driven by backend `ui_hint === "service_choice"`.
   * XSS-safe: textContent only.
   */
  function appendServiceChoiceCard(contentCol, options) {
    if (!contentCol || !Array.isArray(options) || options.length === 0) return;

    const card = document.createElement("div");
    card.className = "inline-service-card";
    card.setAttribute("role", "group");
    card.setAttribute("aria-label", "Choose a service");

    const titleEl = document.createElement("div");
    titleEl.className = "inline-service-title";
    titleEl.textContent = "CHOOSE A SERVICE";
    card.appendChild(titleEl);

    const chipsWrap = document.createElement("div");
    chipsWrap.className = "inline-service-chips";

    options.forEach((serviceName) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "inline-service-chip";
      chip.textContent = String(serviceName); // textContent — XSS safe
      chip.setAttribute("aria-label", `Select ${String(serviceName)}`);

      chip.addEventListener("click", async () => {
        if (chip.disabled || card.dataset.locked === "1") return;
        card.dataset.locked = "1";
        chip.classList.add("selected");
        card.querySelectorAll("button.inline-service-chip").forEach((btn) => {
          btn.disabled = true;
        });
        await sendMessage(String(serviceName));
      });

      chipsWrap.appendChild(chip);
    });

    card.appendChild(chipsWrap);

    const helperEl = document.createElement("div");
    helperEl.className = "inline-service-helper";
    helperEl.textContent = "Tap a service, or type it below.";
    card.appendChild(helperEl);

    contentCol.appendChild(card);
    scrollToBottom();
  }

  /**
   * Render inline clickable time slot chips directly under an assistant bubble
   * when driven by backend `ui_hint === "time_choice"`.
   * XSS-safe: textContent only, no JS time formatting.
   */
  function appendTimeChoiceCard(contentCol, slotPickerData) {
    if (!contentCol || !slotPickerData || !Array.isArray(slotPickerData.slots) || slotPickerData.slots.length === 0) {
      return;
    }

    const card = document.createElement("div");
    card.className = "inline-time-card";
    card.setAttribute("role", "group");
    card.setAttribute("aria-label", "Choose a time slot");

    const headerEl = document.createElement("div");
    headerEl.className = "inline-time-header";

    const titleEl = document.createElement("div");
    titleEl.className = "inline-time-title";
    titleEl.textContent = "CHOOSE A TIME SLOT";

    const metaEl = document.createElement("div");
    metaEl.className = "inline-time-meta";
    const datePart = slotPickerData.date ? String(slotPickerData.date) : "";
    const tzPart = slotPickerData.timezone ? String(slotPickerData.timezone) : "PKT";
    metaEl.textContent = datePart ? `${datePart} · ${tzPart}` : tzPart;

    headerEl.appendChild(titleEl);
    headerEl.appendChild(metaEl);
    card.appendChild(headerEl);

    const gridEl = document.createElement("div");
    gridEl.className = "inline-time-grid";

    slotPickerData.slots.forEach((slot) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "inline-time-chip";

      const displayStr = String(slot.display || slot.start || "");
      const cleanDisp = displayStr.replace(/\s*PKT\s*$/i, "").trim();
      const parts = cleanDisp.split(/\s*[–-]\s*/);
      const startText = parts[0] || String(slot.start || "");
      const endText = parts[1] ? `to ${parts[1]}` : "";

      const startSpan = document.createElement("span");
      startSpan.className = "inline-time-start";
      startSpan.textContent = startText;
      chip.appendChild(startSpan);

      if (endText) {
        const endSpan = document.createElement("span");
        endSpan.className = "inline-time-end";
        endSpan.textContent = endText;
        chip.appendChild(endSpan);
      }

      if (!slot.available) {
        chip.disabled = true;
        chip.classList.add("unavailable");
        chip.setAttribute("aria-label", `${displayStr}, already booked`);
      } else {
        chip.setAttribute("aria-label", `Select ${displayStr}`);
        chip.addEventListener("click", async () => {
          if (chip.disabled || card.dataset.locked === "1") return;
          card.dataset.locked = "1";
          chip.classList.add("selected");
          card.querySelectorAll("button.inline-time-chip").forEach((btn) => {
            btn.disabled = true;
          });
          await sendMessage(String(slot.start || ""), displayStr);
        });
      }

      gridEl.appendChild(chip);
    });

    card.appendChild(gridEl);

    const helperEl = document.createElement("div");
    helperEl.className = "inline-time-helper";
    helperEl.textContent = "Tap a slot, or type a time below. Greyed slots are already booked.";
    card.appendChild(helperEl);

    contentCol.appendChild(card);
    scrollToBottom();
  }

  /**
   * Add a replay button (SVG play icon, no emoji) to an assistant bubble.
   * XSS-safe: button text is a static string, audio data never rendered as HTML.
   */
  function addReplayButton(bubble, audioB64, mime) {
    if (!audioB64) return;
    const btn = document.createElement("button");
    btn.className = "btn-replay";
    btn.type = "button";
    btn.setAttribute("aria-label", "Replay voice response");

    // Inline SVG play icon
    const icon = document.createElement("span");
    icon.setAttribute("aria-hidden", "true");
    icon.innerHTML =
      '<svg width="10" height="10" viewBox="0 0 24 24" fill="currentColor" stroke="none">' +
      '<polygon points="5,3 19,12 5,21"/>' +
      "</svg>";
    btn.appendChild(icon);

    const label = document.createElement("span");
    label.textContent = "Replay";
    btn.appendChild(label);

    btn.addEventListener("click", () => playBase64Audio(audioB64, mime));
    bubble.appendChild(btn);
  }

  /** Play base64 MP3 audio */
  function playBase64Audio(b64, mime) {
    try {
      const audio = new Audio(`data:${mime || "audio/mpeg"};base64,${b64}`);
      audio.play().catch(() => { });
    } catch (_) { }
  }

  /** Fallback: browser speechSynthesis when no audio_base64 */
  function speakFallback(text) {
    if (!window.speechSynthesis || !text) return;
    const utt = new SpeechSynthesisUtterance(text);
    utt.rate = 1.0;
    window.speechSynthesis.speak(utt);
  }

  /**
   * Safely append a booking confirmation card.
   * CRITICAL XSS DEFENSE: all fields set via textContent only.
   */
  function appendBookingCard(booking) {
    if (!booking || !booking.reference_code) return;

    const card = document.createElement("div");
    card.className = "booking-card";

    // Header row
    const header = document.createElement("div");
    header.className = "booking-card-header";

    const title = document.createElement("span");
    title.className = "booking-title";
    title.textContent = "Appointment Confirmed";

    const badge = document.createElement("span");
    badge.className = "booking-ref-badge";
    badge.textContent = booking.reference_code; // textContent — XSS safe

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
      val.textContent = valStr; // textContent — XSS safe

      row.appendChild(lbl);
      row.appendChild(val);
      return row;
    }

    if (booking.service_type) card.appendChild(createRow("Service", booking.service_type));
    if (booking.date) card.appendChild(createRow("Date", booking.date));
    const timeDisplay = booking.time_display || booking.time_slot;
    if (timeDisplay) card.appendChild(createRow("Time", timeDisplay));
    if (booking.rescheduled_from) card.appendChild(createRow("Rescheduled From", booking.rescheduled_from));

    chatMessages.appendChild(card);
    scrollToBottom();
  }

  /** Show/hide typing dots */
  function showTyping(show) {
    typingIndicator.style.display = show ? "flex" : "none";
    if (show) scrollToBottom();
  }

  /** Lock/unlock all inputs during a request */
  function setInputsLocked(locked) {
    messageInput.disabled = locked;
    sendBtn.disabled = locked;
    voiceBtn.disabled = locked;
    if (servicePills) {
      servicePills.querySelectorAll(".service-pill").forEach((pill) => {
        pill.disabled = locked;
      });
    }
  }

  /** User-friendly error messages for HTTP error codes */
  function handleErrorStatus(status, headers) {
    if (status === 429) {
      const retryAfter = (headers && headers.get("Retry-After")) || 5;
      return `You are sending messages too quickly. Please wait ${retryAfter} seconds and try again.`;
    }
    if (status === 400) return "I could not process that input. Please try again.";
    if (status === 422) return "I could not hear that clearly. Please speak again or type your message.";
    return "A server error occurred. Please try again.";
  }

  // =========================================================================
  // Send a text message through /chat
  // =========================================================================
  async function sendMessage(text, displayText, extraPayload) {
    if (!text) return;

    hideHero();
    appendMessage("user", displayText || text);
    setInputsLocked(true);
    showTyping(true);

    try {
      const payload = Object.assign({ message: text }, extraPayload || {});
      if (sessionId) payload.session_id = sessionId;

      const response = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      showTyping(false);

      if (!response.ok) {
        appendMessage("assistant", handleErrorStatus(response.status, response.headers));
        return;
      }

      const data = await response.json();

      if (data.session_id) {
        sessionId = data.session_id;
        sessionStorage.setItem(SESSION_KEY, sessionId);
      }

      const { contentCol } = appendMessage("assistant", data.reply || "");
      if (data.ui_hint === "service_choice" && Array.isArray(data.options) && data.options.length > 0) {
        appendServiceChoiceCard(contentCol, data.options);
      } else if (data.ui_hint === "time_choice" && data.slot_picker && Array.isArray(data.slot_picker.slots)) {
        appendTimeChoiceCard(contentCol, data.slot_picker);
      }
      if (data.booking) appendBookingCard(data.booking);
      escalationBanner.style.display = data.escalated ? "flex" : "none";

    } catch (_) {
      showTyping(false);
      appendMessage("assistant", "Network connection lost. Please check your connection and try again.");
    } finally {
      setInputsLocked(false);
    }
  }

  // =========================================================================
  // Text chat form submit
  // =========================================================================
  if (chatForm) {
    chatForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const rawText = messageInput ? messageInput.value.trim() : "";
      if (!rawText) return;
      messageInput.value = "";
      messageInput.focus();
      await sendMessage(rawText);
    });
  }

  // =========================================================================
  // 5 Service Pills — mark active and start live /chat flow
  // =========================================================================
  if (servicePills) {
    const pillButtons = Array.from(servicePills.querySelectorAll(".service-pill"));
    pillButtons.forEach((pill) => {
      pill.addEventListener("click", async (e) => {
        const targetPill = e.currentTarget || (e.target && e.target.closest(".service-pill"));
        if (!targetPill || targetPill.disabled) return;
        const serviceName = targetPill.getAttribute("data-service");
        if (!serviceName) return;

        pillButtons.forEach((btn) => {
          const isSelected = btn === targetPill;
          btn.classList.toggle("active", isSelected);
          btn.setAttribute("aria-pressed", isSelected ? "true" : "false");
        });

        hideHero();
        await sendMessage(`I'd like to book an appointment for ${serviceName}.`);
      });
    });
  }

  // =========================================================================
  // Quick-action pill handlers
  // =========================================================================
  if (qaBook) {
    qaBook.addEventListener("click", () => {
      if (!messageInput) return;
      messageInput.value = "I want to book an appointment";
      messageInput.focus();
    });
  }

  if (qaCancel) {
    qaCancel.addEventListener("click", () => {
      if (!messageInput) return;
      messageInput.value = "I want to cancel my appointment";
      messageInput.focus();
    });
  }

  if (qaReschedule) {
    qaReschedule.addEventListener("click", () => {
      if (!messageInput) return;
      messageInput.value = "I want to reschedule my appointment";
      messageInput.focus();
    });
  }

  let cachedBookingConfig = null;
  async function loadBookingConfig() {
    if (cachedBookingConfig) return cachedBookingConfig;
    try {
      const r = await fetch("/config", { cache: "no-store" });
      if (r.ok) {
        cachedBookingConfig = await r.json();
        return cachedBookingConfig;
      }
    } catch (_) { }
    return null;
  }

  // Check Slots — toggle the date picker panel
  qaSlots.addEventListener("click", async () => {
    const isOpen = slotPicker.style.display !== "none";
    if (isOpen) {
      slotPicker.style.display = "none";
      qaSlots.classList.remove("active");
      qaSlots.setAttribute("aria-expanded", "false");
    } else {
      const cfg = await loadBookingConfig();
      if (cfg && cfg.min_date) {
        slotDateInput.min = cfg.min_date;
        if (cfg.max_date) slotDateInput.max = cfg.max_date;
        const base = new Date(`${cfg.min_date}T00:00:00`);
        base.setDate(base.getDate() + 1);
        const nextIso = base.toISOString().split("T")[0];
        slotDateInput.value = (cfg.max_date && nextIso > cfg.max_date) ? cfg.min_date : nextIso;
      } else {
        const today = new Date();
        const tomorrow = new Date(today);
        tomorrow.setDate(today.getDate() + 1);
        const toIso = (d) => d.toISOString().split("T")[0];
        slotDateInput.min = toIso(today);
        slotDateInput.value = toIso(tomorrow);
      }

      slotPicker.style.display = "flex";
      qaSlots.classList.add("active");
      qaSlots.setAttribute("aria-expanded", "true");
      slotDateInput.focus();
    }
  });

  // =========================================================================
  // Slot picker — fetch /slots/{date} and render chips
  // =========================================================================
  function resetSlotSelection() {
    selectedCheckSlot = null;
    selectedCheckDate = null;
    if (slotSelectedText) slotSelectedText.textContent = "Select an available slot above.";
    if (slotBookBtn) slotBookBtn.disabled = true;
  }

  function resolveSlotsResponse(responseOk, payload) {
    if (!responseOk || !payload || payload.success !== true) {
      return {
        status: "error",
        message: (payload && payload.message) || "Could not load slots, try again.",
        slots: [],
      };
    }

    const dataObj = payload.data || {};
    if (dataObj.slot_picker && Array.isArray(dataObj.slot_picker.slots)) {
      return {
        status: dataObj.slot_picker.slots.length === 0 ? "empty" : "ok",
        slots: dataObj.slot_picker.slots.map((s) => ({
          start: String(s.start || ""),
          display: String(s.display || s.start || ""),
          available: Boolean(s.available),
        })),
        timezone: String(dataObj.slot_picker.timezone || "PKT"),
      };
    }

    const rawSlots = Array.isArray(dataObj.available_slots)
      ? dataObj.available_slots
      : Array.isArray(dataObj.slots)
        ? dataObj.slots
        : [];

    const normalized = rawSlots
      .map((item) =>
        typeof item === "string"
          ? { start: item, display: formatTo12h(item), available: true }
          : {
              start: item && (item.start || item.time) ? String(item.start || item.time) : "",
              display: item && item.display ? String(item.display) : formatTo12h(item && item.time),
              available: Boolean(item && item.available),
            }
      )
      .filter((item) => item.start);

    if (normalized.length === 0) {
      return { status: "empty", slots: [], timezone: "PKT" };
    }

    return { status: "ok", slots: normalized, timezone: "PKT" };
  }

  slotCheckBtn.addEventListener("click", async () => {
    const dateStr = slotDateInput.value;
    slotChips.textContent = "";
    resetSlotSelection();
    if (slotMetaRow) slotMetaRow.style.display = "none";
    if (slotActionRow) slotActionRow.style.display = "none";

    if (!dateStr) {
      const msg = document.createElement("span");
      msg.className = "slot-info-text";
      msg.textContent = "Please select a date first.";
      slotChips.appendChild(msg);
      return;
    }

    const loadingEl = document.createElement("span");
    loadingEl.className = "slot-info-text";
    loadingEl.textContent = "Loading slots...";
    slotChips.appendChild(loadingEl);

    try {
      const r = await fetch(`/slots/${encodeURIComponent(dateStr)}`, { cache: "no-store" });
      let d = null;
      try {
        d = await r.json();
      } catch (_) { }

      slotChips.textContent = ""; // clear loading msg

      const resolved = resolveSlotsResponse(r.ok, d);

      if (resolved.status === "error") {
        const err = document.createElement("span");
        err.className = "slot-info-text";
        err.textContent = resolved.message;
        slotChips.appendChild(err);
        return;
      }

      if (resolved.status === "empty") {
        const none = document.createElement("span");
        none.className = "slot-info-text";
        none.textContent = "No slots available for this date.";
        slotChips.appendChild(none);
        return;
      }

      const slots = resolved.slots;
      const availableCount = slots.filter((s) => s.available).length;
      if (slotMetaRow && slotSummaryText) {
        slotSummaryText.textContent = `${availableCount} of ${slots.length} slots open · ${resolved.timezone || "PKT"}`;
        slotMetaRow.style.display = "flex";
      }
      if (slotActionRow) slotActionRow.style.display = "flex";

      if (availableCount === 0) {
        const none = document.createElement("span");
        none.className = "slot-info-text";
        none.textContent = "All slots are booked for this date. Please choose another day.";
        slotChips.appendChild(none);
        return;
      }

      selectedCheckDate = dateStr;

      // Render a chip per slot using server display strings (no JS time formatter)
      slots.forEach((slot) => {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.setAttribute("role", "listitem");

        const displayStr = String(slot.display || slot.start || "");
        const cleanDisp = displayStr.replace(/\s*PKT\s*$/i, "").trim();
        const parts = cleanDisp.split(/\s*[–-]\s*/);
        const startText = parts[0] || String(slot.start || "");
        const endText = parts[1] ? `to ${parts[1]}` : "";

        const startSpan = document.createElement("span");
        startSpan.className = "slot-chip-start";
        startSpan.textContent = startText;
        chip.appendChild(startSpan);

        if (endText) {
          const endSpan = document.createElement("span");
          endSpan.className = "slot-chip-end";
          endSpan.textContent = endText;
          chip.appendChild(endSpan);
        }

        if (slot.available) {
          chip.className = "slot-chip";
          chip.setAttribute("aria-pressed", "false");
          chip.setAttribute("aria-label", `Select ${displayStr}`);
          chip.addEventListener("click", () => {
            slotChips.querySelectorAll("button.slot-chip").forEach((btn) => {
              btn.classList.remove("selected");
              if (!btn.disabled) btn.setAttribute("aria-pressed", "false");
            });
            chip.classList.add("selected");
            chip.setAttribute("aria-pressed", "true");
            selectedCheckSlot = slot;
            if (slotSelectedText) slotSelectedText.textContent = `Selected: ${displayStr}`;
            if (slotBookBtn) slotBookBtn.disabled = false;
          });
        } else {
          chip.className = "slot-chip unavailable";
          chip.disabled = true;
          chip.setAttribute("aria-disabled", "true");
          chip.setAttribute("aria-label", `${displayStr}, already booked`);
        }

        slotChips.appendChild(chip);
      });

    } catch (_) {
      slotChips.textContent = "";
      const err = document.createElement("span");
      err.className = "slot-info-text";
      err.textContent = "Network error. Could not load slots.";
      slotChips.appendChild(err);
    }
  });

  if (slotBookBtn) {
    slotBookBtn.addEventListener("click", async () => {
      if (isBookingHandoff || slotBookBtn.disabled || !selectedCheckSlot || !selectedCheckDate) return;
      isBookingHandoff = true;
      slotBookBtn.disabled = true;
      const chosenSlot = selectedCheckSlot;
      const chosenDate = selectedCheckDate;
      try {
        slotPicker.style.display = "none";
        qaSlots.classList.remove("active");
        qaSlots.setAttribute("aria-expanded", "false");
        const label = `${chosenSlot.display} on ${chosenDate}`;
        await sendMessage(`Book ${label}`, label, {
          action: "book_slot",
          date: chosenDate,
          time_slot: chosenSlot.start,
        });
      } finally {
        isBookingHandoff = false;
      }
    });
  }

  // =========================================================================
  // Voice Recording Pipeline
  // =========================================================================
  let mediaRecorder = null;
  let audioChunks = [];
  let recordingTimerInterval = null;
  let recordingSeconds = 0;
  const MAX_RECORDING_SECONDS = 30;

  /** Choose best supported MIME type for recording */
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
    return "";
  }

  function mimeToExt(mime) {
    if (mime.includes("ogg")) return "ogg";
    if (mime.includes("mp4")) return "mp4";
    return "webm";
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
      if (recordingSeconds >= MAX_RECORDING_SECONDS) stopRecording();
    }, 1000);
  }

  function stopRecordingTimer() {
    clearInterval(recordingTimerInterval);
    recordingTimerInterval = null;
    recordingStatus.style.display = "none";
  }

  async function startRecording() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      appendMessage("assistant", "Voice recording is not supported in this browser. Please type your message instead.");
      return;
    }

    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (err) {
      if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
        appendMessage("assistant", "Microphone access was denied. Please allow mic permission in your browser settings. You can still type your messages.");
      } else {
        appendMessage("assistant", "Could not access your microphone. Please check your device settings and try again.");
      }
      return;
    }

    const mimeType = chooseMimeType();
    const options = mimeType ? { mimeType } : {};
    try {
      mediaRecorder = new MediaRecorder(stream, options);
    } catch (_) {
      mediaRecorder = new MediaRecorder(stream);
    }

    audioChunks = [];

    mediaRecorder.addEventListener("dataavailable", (event) => {
      if (event.data && event.data.size > 0) audioChunks.push(event.data);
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
    if (mediaRecorder && mediaRecorder.state !== "inactive") mediaRecorder.stop();
    voiceBtn.classList.remove("recording");
    voiceBtn.setAttribute("aria-label", "Record voice message");
    voiceBtn.title = "Click to record voice message";
  }

  /** Send recorded audio blob to /voice-chat */
  async function sendVoiceBlob(blob, ext) {
    hideHero();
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
        appendMessage("assistant", handleErrorStatus(response.status, response.headers));
        return;
      }

      const data = await response.json();

      if (data.session_id) {
        sessionId = data.session_id;
        sessionStorage.setItem(SESSION_KEY, sessionId);
      }

      // Show transcript as user bubble
      if (data.transcript) appendMessage("user", data.transcript);

      // Show assistant reply + optional replay button
      const replyText = data.reply || "";
      const { bubble, contentCol } = appendMessage("assistant", replyText);
      if (data.ui_hint === "service_choice" && Array.isArray(data.options) && data.options.length > 0) {
        appendServiceChoiceCard(contentCol, data.options);
      } else if (data.ui_hint === "time_choice" && data.slot_picker && Array.isArray(data.slot_picker.slots)) {
        appendTimeChoiceCard(contentCol, data.slot_picker);
      }

      if (data.audio_base64) {
        playBase64Audio(data.audio_base64, data.audio_mime || "audio/mpeg");
        addReplayButton(bubble, data.audio_base64, data.audio_mime || "audio/mpeg");
      } else if (replyText) {
        speakFallback(replyText);
      }

      if (data.booking) appendBookingCard(data.booking);
      escalationBanner.style.display = data.escalated ? "flex" : "none";

    } catch (_) {
      showTyping(false);
      appendMessage("assistant", "Network connection lost. Please check your connection and try again.");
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

});
