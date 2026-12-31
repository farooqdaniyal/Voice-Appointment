/**
 * Apex AI Solutions — Customer Chat UI
 * Voice & Text-Controlled AI Appointment Agent
 * XSS-Safe: textContent only for user/model/API text. Never innerHTML for data.
 * Privacy: phone/email live only in memory for the current session; never persisted to storage.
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
  const statusDot = document.getElementById("statusDot");
  const statusText = document.getElementById("statusText");
  const heroCard = document.getElementById("heroCard");
  const servicePills = document.getElementById("servicePills");
  const centerScroll = document.querySelector(".center-scroll");

  // Quick-action pills
  const qaBook = document.getElementById("qaBook");
  const qaSlots = document.getElementById("qaSlots");
  const qaCancel = document.getElementById("qaCancel");
  const qaReschedule = document.getElementById("qaReschedule");

  // Slot picker + mini calendar
  const slotPicker = document.getElementById("slotPicker");
  const slotDateInput = document.getElementById("slotDateInput");
  const slotCheckBtn = document.getElementById("slotCheckBtn");
  const slotChips = document.getElementById("slotChips");
  const slotMetaRow = document.getElementById("slotMetaRow");
  const slotSummaryText = document.getElementById("slotSummaryText");
  const slotActionRow = document.getElementById("slotActionRow");
  const slotSelectedText = document.getElementById("slotSelectedText");
  const slotBookBtn = document.getElementById("slotBookBtn");
  const calPrevMonth = document.getElementById("calPrevMonth");
  const calNextMonth = document.getElementById("calNextMonth");
  const calMonthLabel = document.getElementById("calMonthLabel");
  const miniCalGrid = document.getElementById("miniCalGrid");

  // Sidebar, drawers & modals
  const leftSidebar = document.getElementById("leftSidebar");
  const rightSummary = document.getElementById("rightSummary");
  const drawerBackdrop = document.getElementById("drawerBackdrop");
  const openLeftDrawer = document.getElementById("openLeftDrawer");
  const closeLeftDrawer = document.getElementById("closeLeftDrawer");
  const openSummaryDrawer = document.getElementById("openSummaryDrawer");
  const closeSummaryDrawer = document.getElementById("closeSummaryDrawer");
  const navChat = document.getElementById("navChat");
  const navManage = document.getElementById("navManage");
  const navServices = document.getElementById("navServices");
  const navHelp = document.getElementById("navHelp");
  const promoExploreBtn = document.getElementById("promoExploreBtn");
  const voiceRepliesToggle = document.getElementById("voiceRepliesToggle");
  const voiceToggleState = document.getElementById("voiceToggleState");
  const servicesModal = document.getElementById("servicesModal");
  const closeServicesModal = document.getElementById("closeServicesModal");
  const servicesModalList = document.getElementById("servicesModalList");
  const helpModal = document.getElementById("helpModal");
  const closeHelpModal = document.getElementById("closeHelpModal");
  const helpWindowText = document.getElementById("helpWindowText");

  // Summary panel refs
  const userSessionPill = document.getElementById("userSessionPill");
  const userPillName = document.getElementById("userPillName");
  const summaryHeaderTitle = document.getElementById("summaryHeaderTitle");
  const summaryHeaderSub = document.getElementById("summaryHeaderSub");
  const summaryStepper = document.getElementById("summaryStepper");
  const summaryServiceName = document.getElementById("summaryServiceName");
  const summaryServiceDesc = document.getElementById("summaryServiceDesc");
  const summaryName = document.getElementById("summaryName");
  const summaryDateLabel = document.getElementById("summaryDateLabel");
  const summaryDate = document.getElementById("summaryDate");
  const summaryTimeLabel = document.getElementById("summaryTimeLabel");
  const summaryTime = document.getElementById("summaryTime");
  const summaryNewDateRow = document.getElementById("summaryNewDateRow");
  const summaryNewDate = document.getElementById("summaryNewDate");
  const summaryNewTimeRow = document.getElementById("summaryNewTimeRow");
  const summaryNewTime = document.getElementById("summaryNewTime");
  const summaryPhone = document.getElementById("summaryPhone");
  const summaryEmail = document.getElementById("summaryEmail");
  const summaryConfirmBtn = document.getElementById("summaryConfirmBtn");

  // =========================================================================
  // Session state (only session_id stored; never PII)
  // =========================================================================
  const SESSION_KEY = "appointment_agent_session_id";
  let sessionId = sessionStorage.getItem(SESSION_KEY) || null;
  let currentAudio = null;
  let voiceRepliesEnabled = true;
  let selectedCheckSlot = null;
  let selectedCheckDate = null;
  let isBookingHandoff = false;
  let isConfirmSubmitting = false;
  let isSendingChat = false;
  let latestChatReqId = 0;
  let cachedBookingConfig = null;
  let calViewYear = null;
  let calViewMonth = null; // 0-indexed

  // =========================================================================
  // Config & Health
  // =========================================================================
  async function loadBookingConfig() {
    if (cachedBookingConfig) return cachedBookingConfig;
    try {
      const r = await fetch("/config", { cache: "no-store" });
      if (r.ok) {
        cachedBookingConfig = await r.json();
        populateServicesModal(cachedBookingConfig.services || []);
        if (helpWindowText && cachedBookingConfig.booking_window_days) {
          helpWindowText.textContent = `Appointments can be booked from ${cachedBookingConfig.min_date} up to ${cachedBookingConfig.max_date} (${cachedBookingConfig.booking_window_days} days ahead, PKT).`;
        }
        return cachedBookingConfig;
      }
    } catch (_) { }
    return null;
  }

  function getServiceDescription(name) {
    if (cachedBookingConfig && Array.isArray(cachedBookingConfig.services)) {
      const match = cachedBookingConfig.services.find((s) => s.name === name);
      if (match && match.description) return match.description;
    }
    return "Selected service for your appointment.";
  }

  async function checkHealth() {
    try {
      const res = await fetch("/health");
      if (!res.ok) throw new Error("Unhealthy");
      const data = await res.json();
      if (data.status === "healthy") {
        statusDot.className = data.degraded ? "status-dot degraded" : "status-dot";
        statusText.textContent = data.degraded ? "Degraded" : "Online";
      } else {
        statusDot.className = "status-dot degraded";
        statusText.textContent = "Degraded";
      }
    } catch (_) {
      statusDot.className = "status-dot offline";
      statusText.textContent = "Offline";
    }
  }
  checkHealth();
  loadBookingConfig();

  // =========================================================================
  // Drawers & Modals (Focus Trap + Esc + aria-expanded)
  // =========================================================================
  let lastFocusedBeforeOverlay = null;

  function closeAllOverlays() {
    if (leftSidebar) leftSidebar.classList.remove("open");
    if (rightSummary) rightSummary.classList.remove("open");
    if (openLeftDrawer) openLeftDrawer.setAttribute("aria-expanded", "false");
    if (openSummaryDrawer) openSummaryDrawer.setAttribute("aria-expanded", "false");
    if (drawerBackdrop) drawerBackdrop.hidden = true;
    if (servicesModal) servicesModal.hidden = true;
    if (helpModal) helpModal.hidden = true;
    if (lastFocusedBeforeOverlay && typeof lastFocusedBeforeOverlay.focus === "function") {
      lastFocusedBeforeOverlay.focus();
      lastFocusedBeforeOverlay = null;
    }
  }

  function trapKeydown(container, event) {
    if (event.key === "Escape") {
      event.preventDefault();
      closeAllOverlays();
      return;
    }
    if (event.key !== "Tab" || !container) return;
    const focusables = Array.from(
      container.querySelectorAll('button:not([disabled]), input:not([disabled]), [tabindex]:not([tabindex="-1"])')
    ).filter((el) => el.offsetParent !== null);
    if (focusables.length === 0) return;
    const first = focusables[0];
    const last = focusables[focusables.length - 1];
    if (event.shiftKey && document.activeElement === first) {
      event.preventDefault();
      last.focus();
    } else if (!event.shiftKey && document.activeElement === last) {
      event.preventDefault();
      first.focus();
    }
  }

  if (openLeftDrawer && leftSidebar) {
    openLeftDrawer.addEventListener("click", () => {
      lastFocusedBeforeOverlay = openLeftDrawer;
      closeAllOverlays();
      leftSidebar.classList.add("open");
      openLeftDrawer.setAttribute("aria-expanded", "true");
      if (drawerBackdrop) drawerBackdrop.hidden = false;
      if (closeLeftDrawer) closeLeftDrawer.focus();
    });
    leftSidebar.addEventListener("keydown", (e) => {
      if (leftSidebar.classList.contains("open")) trapKeydown(leftSidebar, e);
    });
  }

  if (closeLeftDrawer) closeLeftDrawer.addEventListener("click", closeAllOverlays);

  if (openSummaryDrawer && rightSummary) {
    openSummaryDrawer.addEventListener("click", () => {
      lastFocusedBeforeOverlay = openSummaryDrawer;
      closeAllOverlays();
      rightSummary.classList.add("open");
      openSummaryDrawer.setAttribute("aria-expanded", "true");
      if (drawerBackdrop) drawerBackdrop.hidden = false;
      if (closeSummaryDrawer) closeSummaryDrawer.focus();
    });
    rightSummary.addEventListener("keydown", (e) => {
      if (rightSummary.classList.contains("open")) trapKeydown(rightSummary, e);
    });
  }

  if (closeSummaryDrawer) closeSummaryDrawer.addEventListener("click", closeAllOverlays);
  if (drawerBackdrop) drawerBackdrop.addEventListener("click", closeAllOverlays);

  const desktopMq = window.matchMedia("(min-width: 1201px)");
  const handleBreakpointChange = (e) => {
    if (e.matches) closeAllOverlays();
  };
  if (typeof desktopMq.addEventListener === "function") {
    desktopMq.addEventListener("change", handleBreakpointChange);
  }
  window.addEventListener("resize", () => {
    if (window.innerWidth > 1200 && ((leftSidebar && leftSidebar.classList.contains("open")) || (rightSummary && rightSummary.classList.contains("open")))) {
      closeAllOverlays();
    }
  });

  function openModal(modalEl, triggerEl) {
    if (!modalEl) return;
    lastFocusedBeforeOverlay = triggerEl || document.activeElement;
    closeAllOverlays();
    modalEl.hidden = false;
    const closeBtn = modalEl.querySelector(".drawer-close-btn");
    if (closeBtn) closeBtn.focus();
  }

  if (servicesModal) {
    servicesModal.addEventListener("keydown", (e) => trapKeydown(servicesModal, e));
    servicesModal.addEventListener("click", (e) => {
      if (e.target === servicesModal) closeAllOverlays();
    });
  }
  if (helpModal) {
    helpModal.addEventListener("keydown", (e) => trapKeydown(helpModal, e));
    helpModal.addEventListener("click", (e) => {
      if (e.target === helpModal) closeAllOverlays();
    });
  }
  if (closeServicesModal) closeServicesModal.addEventListener("click", closeAllOverlays);
  if (closeHelpModal) closeHelpModal.addEventListener("click", closeAllOverlays);

  function populateServicesModal(services) {
    if (!servicesModalList) return;
    servicesModalList.textContent = "";
    const list = Array.isArray(services) && services.length > 0
      ? services
      : Array.from(document.querySelectorAll(".service-pill")).map((el) => ({
          name: el.getAttribute("data-service"),
          description: "",
        }));
    list.forEach((svc) => {
      if (!svc || !svc.name) return;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "modal-service-btn";
      btn.setAttribute("data-modal-service", String(svc.name));

      const title = document.createElement("strong");
      title.textContent = String(svc.name);
      btn.appendChild(title);

      if (svc.description) {
        const desc = document.createElement("span");
        desc.textContent = String(svc.description);
        btn.appendChild(desc);
      }

      btn.addEventListener("click", async () => {
        closeAllOverlays();
        await sendMessage(`I'd like to book an appointment for ${String(svc.name)}.`);
      });
      servicesModalList.appendChild(btn);
    });
  }
  populateServicesModal([]);

  // Sidebar navigation handlers
  function setActiveNav(btn) {
    [navChat, navManage, navServices, navHelp].forEach((n) => {
      if (!n) return;
      n.classList.toggle("active", n === btn);
      if (n === btn) n.setAttribute("aria-current", "page");
      else n.removeAttribute("aria-current");
    });
  }

  if (navChat) {
    navChat.addEventListener("click", () => {
      setActiveNav(navChat);
      closeAllOverlays();
      if (messageInput) messageInput.focus();
    });
  }

  if (navManage) {
    navManage.addEventListener("click", async () => {
      if (isSendingChat) return;
      setActiveNav(navManage);
      closeAllOverlays();
      prepareFlowSwitchUI(qaReschedule);
      await sendMessage("I want to reschedule or cancel my appointment");
    });
  }

  if (navServices) {
    navServices.addEventListener("click", async () => {
      setActiveNav(navServices);
      await loadBookingConfig();
      openModal(servicesModal, navServices);
    });
  }

  if (promoExploreBtn) {
    promoExploreBtn.addEventListener("click", async () => {
      await loadBookingConfig();
      openModal(servicesModal, promoExploreBtn);
    });
  }

  if (navHelp) {
    navHelp.addEventListener("click", async () => {
      setActiveNav(navHelp);
      await loadBookingConfig();
      openModal(helpModal, navHelp);
    });
  }

  if (voiceRepliesToggle) {
    voiceRepliesToggle.addEventListener("click", () => {
      voiceRepliesEnabled = !voiceRepliesEnabled;
      voiceRepliesToggle.setAttribute("aria-pressed", voiceRepliesEnabled ? "true" : "false");
      if (voiceToggleState) voiceToggleState.textContent = voiceRepliesEnabled ? "On" : "Off";
      if (!voiceRepliesEnabled) {
        if (currentAudio) {
          currentAudio.pause();
          currentAudio = null;
        }
        if ("speechSynthesis" in window) window.speechSynthesis.cancel();
      }
    });
  }

  // =========================================================================
  // Helpers
  // =========================================================================
  function formatTime() {
    return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  }

  function formatTo12h(time24) {
    if (!time24 || !time24.includes(":")) return time24;
    const [hStr, mStr] = time24.split(":");
    const h = parseInt(hStr, 10);
    const suffix = h >= 12 ? "PM" : "AM";
    const h12 = h % 12 || 12;
    return `${h12}:${mStr} ${suffix}`;
  }

  function scrollToBottom() {
    if (centerScroll) {
      centerScroll.scrollTop = centerScroll.scrollHeight;
    }
  }

  function hideHero() {
    if (heroCard && heroCard.style.display !== "none") {
      heroCard.style.display = "none";
      heroCard.setAttribute("aria-hidden", "true");
    }
  }

  let isSummaryReadyToConfirm = false;

  function setInputsLocked(locked) {
    if (messageInput) messageInput.disabled = locked;
    if (sendBtn) sendBtn.disabled = locked;
    if (voiceBtn) voiceBtn.disabled = locked;
    if (servicePills) {
      servicePills.querySelectorAll("button.service-pill").forEach((btn) => {
        btn.disabled = locked;
      });
    }
    if (summaryConfirmBtn) {
      summaryConfirmBtn.disabled = locked || !isSummaryReadyToConfirm || isConfirmSubmitting;
    }
    if (chatMessages) {
      chatMessages.querySelectorAll(".inline-service-card, .inline-time-card, .inline-date-card").forEach((card) => {
        if (card.dataset.locked === "1") return;
        card.querySelectorAll("button.inline-service-chip, button.inline-time-chip, button.inline-date-pill, button.inline-change-date-btn").forEach((btn) => {
          if (btn.classList.contains("unavailable")) {
            btn.disabled = true;
          } else {
            btn.disabled = locked;
          }
        });
      });
    }
  }

  function showTyping(show) {
    typingIndicator.style.display = show ? "flex" : "none";
    typingIndicator.setAttribute("aria-hidden", show ? "false" : "true");
    if (show) scrollToBottom();
  }

  function playBase64Audio(b64, mime) {
    if (!b64 || !voiceRepliesEnabled) return;
    try {
      if (currentAudio) {
        currentAudio.pause();
        currentAudio = null;
      }
      const audio = new Audio(`data:${mime || "audio/mpeg"};base64,${b64}`);
      currentAudio = audio;
      audio.play().catch(() => { });
    } catch (_) { }
  }

  function speakFallback(text) {
    if (!voiceRepliesEnabled) return;
    if (!("speechSynthesis" in window) || !text) return;
    try {
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      utter.rate = 1.0;
      window.speechSynthesis.speak(utter);
    } catch (_) { }
  }

  function disableOlderChoiceCards() {
    if (!chatMessages) return;
    chatMessages.querySelectorAll(".inline-service-card, .inline-time-card, .inline-date-card").forEach((card) => {
      card.dataset.locked = "1";
      card.querySelectorAll("button.inline-service-chip, button.inline-time-chip, button.inline-date-pill, button.inline-change-date-btn").forEach((btn) => {
        btn.disabled = true;
      });
    });
  }

  // =========================================================================
  // Booking Summary Panel Updater (Session-only, never persisted)
  // =========================================================================
  function setSummaryField(el, val) {
    if (!el) return;
    if (val) {
      el.textContent = String(val);
      el.classList.remove("waiting");
    } else {
      el.textContent = "Waiting for you";
      el.classList.add("waiting");
    }
  }

  function updateBookingSummaryPanel(bs) {
    const state = bs || {};
    const stepStr = String(state.step || "idle").toLowerCase();
    const isIdle = stepStr === "idle";
    const mode = isIdle ? "book" : String(state.mode || "book").toLowerCase();
    const isModify = mode === "reschedule" || mode === "cancel";

    const cleanName = state.name ? String(state.name).trim() : "";
    const hasName = Boolean(cleanName);
    if (userPillName) userPillName.textContent = hasName ? cleanName : "";
    if (userSessionPill) userSessionPill.hidden = !hasName;

    if (summaryHeaderTitle) {
      summaryHeaderTitle.textContent =
        mode === "reschedule"
          ? "Reschedule appointment"
          : mode === "cancel"
            ? "Cancel appointment"
            : "Booking Summary";
    }
    if (summaryHeaderSub) {
      summaryHeaderSub.textContent = isModify ? "Verification & update" : "Live appointment progress";
    }

    if (summaryServiceName) {
      summaryServiceName.textContent = state.service ? String(state.service) : "Waiting for you";
    }
    if (summaryServiceDesc) {
      summaryServiceDesc.textContent = state.service
        ? getServiceDescription(state.service)
        : isModify
          ? "Verify your appointment to view details."
          : "Choose a service to begin your booking.";
    }

    if (summaryDateLabel) summaryDateLabel.textContent = isModify ? "Current date" : "Date";
    if (summaryTimeLabel) summaryTimeLabel.textContent = isModify ? "Current time (PKT)" : "Time (PKT)";

    if (summaryNewDateRow) summaryNewDateRow.style.display = mode === "reschedule" ? "flex" : "none";
    if (summaryNewTimeRow) summaryNewTimeRow.style.display = mode === "reschedule" ? "flex" : "none";

    setSummaryField(summaryName, state.name);
    setSummaryField(summaryDate, state.date);
    setSummaryField(summaryTime, state.time_display || state.time_slot);
    setSummaryField(summaryNewDate, state.new_date);
    setSummaryField(summaryNewTime, state.new_time_display || state.new_time_slot);
    setSummaryField(summaryPhone, state.phone_masked || state.phone);
    setSummaryField(summaryEmail, state.email_masked || state.email);

    // Mode-specific stepper
    const stepLabels =
      mode === "reschedule"
        ? ["Find", "Verify", "New time", "Confirm"]
        : mode === "cancel"
          ? ["Find", "Verify", "Confirm"]
          : ["Service", "Date & Time", "Contact", "Confirm"];

    let currentIdx = 0;
    let allDone = false;
    if (stepStr === "done") {
      allDone = true;
      currentIdx = stepLabels.length;
    } else if (mode === "reschedule") {
      if (stepStr === "confirm") currentIdx = 3;
      else if (stepStr === "new_datetime") currentIdx = 2;
      else if (stepStr === "verify") currentIdx = 1;
      else currentIdx = 0;
    } else if (mode === "cancel") {
      if (stepStr === "confirm") currentIdx = 2;
      else if (stepStr === "verify") currentIdx = 1;
      else currentIdx = 0;
    } else {
      if (stepStr === "confirm" || stepStr === "confirmation") currentIdx = 3;
      else if (stepStr === "phone" || stepStr === "email") currentIdx = 2;
      else if (stepStr === "date" || stepStr === "time") currentIdx = 1;
      else currentIdx = 0;
    }

    if (stepStr === "name" || stepStr === "service") {
      if (chatMessages) {
        chatMessages.querySelectorAll(".inline-time-card").forEach((c) => c.remove());
      }
      if (slotPicker && slotPicker.style.display !== "none") {
        slotPicker.style.display = "none";
        if (qaSlots) qaSlots.setAttribute("aria-expanded", "false");
      }
    }

    if (summaryStepper) {
      summaryStepper.style.gridTemplateColumns = `repeat(${stepLabels.length}, minmax(0, 1fr))`;
      summaryStepper.textContent = "";
      stepLabels.forEach((lbl, idx) => {
        const item = document.createElement("div");
        item.className = "stepper-item";
        item.setAttribute("data-step-idx", String(idx));
        const circle = document.createElement("span");
        circle.className = "stepper-circle";
        if (allDone || idx < currentIdx) {
          item.classList.add("done");
          circle.textContent = "✓";
        } else {
          circle.textContent = String(idx + 1);
          if (idx === currentIdx) item.classList.add("active");
        }
        const labelEl = document.createElement("span");
        labelEl.className = "stepper-label";
        labelEl.textContent = lbl;
        item.appendChild(circle);
        item.appendChild(labelEl);
        summaryStepper.appendChild(item);
      });
    }

    let allReady = false;
    if (mode === "reschedule") {
      allReady = Boolean(
        state.pending_confirmation &&
        stepStr === "confirm" &&
        state.reference_code &&
        state.new_date &&
        (state.new_time_slot || state.new_time_display)
      );
    } else if (mode === "cancel") {
      allReady = Boolean(state.pending_confirmation && stepStr === "confirm" && state.reference_code);
    } else {
      allReady = Boolean(
        state.pending_confirmation &&
        state.name &&
        state.service &&
        state.date &&
        state.time_slot &&
        state.phone &&
        state.email
      );
    }

    isSummaryReadyToConfirm = Boolean(allReady);

    if (summaryConfirmBtn) {
      summaryConfirmBtn.textContent =
        mode === "reschedule"
          ? "Confirm reschedule"
          : mode === "cancel"
            ? "Confirm cancellation"
            : "Confirm Appointment";
      summaryConfirmBtn.disabled = !allReady || isConfirmSubmitting || isSendingChat;
    }
  }

  if (summaryConfirmBtn) {
    summaryConfirmBtn.addEventListener("click", async () => {
      if (summaryConfirmBtn.disabled || isConfirmSubmitting || isSendingChat) return;
      isConfirmSubmitting = true;
      summaryConfirmBtn.disabled = true;
      try {
        await sendMessage("yes");
      } finally {
        isConfirmSubmitting = false;
        if (summaryConfirmBtn) {
          summaryConfirmBtn.disabled = !isSummaryReadyToConfirm || isSendingChat;
        }
      }
    });
  }

  // =========================================================================
  // Message Rendering (XSS-safe textContent only)
  // =========================================================================
  function appendMessage(sender, text, opts) {
    if (sender === "assistant" && !(opts && opts.isError)) {
      disableOlderChoiceCards();
    }

    const wrapper = document.createElement("div");
    wrapper.className = `message-wrapper ${sender}`;

    if (sender === "assistant") {
      const av = document.createElement("div");
      av.className = "assistant-avatar";
      av.setAttribute("aria-hidden", "true");
      av.textContent = "A";
      wrapper.appendChild(av);
    }

    const contentCol = document.createElement("div");
    contentCol.className = "message-content-col";

    const bubble = document.createElement("div");
    bubble.className = "message-bubble";

    if (sender === "user") {
      const topRow = document.createElement("div");
      topRow.className = "user-bubble-top";

      const uIcon = document.createElement("span");
      uIcon.className = "user-msg-icon";
      uIcon.setAttribute("aria-hidden", "true");
      uIcon.innerHTML =
        '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">' +
        '<path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/></svg>';

      const textEl = document.createElement("p");
      textEl.className = "message-text";
      textEl.textContent = text;

      topRow.appendChild(uIcon);
      topRow.appendChild(textEl);
      bubble.appendChild(topRow);
    } else {
      const textEl = document.createElement("p");
      textEl.className = "message-text";
      textEl.textContent = text;
      bubble.appendChild(textEl);
    }

    const timeEl = document.createElement("span");
    timeEl.className = "message-time";
    timeEl.textContent = formatTime();
    bubble.appendChild(timeEl);

    contentCol.appendChild(bubble);
    wrapper.appendChild(contentCol);
    chatMessages.appendChild(wrapper);

    scrollToBottom();
    return { bubble, contentCol };
  }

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
      chip.textContent = String(serviceName);
      chip.setAttribute("aria-label", `Select ${String(serviceName)}`);

      chip.addEventListener("click", async () => {
        if (isSendingChat || chip.disabled || card.dataset.locked === "1") return;
        chip.classList.add("selected");
        const ok = await sendMessage(String(serviceName));
        if (!ok) {
          delete card.dataset.locked;
          chip.classList.remove("selected");
        }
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

  function buildSlotHelperText(slots) {
    const list = Array.isArray(slots) ? slots : [];
    const hasPast = list.some((s) => !s.available && s.reason === "past");
    const hasBooked = list.some((s) => !s.available && (s.reason === "booked" || !s.reason));
    if (hasPast && hasBooked) {
      return "Tap a slot, or type a time below. Greyed slots are unavailable (passed or already booked).";
    }
    if (hasPast) {
      return "Tap a slot, or type a time below. Greyed slots have already passed.";
    }
    if (hasBooked) {
      return "Tap a slot, or type a time below. Greyed slots are already booked.";
    }
    return "Tap a slot, or type a time below.";
  }

  function renderDatePillsRow(parentEl, dateOptions, selectedDate, cardEl) {
    if (!Array.isArray(dateOptions) || dateOptions.length === 0) return;
    const row = document.createElement("div");
    row.className = "inline-date-pills";
    row.setAttribute("role", "group");
    row.setAttribute("aria-label", "Quick date options");

    dateOptions.slice(0, 5).forEach((opt) => {
      if (!opt || !opt.date) return;
      const pill = document.createElement("button");
      pill.type = "button";
      pill.className = "inline-date-pill";
      const labelText = String(opt.label || opt.date);
      pill.textContent = labelText;
      pill.setAttribute("aria-label", `Select ${labelText}`);
      if (selectedDate && opt.date === selectedDate) {
        pill.classList.add("selected");
        pill.setAttribute("aria-pressed", "true");
      } else {
        pill.setAttribute("aria-pressed", "false");
      }
      pill.addEventListener("click", async () => {
        if (isSendingChat || pill.disabled || (cardEl && cardEl.dataset.locked === "1")) return;
        pill.classList.add("selected");
        const ok = await sendMessage(String(opt.date), labelText);
        if (!ok) {
          if (cardEl) delete cardEl.dataset.locked;
          if (!selectedDate || opt.date !== selectedDate) {
            pill.classList.remove("selected");
          }
        }
      });
      row.appendChild(pill);
    });

    parentEl.appendChild(row);
  }

  function appendDateChoiceCard(contentCol, dateOptions) {
    if (!contentCol || !Array.isArray(dateOptions) || dateOptions.length === 0) return;
    const card = document.createElement("div");
    card.className = "inline-date-card";
    card.setAttribute("role", "group");
    card.setAttribute("aria-label", "Choose a date");

    const titleEl = document.createElement("div");
    titleEl.className = "inline-date-title";
    titleEl.textContent = "CHOOSE A DATE";
    card.appendChild(titleEl);

    renderDatePillsRow(card, dateOptions, null, card);

    const helperEl = document.createElement("div");
    helperEl.className = "inline-date-helper";
    helperEl.textContent = "Tap an open date, or type any date below.";
    card.appendChild(helperEl);

    contentCol.appendChild(card);
    scrollToBottom();
  }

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

    const headerRight = document.createElement("div");
    headerRight.className = "inline-time-header-right";

    const metaEl = document.createElement("div");
    metaEl.className = "inline-time-meta";
    const tzPart = slotPickerData.timezone ? String(slotPickerData.timezone) : "PKT";
    if (slotPickerData.header_display) {
      metaEl.textContent = String(slotPickerData.header_display);
    } else if (slotPickerData.date_human) {
      metaEl.textContent = `${String(slotPickerData.date_human)} · ${tzPart}`;
    } else {
      const datePart = slotPickerData.date ? String(slotPickerData.date) : "";
      metaEl.textContent = datePart ? `${datePart} · ${tzPart}` : tzPart;
    }

    const changeDateBtn = document.createElement("button");
    changeDateBtn.type = "button";
    changeDateBtn.className = "inline-change-date-btn";
    changeDateBtn.textContent = "Change date";
    changeDateBtn.setAttribute("aria-label", "Change date");
    changeDateBtn.addEventListener("click", async () => {
      if (isSendingChat || changeDateBtn.disabled || card.dataset.locked === "1") return;
      const ok = await sendMessage("change date");
      if (!ok) {
        delete card.dataset.locked;
      }
    });

    headerRight.appendChild(metaEl);
    headerRight.appendChild(changeDateBtn);

    headerEl.appendChild(titleEl);
    headerEl.appendChild(headerRight);
    card.appendChild(headerEl);

    if (Array.isArray(slotPickerData.date_options) && slotPickerData.date_options.length > 0) {
      renderDatePillsRow(card, slotPickerData.date_options, slotPickerData.date || null, card);
    }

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
        if (slot.reason === "past") {
          chip.classList.add("unavailable", "past");
          chip.setAttribute("aria-label", `${displayStr}, already passed`);
        } else {
          chip.classList.add("unavailable", "booked");
          chip.setAttribute("aria-label", `${displayStr}, already booked`);
        }
      } else {
        chip.setAttribute("aria-label", `Select ${displayStr}`);
        chip.addEventListener("click", async () => {
          if (isSendingChat || chip.disabled || card.dataset.locked === "1") return;
          chip.classList.add("selected");
          const ok = await sendMessage(String(slot.start || ""), displayStr, {
            action: "select_slot",
            date: slotPickerData.date || undefined,
            time_slot: String(slot.start || ""),
          });
          if (!ok) {
            delete card.dataset.locked;
            chip.classList.remove("selected");
          }
        });
      }

      gridEl.appendChild(chip);
    });

    card.appendChild(gridEl);

    const helperEl = document.createElement("div");
    helperEl.className = "inline-time-helper";
    helperEl.textContent = buildSlotHelperText(slotPickerData.slots);
    card.appendChild(helperEl);

    contentCol.appendChild(card);
    scrollToBottom();
  }

  function addReplayButton(bubble, audioB64, mime) {
    if (!audioB64) return;
    const btn = document.createElement("button");
    btn.className = "btn-replay";
    btn.type = "button";
    btn.setAttribute("aria-label", "Replay voice response");
    btn.textContent = "Replay";
    btn.addEventListener("click", () => {
      const prev = voiceRepliesEnabled;
      voiceRepliesEnabled = true;
      playBase64Audio(audioB64, mime);
      voiceRepliesEnabled = prev;
    });
    bubble.appendChild(btn);
  }

  function appendBookingCard(booking) {
    if (!booking || !booking.reference_code) return;

    const card = document.createElement("div");
    card.className = "booking-card";
    card.setAttribute("role", "region");
    card.setAttribute("aria-label", "Appointment Confirmation");

    const hdr = document.createElement("div");
    hdr.className = "booking-card-header";
    hdr.textContent = "Appointment Confirmed";
    card.appendChild(hdr);

    const timeDisplay = booking.time_display || booking.time_slot;
    const rows = [
      ["Reference", booking.reference_code],
      ["Service", booking.service_type],
      ["Date", booking.date],
      ["Time", timeDisplay],
    ];
    if (booking.customer_name) rows.push(["Name", booking.customer_name]);
    if (booking.customer_phone_masked) rows.push(["Phone", booking.customer_phone_masked]);

    rows.forEach(([label, value]) => {
      const row = document.createElement("div");
      row.className = "booking-card-row";
      const lblEl = document.createElement("span");
      lblEl.className = "booking-card-label";
      lblEl.textContent = label;
      const valEl = document.createElement("span");
      valEl.className = "booking-card-value";
      valEl.textContent = value;
      row.appendChild(lblEl);
      row.appendChild(valEl);
      card.appendChild(row);
    });

    chatMessages.appendChild(card);
    scrollToBottom();
  }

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
    if (!text || isSendingChat) return false;
    isSendingChat = true;
    const reqId = ++latestChatReqId;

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

      if (reqId !== latestChatReqId) return false;

      if (!response.ok) {
        appendMessage("assistant", handleErrorStatus(response.status, response.headers), { isError: true });
        return false;
      }

      const data = await response.json();
      if (reqId !== latestChatReqId) return false;

      if (data.session_id) {
        sessionId = data.session_id;
        sessionStorage.setItem(SESSION_KEY, sessionId);
      }

      const { contentCol } = appendMessage("assistant", data.reply || "");
      if (data.ui_hint === "service_choice" && Array.isArray(data.options) && data.options.length > 0) {
        appendServiceChoiceCard(contentCol, data.options);
      } else if (data.ui_hint === "time_choice" && data.slot_picker && Array.isArray(data.slot_picker.slots)) {
        appendTimeChoiceCard(contentCol, data.slot_picker);
      } else if (data.ui_hint === "date_choice" && Array.isArray(data.date_options) && data.date_options.length > 0) {
        appendDateChoiceCard(contentCol, data.date_options);
      }
      if (data.booking) appendBookingCard(data.booking);
      if (data.booking_state) updateBookingSummaryPanel(data.booking_state);
      escalationBanner.style.display = data.escalated ? "flex" : "none";
      return true;

    } catch (_) {
      showTyping(false);
      appendMessage("assistant", "Network connection lost. Please check your connection and try again.", { isError: true });
      return false;
    } finally {
      isSendingChat = false;
      setInputsLocked(false);
    }
  }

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
  // 5 Service Cards — mark active and start live /chat flow
  // =========================================================================
  if (servicePills) {
    const pillButtons = Array.from(servicePills.querySelectorAll(".service-pill"));
    pillButtons.forEach((pill) => {
      pill.addEventListener("click", async (e) => {
        if (isSendingChat) return;
        const targetPill = e.currentTarget || (e.target && e.target.closest(".service-pill"));
        if (!targetPill || targetPill.disabled) return;
        const serviceName = targetPill.getAttribute("data-service");
        if (!serviceName) return;

        pillButtons.forEach((btn) => {
          const isSelected = btn === targetPill;
          btn.classList.toggle("active", isSelected);
          btn.setAttribute("aria-pressed", isSelected ? "true" : "false");
        });

        prepareFlowSwitchUI(qaBook);
        await sendMessage(`I'd like to book an appointment for ${serviceName}.`);
      });
    });
  }

  // =========================================================================
  // Quick-action pill handlers
  // =========================================================================
  function setActiveQuickAction(activeBtn) {
    [qaBook, qaSlots, qaReschedule, qaCancel].forEach((btn) => {
      if (!btn) return;
      const isSelected = btn === activeBtn;
      btn.classList.toggle("active", isSelected);
      btn.classList.toggle("qa-primary", isSelected);
      btn.setAttribute("aria-pressed", isSelected ? "true" : "false");
    });
  }

  function prepareFlowSwitchUI(activeBtn) {
    setActiveQuickAction(activeBtn);
    disableOlderChoiceCards();
    if (chatMessages) {
      chatMessages.querySelectorAll(".inline-service-card, .inline-time-card").forEach((card) => {
        card.remove();
      });
    }
    if (slotPicker && slotPicker.style.display !== "none") {
      slotPicker.style.display = "none";
      if (qaSlots) qaSlots.setAttribute("aria-expanded", "false");
    }
    resetSlotSelection();
    updateBookingSummaryPanel(null);
  }

  if (qaBook) {
    qaBook.addEventListener("click", async () => {
      if (isSendingChat) return;
      prepareFlowSwitchUI(qaBook);
      await sendMessage("I want to book an appointment");
    });
  }

  if (qaCancel) {
    qaCancel.addEventListener("click", async () => {
      if (isSendingChat) return;
      prepareFlowSwitchUI(qaCancel);
      await sendMessage("I want to cancel my appointment");
    });
  }

  if (qaReschedule) {
    qaReschedule.addEventListener("click", async () => {
      if (isSendingChat) return;
      prepareFlowSwitchUI(qaReschedule);
      await sendMessage("I want to reschedule my appointment");
    });
  }

  // =========================================================================
  // Mini Calendar + Check Slots Panel
  // =========================================================================
  function renderMiniCalendar(minIso, maxIso, selectedIso) {
    if (!miniCalGrid || !calMonthLabel) return;
    if (calViewYear === null || calViewMonth === null) {
      const ref = selectedIso || minIso;
      const parts = ref ? ref.split("-") : [];
      if (parts.length === 3) {
        calViewYear = parseInt(parts[0], 10);
        calViewMonth = parseInt(parts[1], 10) - 1;
      } else {
        const now = new Date();
        calViewYear = now.getFullYear();
        calViewMonth = now.getMonth();
      }
    }

    const monthDate = new Date(calViewYear, calViewMonth, 1);
    calMonthLabel.textContent = monthDate.toLocaleString("en-US", { month: "long", year: "numeric" });

    // Disable prev/next month arrows outside min/max bounds
    const minYM = minIso ? minIso.slice(0, 7) : null;
    const maxYM = maxIso ? maxIso.slice(0, 7) : null;
    const curYM = `${calViewYear}-${String(calViewMonth + 1).padStart(2, "0")}`;
    if (calPrevMonth) calPrevMonth.disabled = Boolean(minYM && curYM <= minYM);
    if (calNextMonth) calNextMonth.disabled = Boolean(maxYM && curYM >= maxYM);

    miniCalGrid.textContent = "";
    const firstDow = monthDate.getDay();
    const daysInMonth = new Date(calViewYear, calViewMonth + 1, 0).getDate();

    for (let i = 0; i < firstDow; i++) {
      const empty = document.createElement("span");
      miniCalGrid.appendChild(empty);
    }

    for (let d = 1; d <= daysInMonth; d++) {
      const iso = `${calViewYear}-${String(calViewMonth + 1).padStart(2, "0")}-${String(d).padStart(2, "0")}`;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "mini-cal-day";
      btn.textContent = String(d);
      btn.dataset.date = iso;
      btn.setAttribute("aria-label", iso);

      const outOfBounds = Boolean((minIso && iso < minIso) || (maxIso && iso > maxIso));
      if (outOfBounds) {
        btn.disabled = true;
      } else if (iso === selectedIso) {
        btn.classList.add("selected");
        btn.setAttribute("aria-pressed", "true");
      }

      btn.addEventListener("click", () => {
        if (btn.disabled) return;
        slotDateInput.value = iso;
        renderMiniCalendar(minIso, maxIso, iso);
        fetchAndRenderSlots(iso);
      });

      btn.addEventListener("keydown", (e) => {
        const keyOffsets = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -7, ArrowDown: 7 };
        const offset = keyOffsets[e.key];
        if (!offset) return;
        e.preventDefault();
        const dt = new Date(`${iso}T00:00:00`);
        dt.setDate(dt.getDate() + offset);
        const nextIso = `${dt.getFullYear()}-${String(dt.getMonth() + 1).padStart(2, "0")}-${String(dt.getDate()).padStart(2, "0")}`;
        if ((minIso && nextIso < minIso) || (maxIso && nextIso > maxIso)) return;
        calViewYear = dt.getFullYear();
        calViewMonth = dt.getMonth();
        renderMiniCalendar(minIso, maxIso, selectedIso);
        const target = miniCalGrid.querySelector(`button[data-date="${nextIso}"]`);
        if (target) target.focus();
      });

      miniCalGrid.appendChild(btn);
    }
  }

  if (calPrevMonth) {
    calPrevMonth.addEventListener("click", () => {
      if (calPrevMonth.disabled) return;
      calViewMonth -= 1;
      if (calViewMonth < 0) {
        calViewMonth = 11;
        calViewYear -= 1;
      }
      const cfg = cachedBookingConfig || {};
      renderMiniCalendar(cfg.min_date, cfg.max_date, slotDateInput.value);
    });
  }

  if (calNextMonth) {
    calNextMonth.addEventListener("click", () => {
      if (calNextMonth.disabled) return;
      calViewMonth += 1;
      if (calViewMonth > 11) {
        calViewMonth = 0;
        calViewYear += 1;
      }
      const cfg = cachedBookingConfig || {};
      renderMiniCalendar(cfg.min_date, cfg.max_date, slotDateInput.value);
    });
  }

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
        const nextIso = `${base.getFullYear()}-${String(base.getMonth() + 1).padStart(2, "0")}-${String(base.getDate()).padStart(2, "0")}`;
        slotDateInput.value = (cfg.max_date && nextIso > cfg.max_date) ? cfg.min_date : nextIso;
        calViewYear = null;
        calViewMonth = null;
        renderMiniCalendar(cfg.min_date, cfg.max_date, slotDateInput.value);
      } else {
        const today = new Date();
        const tomorrow = new Date(today);
        tomorrow.setDate(today.getDate() + 1);
        const toIso = (d) => d.toISOString().split("T")[0];
        slotDateInput.min = toIso(today);
        slotDateInput.value = toIso(tomorrow);
        renderMiniCalendar(slotDateInput.min, null, slotDateInput.value);
      }

      slotPicker.style.display = "flex";
      qaSlots.classList.add("active");
      qaSlots.setAttribute("aria-expanded", "true");
      fetchAndRenderSlots(slotDateInput.value);
    }
  });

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

  async function fetchAndRenderSlots(dateStr) {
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

      slotChips.textContent = "";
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
          chip.disabled = true;
          chip.setAttribute("aria-disabled", "true");
          if (slot.reason === "past") {
            chip.className = "slot-chip unavailable past";
            chip.setAttribute("aria-label", `${displayStr}, already passed`);
          } else {
            chip.className = "slot-chip unavailable booked";
            chip.setAttribute("aria-label", `${displayStr}, already booked`);
          }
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
  }

  slotCheckBtn.addEventListener("click", async () => {
    const cfg = cachedBookingConfig || {};
    renderMiniCalendar(cfg.min_date, cfg.max_date, slotDateInput.value);
    await fetchAndRenderSlots(slotDateInput.value);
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

  function chooseMimeType() {
    if (typeof MediaRecorder === "undefined") return "";
    if (MediaRecorder.isTypeSupported("audio/webm;codecs=opus")) return "audio/webm;codecs=opus";
    if (MediaRecorder.isTypeSupported("audio/webm")) return "audio/webm";
    if (MediaRecorder.isTypeSupported("audio/mp4")) return "audio/mp4";
    return "";
  }

  function updateRecordingTimer() {
    recordingSeconds += 1;
    const mins = Math.floor(recordingSeconds / 60);
    const secs = String(recordingSeconds % 60).padStart(2, "0");
    recordingTimer.textContent = `${mins}:${secs}`;
    if (recordingSeconds >= MAX_RECORDING_SECONDS) {
      stopRecording();
    }
  }

  async function startRecording() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      appendMessage("assistant", "Microphone recording is not supported in this browser. Please type your message instead.");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mimeType = chooseMimeType();
      const options = mimeType ? { mimeType } : {};
      mediaRecorder = new MediaRecorder(stream, options);
      audioChunks = [];

      mediaRecorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) audioChunks.push(e.data);
      };

      mediaRecorder.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        clearInterval(recordingTimerInterval);
        recordingStatus.style.display = "none";
        voiceBtn.classList.remove("recording");
        voiceBtn.setAttribute("aria-label", "Record voice message");

        const blobType = mimeType || "audio/webm";
        const audioBlob = new Blob(audioChunks, { type: blobType });
        if (audioBlob.size === 0) {
          appendMessage("assistant", "No audio was captured. Please try speaking again.");
          return;
        }
        const ext = blobType.includes("mp4") ? "mp4" : "webm";
        await sendVoiceAudio(audioBlob, `voice.${ext}`);
      };

      mediaRecorder.start();
      recordingSeconds = 0;
      recordingTimer.textContent = "0:00";
      recordingStatus.style.display = "flex";
      voiceBtn.classList.add("recording");
      voiceBtn.setAttribute("aria-label", "Stop recording");
      recordingTimerInterval = setInterval(updateRecordingTimer, 1000);
    } catch (_) {
      appendMessage("assistant", "Microphone access was denied or unavailable. You can type your message below.");
    }
  }

  function stopRecording() {
    if (mediaRecorder && mediaRecorder.state === "recording") {
      mediaRecorder.stop();
    }
  }

  async function sendVoiceAudio(blob, filename) {
    const reqId = ++latestChatReqId;
    hideHero();
    setInputsLocked(true);
    showTyping(true);

    try {
      const formData = new FormData();
      formData.append("audio", blob, filename);
      if (sessionId) formData.append("session_id", sessionId);

      const response = await fetch("/voice-chat", {
        method: "POST",
        body: formData,
      });

      showTyping(false);
      if (reqId !== latestChatReqId) return;

      if (!response.ok) {
        appendMessage("assistant", handleErrorStatus(response.status, response.headers));
        return;
      }

      const data = await response.json();
      if (reqId !== latestChatReqId) return;

      if (data.session_id) {
        sessionId = data.session_id;
        sessionStorage.setItem(SESSION_KEY, sessionId);
      }

      if (data.transcript) appendMessage("user", data.transcript);

      const replyText = data.reply || "";
      const { bubble, contentCol } = appendMessage("assistant", replyText);
      if (data.ui_hint === "service_choice" && Array.isArray(data.options) && data.options.length > 0) {
        appendServiceChoiceCard(contentCol, data.options);
      } else if (data.ui_hint === "time_choice" && data.slot_picker && Array.isArray(data.slot_picker.slots)) {
        appendTimeChoiceCard(contentCol, data.slot_picker);
      } else if (data.ui_hint === "date_choice" && Array.isArray(data.date_options) && data.date_options.length > 0) {
        appendDateChoiceCard(contentCol, data.date_options);
      }

      if (data.audio_base64) {
        playBase64Audio(data.audio_base64, data.audio_mime || "audio/mpeg");
        addReplayButton(bubble, data.audio_base64, data.audio_mime || "audio/mpeg");
      } else if (replyText) {
        speakFallback(replyText);
      }

      if (data.booking) appendBookingCard(data.booking);
      if (data.booking_state) updateBookingSummaryPanel(data.booking_state);
      escalationBanner.style.display = data.escalated ? "flex" : "none";

    } catch (_) {
      showTyping(false);
      appendMessage("assistant", "Network connection lost. Please check your connection and try again.");
    } finally {
      setInputsLocked(false);
    }
  }

  voiceBtn.addEventListener("click", () => {
    if (mediaRecorder && mediaRecorder.state === "recording") {
      stopRecording();
    } else {
      startRecording();
    }
  });
});
