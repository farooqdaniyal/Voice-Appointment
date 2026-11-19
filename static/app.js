/**
 * Voice & Text-Controlled AI Appointment & Support Agent
 * Pure Vanilla JavaScript Client Logic (XSS Safe)
 */

document.addEventListener("DOMContentLoaded", () => {
    const chatMessages = document.getElementById("chatMessages");
    const chatForm = document.getElementById("chatForm");
    const messageInput = document.getElementById("messageInput");
    const typingIndicator = document.getElementById("typingIndicator");
    const escalationBanner = document.getElementById("escalationBanner");
    const servicePills = document.getElementById("servicePills");

    // Session storage for session_id persistence
    const SESSION_KEY = "appointment_agent_session_id";
    let sessionId = sessionStorage.getItem(SESSION_KEY);

    // Scroll chat area to bottom
    function scrollToBottom() {
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    // Format local time e.g. "15:30"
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
        textEl.textContent = text; // Safe textContent rendering

        const timeEl = document.createElement("span");
        timeEl.className = "message-time";
        timeEl.textContent = formatTime();

        bubble.appendChild(textEl);
        bubble.appendChild(timeEl);
        wrapper.appendChild(bubble);
        chatMessages.appendChild(wrapper);

        scrollToBottom();
        return bubble;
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

        // Rows helper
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

    // Handle Form Submit
    chatForm.addEventListener("submit", async (e) => {
        e.preventDefault();
        const rawText = messageInput.value.trim();
        if (!rawText) return;

        // Render user message immediately
        appendMessage("user", rawText);
        messageInput.value = "";
        messageInput.focus();

        showTyping(true);

        try {
            const payload = {
                message: rawText,
            };
            if (sessionId) {
                payload.session_id = sessionId;
            }

            const response = await fetch("/chat", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json",
                },
                body: JSON.stringify(payload),
            });

            showTyping(false);

            if (response.status === 429) {
                const retryAfter = response.headers.get("Retry-After") || 5;
                appendMessage(
                    "assistant",
                    `You are sending messages too quickly. Please slow down and try again in ${retryAfter} seconds.`
                );
                return;
            }

            if (!response.ok) {
                const errData = await response.json().catch(() => ({}));
                const errDetail = errData.detail || "Server error occurred. Please try again.";
                appendMessage("assistant", `I'm having trouble connecting right now: ${errDetail}`);
                return;
            }

            const data = await response.json();

            // Persist session_id from response
            if (data.session_id) {
                sessionId = data.session_id;
                sessionStorage.setItem(SESSION_KEY, sessionId);
            }

            // Render assistant reply
            appendMessage("assistant", data.reply || "");

            // Render booking confirmation card if present
            if (data.booking) {
                appendBookingCard(data.booking);
            }

            // Show escalation banner if flagged
            if (data.escalated) {
                escalationBanner.style.display = "flex";
            } else {
                escalationBanner.style.display = "none";
            }

        } catch (netErr) {
            showTyping(false);
            appendMessage(
                "assistant",
                "Network connection lost. Please check your internet connection and try again."
            );
        }
    });

    // Quick-action service pills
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
