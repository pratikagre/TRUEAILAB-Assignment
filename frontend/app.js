/* ==========================================================================
   Talk-a-Tive RAG Chat Assistant - Frontend Application Logic
   ========================================================================== */

// Base API URL configuration (blank for relative path when served by FastAPI)
const API_BASE = "";

// 1. Initial State & Session Handling
let currentSessionId = localStorage.getItem("talkative_session_id");
if (!currentSessionId) {
    currentSessionId = "session_" + Math.random().toString(36).substring(2, 15) + Math.random().toString(36).substring(2, 15);
    localStorage.setItem("talkative_session_id", currentSessionId);
}

let activeAuthTab = "login"; // "login" or "register"
let currentUserToken = localStorage.getItem("talkative_auth_token");
let currentUsername = localStorage.getItem("talkative_username");

// --- DOM Elements ---
const sidebar = document.getElementById("app-sidebar");
const toggleSidebarBtn = document.getElementById("toggle-sidebar");
const openSidebarBtn = document.getElementById("open-sidebar");
const messagesDisplay = document.getElementById("messages-display");
const welcomeContainer = document.getElementById("welcome-container");
const chatForm = document.getElementById("chat-form");
const userInputInput = document.getElementById("user-input");
const sendButton = document.getElementById("send-button");
const typingLoader = document.getElementById("typing-loader");
const newChatBtn = document.getElementById("new-chat-button");
const toastContainer = document.getElementById("toast-container");
const systemStatusIndicator = document.querySelector(".status-indicator");
const systemStatusText = document.getElementById("system-status-text");

// Auth Elements
const authLoggedOutView = document.getElementById("auth-logged-out-view");
const authLoggedInView = document.getElementById("auth-logged-in-view");
const tabLoginBtn = document.getElementById("tab-login-btn");
const tabRegisterBtn = document.getElementById("tab-register-btn");
const authForm = document.getElementById("auth-form");
const authUsernameInput = document.getElementById("auth-username");
const authPasswordInput = document.getElementById("auth-password");
const authSubmitBtn = document.getElementById("auth-submit-btn");
const authBtnText = document.getElementById("auth-btn-text");
const authErrorMsg = document.getElementById("auth-error-msg");
const userDisplayName = document.getElementById("user-display-name");
const logoutButton = document.getElementById("logout-button");

// --- Application Bootstrapping ---
document.addEventListener("DOMContentLoaded", () => {
    // 1. Perform health check on backend
    checkSystemHealth();
    
    // 2. Load auth status
    refreshAuthUI();
    
    // 3. Connect UI Event Listeners
    setupEventListeners();
});

// ==========================================================================
// Event Listeners Registration
// ==========================================================================
function setupEventListeners() {
    // Sidebar Toggling
    toggleSidebarBtn.addEventListener("click", () => sidebar.classList.add("collapsed"));
    openSidebarBtn.addEventListener("click", () => sidebar.classList.remove("collapsed"));

    // Quick query chips click
    document.querySelectorAll(".query-chip").forEach(chip => {
        chip.addEventListener("click", () => {
            const queryText = chip.getAttribute("data-query");
            userInputInput.value = queryText;
            userInputInput.focus();
        });
    });

    // Chat Submission Form
    chatForm.addEventListener("submit", (e) => {
        e.preventDefault();
        submitChatMessage();
    });

    // New Chat Button (Start fresh)
    newChatBtn.addEventListener("click", () => {
        triggerNewChat();
    });

    // Auth Tabs Switcher
    tabLoginBtn.addEventListener("click", () => switchAuthTab("login"));
    tabRegisterBtn.addEventListener("click", () => switchAuthTab("register"));

    // Auth Submission
    authForm.addEventListener("submit", (e) => {
        e.preventDefault();
        submitAuthForm();
    });

    // Logout Click
    logoutButton.addEventListener("click", () => {
        handleLogout();
    });
}

// ==========================================================================
// RAG Message Handling & API Requests
// ==========================================================================
async function submitChatMessage() {
    const text = userInputInput.value.trim();
    if (!text) return;

    // Clear input & disable buttons
    userInputInput.value = "";
    userInputInput.disabled = true;
    sendButton.disabled = true;

    // Hide welcome card if visible
    if (welcomeContainer) {
        welcomeContainer.classList.add("hidden");
    }

    // 1. Render User Message bubble in UI
    appendMessageBubble("user", text);
    scrollFeedToBottom();

    // 2. Display Typing Loader
    typingLoader.classList.remove("hidden");
    scrollFeedToBottom();

    try {
        const headers = { "Content-Type": "application/json" };
        if (currentUserToken) {
            headers["Authorization"] = `Bearer ${currentUserToken}`;
        }

        const requestBody = {
            sessionId: currentSessionId,
            message: text
        };

        const response = await fetch(`${API_BASE}/api/chat`, {
            method: "POST",
            headers: headers,
            body: JSON.stringify(requestBody)
        });

        const data = await response.json();
        
        // Hide loader
        typingLoader.classList.add("hidden");

        if (!response.ok) {
            // Handle error payload formatted beautifully by server
            const errorMsg = data.error || data.detail || "Server failed to process query.";
            appendMessageBubble("assistant", `⚠️ **RAG Pipeline Error:** ${errorMsg}`);
            showToast(errorMsg, "error");
        } else {
            // 3. Render Assistant grounded message
            appendMessageBubble("assistant", data.reply, {
                tokensUsed: data.tokensUsed,
                retrievedChunks: data.retrievedChunks
            });
        }
    } catch (err) {
        typingLoader.classList.add("hidden");
        const connError = "Unable to connect to the backend server. Make sure FastAPI is running.";
        appendMessageBubble("assistant", `❌ **Network Connection Failure:** ${connError}`);
        showToast("Backend Server Unreachable", "error");
        console.error(err);
    } finally {
        // Re-enable inputs
        userInputInput.disabled = false;
        sendButton.disabled = false;
        userInputInput.focus();
        scrollFeedToBottom();
    }
}

async function triggerNewChat() {
    // Show loading indicators
    showToast("Starting new session...", "info");
    
    try {
        await fetch(`${API_BASE}/api/chat/clear`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ sessionId: currentSessionId })
        });
    } catch (e) {
        console.warn("Failed to clear backend chat history session:", e);
    }

    // 1. Generate brand new session ID
    currentSessionId = "session_" + Math.random().toString(36).substring(2, 15) + Math.random().toString(36).substring(2, 15);
    localStorage.setItem("talkative_session_id", currentSessionId);

    // 2. Reset Messages UI display
    messagesDisplay.innerHTML = `
        <div class="welcome-container" id="welcome-container">
            <div class="welcome-card glass">
                <div class="welcome-icon"><i class="fa-solid fa-bolt-lightning"></i></div>
                <h2>Talk-a-Tive Assistant</h2>
                <p>Ask anything about resetting passwords, billing, integrations, and calls! Your queries are matched semantically against our official documents and answered securely with zero hallucination.</p>
                <div class="quick-starts">
                    <h4>Try a Sample Question:</h4>
                    <div class="query-chips">
                        <button class="query-chip" data-query="How can I reset my password?">
                            <i class="fa-solid fa-key"></i> Reset Password
                        </button>
                        <button class="query-chip" data-query="How do I delete my account and download my logs?">
                            <i class="fa-solid fa-user-minus"></i> Account Deletion
                        </button>
                        <button class="query-chip" data-query="What subscription plans do you offer and what is in Pro?">
                            <i class="fa-solid fa-credit-card"></i> Billing Plans
                        </button>
                        <button class="query-chip" data-query="Can I sync my messages with Slack or MS Teams?">
                            <i class="fa-solid fa-circle-nodes"></i> Slack/Teams Sync
                        </button>
                    </div>
                </div>
            </div>
        </div>
    `;

    // Rebind quickchips event listeners
    document.querySelectorAll(".query-chip").forEach(chip => {
        chip.addEventListener("click", () => {
            const queryText = chip.getAttribute("data-query");
            userInputInput.value = queryText;
            userInputInput.focus();
        });
    });

    showToast("Chat context reset successfully", "success");
}

// ==========================================================================
// Authentication System Operations (Bonus Feature)
// ==========================================================================
function switchAuthTab(tab) {
    activeAuthTab = tab;
    authErrorMsg.textContent = "";
    
    if (tab === "login") {
        tabLoginBtn.classList.add("active");
        tabRegisterBtn.classList.remove("active");
        authBtnText.textContent = "Access Chat";
        authSubmitBtn.querySelector("i").className = "fa-solid fa-arrow-right-to-bracket";
    } else {
        tabLoginBtn.classList.remove("active");
        tabRegisterBtn.classList.add("active");
        authBtnText.textContent = "Register Account";
        authSubmitBtn.querySelector("i").className = "fa-solid fa-user-plus";
    }
}

async function submitAuthForm() {
    const username = authUsernameInput.value.trim();
    const password = authPasswordInput.value;
    
    if (!username || !password) return;
    
    authSubmitBtn.disabled = true;
    authErrorMsg.textContent = "";

    const endpoint = activeAuthTab === "login" ? "/api/auth/login" : "/api/auth/register";
    
    try {
        const response = await fetch(`${API_BASE}${endpoint}`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ username, password })
        });
        
        const data = await response.json();
        
        if (!response.ok) {
            const failReason = data.detail || data.error || "Authentication failed.";
            authErrorMsg.textContent = failReason;
            showToast(failReason, "error");
        } else {
            // Success: save details
            currentUserToken = data.access_token;
            currentUsername = data.username;
            
            localStorage.setItem("talkative_auth_token", currentUserToken);
            localStorage.setItem("talkative_username", currentUsername);
            
            showToast(activeAuthTab === "login" ? "Welcome back!" : "Registration complete!", "success");
            
            // Clean forms
            authUsernameInput.value = "";
            authPasswordInput.value = "";
            
            refreshAuthUI();
        }
    } catch (e) {
        authErrorMsg.textContent = "Authentication server unreachable.";
        showToast("Auth Service Connection Error", "error");
        console.error(e);
    } finally {
        authSubmitBtn.disabled = false;
    }
}

function handleLogout() {
    currentUserToken = null;
    currentUsername = null;
    localStorage.removeItem("talkative_auth_token");
    localStorage.removeItem("talkative_username");
    
    showToast("Logged out securely", "info");
    refreshAuthUI();
}

function refreshAuthUI() {
    if (currentUserToken && currentUsername) {
        authLoggedOutView.classList.add("hidden");
        authLoggedInView.classList.remove("hidden");
        userDisplayName.textContent = currentUsername;
    } else {
        authLoggedOutView.classList.remove("hidden");
        authLoggedInView.classList.add("hidden");
        switchAuthTab("login");
    }
}

// ==========================================================================
// System Health Monitoring
// ==========================================================================
async function checkSystemHealth() {
    try {
        const response = await fetch(`${API_BASE}/health`);
        const data = await response.json();
        if (response.ok && data.status === "healthy") {
            systemStatusIndicator.className = "status-indicator online";
            systemStatusText.textContent = "Backend: Connected";
        } else {
            setSystemOffline();
        }
    } catch (e) {
        setSystemOffline();
    }
}

function setSystemOffline() {
    systemStatusIndicator.className = "status-indicator offline";
    systemStatusText.textContent = "Backend: Offline";
}

// ==========================================================================
// Rendering, Custom Markdown & Scroll Helpers
// ==========================================================================
function appendMessageBubble(role, text, metadata = null) {
    const messageDiv = document.createElement("div");
    messageDiv.className = `message ${role}`;

    // Create Avatar
    const avatar = document.createElement("div");
    avatar.className = "msg-avatar";
    avatar.innerHTML = role === "user" ? '<i class="fa-solid fa-user"></i>' : '<i class="fa-solid fa-robot"></i>';
    messageDiv.appendChild(avatar);

    // Create Bubble wrapper
    const wrapper = document.createElement("div");
    wrapper.className = "msg-bubble-wrapper";

    const bubble = document.createElement("div");
    bubble.className = "msg-bubble glass";
    bubble.innerHTML = renderMarkdown(text);
    wrapper.appendChild(bubble);

    // Add Metadata metrics if provided (shows grounding information)
    if (metadata && role === "assistant") {
        const metersDiv = document.createElement("div");
        metersDiv.className = "msg-meta-meters";

        const isFallback = text.includes("could not find enough information");

        // Grounding status pill
        const groundingPill = document.createElement("span");
        if (isFallback) {
            groundingPill.className = "meta-pill grounded-warning";
            groundingPill.innerHTML = '<i class="fa-solid fa-circle-exclamation"></i> Grounded: Fallback Response';
        } else {
            groundingPill.className = "meta-pill grounded-success";
            groundingPill.innerHTML = '<i class="fa-solid fa-circle-check"></i> Grounded: Verified Source';
        }
        metersDiv.appendChild(groundingPill);

        // Retrieved chunks pill
        if (metadata.retrievedChunks !== undefined) {
            const chunksPill = document.createElement("span");
            chunksPill.className = "meta-pill";
            chunksPill.innerHTML = `<i class="fa-solid fa-database"></i> Chunks: ${metadata.retrievedChunks}`;
            metersDiv.appendChild(chunksPill);
        }

        // Token usage tracking pill
        if (metadata.tokensUsed) {
            const tokenPill = document.createElement("span");
            tokenPill.className = "meta-pill";
            tokenPill.innerHTML = `<i class="fa-solid fa-microchip"></i> Tokens: ${metadata.tokensUsed}`;
            metersDiv.appendChild(tokenPill);
        }

        wrapper.appendChild(metersDiv);
    }

    // Add Timestamp
    const timeSpan = document.createElement("span");
    timeSpan.className = "msg-timestamp";
    const now = new Date();
    timeSpan.textContent = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    wrapper.appendChild(timeSpan);

    messageDiv.appendChild(wrapper);
    messagesDisplay.appendChild(messageDiv);
}

function renderMarkdown(text) {
    if (!text) return "";
    let html = text;
    
    // Escape standard HTML tags to avoid XSS
    html = html.replace(/&/g, "&amp;")
               .replace(/</g, "&lt;")
               .replace(/>/g, "&gt;");
               
    // Double newlines -> paragraphs, single newlines -> line breaks
    // (Ensure code blocks do not break)
    
    // 1. Code blocks: ```code```
    html = html.replace(/```([\s\S]*?)```/g, '<pre><code>$1</code></pre>');
    
    // 2. Inline code: `code`
    html = html.replace(/`([^`]+)`/g, '<code>$1</code>');
    
    // 3. Bold headers or text: **bold**
    html = html.replace(/\*\*([^\*]+)\*\*/g, '<strong>$1</strong>');
    
    // 4. Bullet points: * item or - item
    html = html.replace(/^\s*[\-\*]\s+(.+)$/gm, '<li>$1</li>');
    html = html.replace(/(<li>.*<\/li>)/gs, '<ul>$1</ul>');
    
    // Fix paragraphs
    html = html.replace(/\n\n/g, '<p></p>');
    html = html.replace(/\n/g, '<br>');

    return html;
}

function scrollFeedToBottom() {
    messagesDisplay.scrollTop = messagesDisplay.scrollHeight;
}

function showToast(message, type = "info") {
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    
    let icon = '<i class="fa-solid fa-circle-info"></i>';
    if (type === "success") icon = '<i class="fa-solid fa-circle-check"></i>';
    if (type === "error") icon = '<i class="fa-solid fa-circle-exclamation"></i>';
    
    toast.innerHTML = `
        ${icon}
        <span>${message}</span>
    `;
    
    toastContainer.appendChild(toast);
    
    // Automatic fade out in 4.5 seconds
    setTimeout(() => {
        toast.style.transition = "all 0.5s ease";
        toast.style.opacity = "0";
        toast.style.transform = "translateX(50px)";
        setTimeout(() => toast.remove(), 500);
    }, 4500);
}
