/**
 * GPT-From-Scratch — Frontend JavaScript
 * ========================================
 * Handles:
 * - Chat message management (send, display, clear)
 * - SSE streaming from /api/generate/stream
 * - Settings panel (temperature, top-k, top-p, strategy)
 * - Model info loading
 * - Responsive sidebar toggle
 * - Keyboard shortcuts
 */

// ─── Configuration ───────────────────────────────────────
const API_BASE = window.location.origin;

// ─── DOM Elements ────────────────────────────────────────
const chatContainer = document.getElementById('chatContainer');
const messagesList = document.getElementById('messagesList');
const welcomeScreen = document.getElementById('welcomeScreen');
const promptInput = document.getElementById('promptInput');
const sendBtn = document.getElementById('sendBtn');
const clearChat = document.getElementById('clearChat');
const menuToggle = document.getElementById('menuToggle');
const sidebar = document.getElementById('sidebar');

// Settings
const temperatureSlider = document.getElementById('temperatureSlider');
const temperatureValue = document.getElementById('temperatureValue');
const maxTokensSlider = document.getElementById('maxTokensSlider');
const maxTokensValue = document.getElementById('maxTokensValue');
const topKSlider = document.getElementById('topKSlider');
const topKValue = document.getElementById('topKValue');
const topPSlider = document.getElementById('topPSlider');
const topPValue = document.getElementById('topPValue');
const strategySelect = document.getElementById('strategySelect');

// Model info
const modelStatus = document.getElementById('modelStatus');
const modelParams = document.getElementById('modelParams');
const modelLayers = document.getElementById('modelLayers');
const modelHeads = document.getElementById('modelHeads');
const modelDim = document.getElementById('modelDim');
const modelDevice = document.getElementById('modelDevice');

// ─── State ───────────────────────────────────────────────
let isGenerating = false;
let currentController = null;  // AbortController for cancelling streams
let messages = [];

// ─── Settings Sync ───────────────────────────────────────
function setupSettings() {
    // Temperature
    temperatureSlider.addEventListener('input', () => {
        temperatureValue.textContent = parseFloat(temperatureSlider.value).toFixed(1);
    });

    // Max Tokens
    maxTokensSlider.addEventListener('input', () => {
        maxTokensValue.textContent = maxTokensSlider.value;
    });

    // Top-K
    topKSlider.addEventListener('input', () => {
        topKValue.textContent = topKSlider.value;
    });

    // Top-P
    topPSlider.addEventListener('input', () => {
        topPValue.textContent = parseFloat(topPSlider.value).toFixed(2);
    });
}

function getSettings() {
    return {
        temperature: parseFloat(temperatureSlider.value),
        max_tokens: parseInt(maxTokensSlider.value),
        top_k: parseInt(topKSlider.value),
        top_p: parseFloat(topPSlider.value),
        strategy: strategySelect.value,
    };
}

// ─── Model Info ──────────────────────────────────────────
async function loadModelInfo() {
    try {
        const response = await fetch(`${API_BASE}/api/model/info`);
        if (!response.ok) throw new Error('Failed to fetch model info');
        
        const data = await response.json();
        
        modelStatus.textContent = '● Online';
        modelStatus.style.color = '#4ade80';
        modelParams.textContent = `${data.parameters_millions}M`;
        modelLayers.textContent = data.n_layers;
        modelHeads.textContent = data.n_heads;
        modelDim.textContent = data.d_model;
        modelDevice.textContent = data.device.toUpperCase();
    } catch (error) {
        console.error('Failed to load model info:', error);
        modelStatus.textContent = '● Offline';
        modelStatus.style.color = '#f87171';
    }
}

// ─── Message Rendering ──────────────────────────────────
function createMessageElement(role, text, meta = null) {
    const messageDiv = document.createElement('div');
    messageDiv.className = 'message';

    const avatarDiv = document.createElement('div');
    avatarDiv.className = `message-avatar ${role}`;
    avatarDiv.textContent = role === 'user' ? 'U' : 'AI';

    const contentDiv = document.createElement('div');
    contentDiv.className = 'message-content';

    const roleDiv = document.createElement('div');
    roleDiv.className = `message-role ${role}`;
    roleDiv.textContent = role === 'user' ? 'You' : 'GPT-Scratch';

    const textDiv = document.createElement('div');
    textDiv.className = 'message-text';
    textDiv.textContent = text;

    contentDiv.appendChild(roleDiv);
    contentDiv.appendChild(textDiv);

    if (meta) {
        const metaDiv = document.createElement('div');
        metaDiv.className = 'message-meta';
        metaDiv.innerHTML = meta;
        contentDiv.appendChild(metaDiv);
    }

    messageDiv.appendChild(avatarDiv);
    messageDiv.appendChild(contentDiv);

    return { messageDiv, textDiv, contentDiv };
}

function addLoadingMessage() {
    const { messageDiv, textDiv, contentDiv } = createMessageElement('ai', '');

    // Add loading dots
    const loadingDots = document.createElement('div');
    loadingDots.className = 'loading-dots';
    loadingDots.innerHTML = '<span></span><span></span><span></span>';
    textDiv.appendChild(loadingDots);

    messagesList.appendChild(messageDiv);
    scrollToBottom();

    return { messageDiv, textDiv, contentDiv, loadingDots };
}

function scrollToBottom() {
    chatContainer.scrollTop = chatContainer.scrollHeight;
}

// ─── Text Generation (Streaming) ────────────────────────
async function generateText(prompt) {
    if (isGenerating) return;

    isGenerating = true;
    sendBtn.disabled = true;

    // Hide welcome screen
    if (welcomeScreen) {
        welcomeScreen.style.display = 'none';
    }

    // Add user message
    const { messageDiv: userMsg } = createMessageElement('user', prompt);
    messagesList.appendChild(userMsg);
    scrollToBottom();

    // Add AI loading message
    const { messageDiv: aiMsg, textDiv, contentDiv, loadingDots } = addLoadingMessage();

    const settings = getSettings();
    const startTime = performance.now();
    let tokenCount = 0;

    try {
        currentController = new AbortController();

        const response = await fetch(`${API_BASE}/api/generate/stream`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                prompt: prompt,
                ...settings,
            }),
            signal: currentController.signal,
        });

        if (!response.ok) {
            throw new Error(`Server error: ${response.status}`);
        }

        // Remove loading dots
        loadingDots.remove();

        // Add typing cursor
        const cursor = document.createElement('span');
        cursor.className = 'typing-cursor';
        textDiv.appendChild(cursor);

        // Read the SSE stream
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = '';
        let generatedText = '';

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });

            // Process SSE events in the buffer
            const lines = buffer.split('\n');
            buffer = lines.pop() || '';  // Keep incomplete line in buffer

            for (const line of lines) {
                if (line.startsWith('data: ')) {
                    try {
                        const data = JSON.parse(line.slice(6));

                        if (data.done) {
                            // Generation complete
                            break;
                        }

                        if (data.error) {
                            throw new Error(data.error);
                        }

                        if (data.token !== undefined) {
                            generatedText += data.token;
                            tokenCount++;

                            // Update the text (insert before cursor)
                            textDiv.textContent = generatedText;
                            textDiv.appendChild(cursor);

                            scrollToBottom();
                        }
                    } catch (e) {
                        if (e.message !== 'done') {
                            console.error('Error parsing SSE data:', e);
                        }
                    }
                }
            }
        }

        // Remove cursor
        cursor.remove();

        // Add meta information
        const elapsed = ((performance.now() - startTime) / 1000).toFixed(2);
        const tokensPerSec = tokenCount > 0 ? (tokenCount / parseFloat(elapsed)).toFixed(1) : '0';
        
        const metaDiv = document.createElement('div');
        metaDiv.className = 'message-meta';
        metaDiv.innerHTML = `<span>${tokenCount} tokens</span><span>${elapsed}s</span><span>${tokensPerSec} tok/s</span>`;
        contentDiv.appendChild(metaDiv);

        // Store message
        messages.push({ role: 'user', text: prompt });
        messages.push({ role: 'ai', text: generatedText });

    } catch (error) {
        if (error.name === 'AbortError') {
            loadingDots?.remove();
            textDiv.textContent = '[Generation cancelled]';
            textDiv.style.color = 'var(--text-tertiary)';
        } else {
            loadingDots?.remove();
            textDiv.textContent = `Error: ${error.message}. Make sure the server is running (python -m uvicorn api.main:app)`;
            textDiv.style.color = '#f87171';
        }
    } finally {
        isGenerating = false;
        sendBtn.disabled = false;
        currentController = null;
        promptInput.focus();
        scrollToBottom();
    }
}

// ─── Event Handlers ─────────────────────────────────────
function handleSend() {
    const prompt = promptInput.value.trim();
    if (!prompt || isGenerating) return;

    promptInput.value = '';
    promptInput.style.height = 'auto';
    generateText(prompt);
}

// Send button
sendBtn.addEventListener('click', handleSend);

// Keyboard shortcuts
promptInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        handleSend();
    }
});

// Auto-resize textarea
promptInput.addEventListener('input', () => {
    promptInput.style.height = 'auto';
    promptInput.style.height = Math.min(promptInput.scrollHeight, 120) + 'px';
});

// Clear chat
clearChat.addEventListener('click', () => {
    messagesList.innerHTML = '';
    messages = [];
    if (welcomeScreen) {
        welcomeScreen.style.display = 'flex';
    }
});

// Example prompts
document.querySelectorAll('.example-prompt').forEach(btn => {
    btn.addEventListener('click', () => {
        const prompt = btn.dataset.prompt;
        promptInput.value = prompt;
        handleSend();
    });
});

// Mobile sidebar toggle
menuToggle.addEventListener('click', () => {
    sidebar.classList.toggle('open');
    
    // Create/toggle overlay
    let overlay = document.querySelector('.sidebar-overlay');
    if (!overlay) {
        overlay = document.createElement('div');
        overlay.className = 'sidebar-overlay';
        document.body.appendChild(overlay);
        overlay.addEventListener('click', () => {
            sidebar.classList.remove('open');
            overlay.classList.remove('active');
        });
    }
    overlay.classList.toggle('active');
});

// ─── Initialize ──────────────────────────────────────────
function init() {
    setupSettings();
    loadModelInfo();
    promptInput.focus();

    // Periodically refresh model info
    setInterval(loadModelInfo, 30000);
}

// Run on DOM ready
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
} else {
    init();
}
