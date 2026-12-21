// Bilibili Login Popup Closer & Auto-Resume (Chrome/Edge MV3 Content Script)
// Works cross-platform (Windows / macOS / Linux) with zero CPU overhead.

(() => {
  const LOGIN_TEXT_CUES = [
    "密码登录",
    "短信登录",
    "扫描二维码",
    "扫码登录",
    "登录后",
    "登录即可",
    "请先登录",
    "scan qr code to login",
    "password login",
    "sms login",
    "after logging in",
    "qr code has expired",
  ];

  const CLOSE_SELECTORS = [
    ".bili-mini-close-icon",
    ".bili-mini-mask .close",
    ".login-panel-popover .close",
    ".bili-dialog-bomb .close",
    "[class*='bili-mini-close']",
    "[class*='login'] [class*='close']",
    ".bpx-player-dialog-close",
  ];

  let settings = {
    enabled: true,
    autoResume: true,
    closedCount: 0,
  };

  let lastActionTs = 0;

  function loadSettings() {
    if (!chrome?.storage?.local) return;
    chrome.storage.local.get(
      { enabled: true, autoResume: true, closedCount: 0 },
      (res) => {
        settings = res;
      }
    );
  }

  if (chrome?.storage?.onChanged) {
    chrome.storage.onChanged.addListener((changes, area) => {
      if (area !== "local") return;
      for (const key of ["enabled", "autoResume", "closedCount"]) {
        if (changes[key]) settings[key] = changes[key].newValue;
      }
    });
  }

  function isVisible(el) {
    if (!el || !(el instanceof HTMLElement)) return false;
    const style = window.getComputedStyle(el);
    if (
      style.display === "none" ||
      style.visibility === "hidden" ||
      parseFloat(style.opacity) === 0
    ) {
      return false;
    }
    const rect = el.getBoundingClientRect();
    return rect.width > 0 && rect.height > 0;
  }

  function showToast(msg) {
    const id = "bili-jepa-closer-toast";
    let toast = document.getElementById(id);
    if (!toast) {
      toast = document.createElement("div");
      toast.id = id;
      Object.assign(toast.style, {
        position: "fixed",
        right: "18px",
        bottom: "18px",
        zIndex: "2147483647",
        background: "rgba(18, 22, 30, 0.92)",
        color: "#7CFFB2",
        border: "1px solid rgba(124, 255, 178, 0.35)",
        borderRadius: "8px",
        padding: "8px 14px",
        fontSize: "12px",
        fontFamily: "system-ui, -apple-system, sans-serif",
        boxShadow: "0 4px 16px rgba(0,0,0,0.35)",
        pointerEvents: "none",
        transition: "opacity 0.25s ease",
      });
      document.body.appendChild(toast);
    }
    toast.textContent = msg;
    toast.style.opacity = "1";
    clearTimeout(toast._hideTimer);
    toast._hideTimer = setTimeout(() => {
      toast.style.opacity = "0";
    }, 2200);
  }

  function resumeVideo() {
    if (!settings.autoResume) return;
    setTimeout(() => {
      // 1. Direct HTML5 <video> element (works inside standard & shadow DOM players)
      const video = document.querySelector("video");
      if (video && video.paused && !video.ended) {
        video.play().catch(() => {
          // 2. Fallback: click Bilibili's play button
          const playBtn = document.querySelector(
            ".bpx-player-ctrl-play, .bilibili-player-video-btn-start"
          );
          if (playBtn && isVisible(playBtn)) playBtn.click();
        });
        return;
      }
      // If paused inside bpx-player state class, click play button
      const pausedState = document.querySelector(".bpx-state-paused");
      if (pausedState) {
        const playBtn = document.querySelector(".bpx-player-ctrl-play");
        if (playBtn && isVisible(playBtn)) playBtn.click();
      }
    }, 220);
  }

  function incrementCounter() {
    settings.closedCount = (settings.closedCount || 0) + 1;
    if (chrome?.storage?.local) {
      chrome.storage.local.set({ closedCount: settings.closedCount });
    }
  }

  const LOG = (...args) => console.log("[BilibiliCloser]", ...args);
  LOG("Loaded on", window.location.href);

  function queryAllDeep(root, selector, out = []) {
    if (!root) return out;
    try {
      out.push(...root.querySelectorAll(selector));
    } catch (_) {}
    const all = root.querySelectorAll ? root.querySelectorAll("*") : [];
    for (const el of all) {
      if (el.shadowRoot) queryAllDeep(el.shadowRoot, selector, out);
    }
    return out;
  }

  function findLoginModalFallback() {
    // Search both light DOM and shadow DOM for visible modal containing login text cues
    const overlays = queryAllDeep(
      document,
      "div, section, aside, [role='dialog']"
    );
    let best = null;
    let bestArea = Infinity;
    for (const el of overlays) {
      if (!isVisible(el)) continue;
      const rect = el.getBoundingClientRect();
      if (rect.width < 320 || rect.width > 1200 || rect.height < 220 || rect.height > 800) continue;
      const text = (el.innerText || el.textContent || "").toLowerCase();
      if (LOGIN_TEXT_CUES.some((cue) => text.includes(cue))) {
        const area = rect.width * rect.height;
        if (area < bestArea) {
          bestArea = area;
          best = el;
        }
      }
    }
    return best;
  }

  function tryCloseLoginPopup(force = false) {
    if (!settings.enabled && !force) return { closed: false, reason: "disabled" };
    const now = Date.now();
    if (!force && now - lastActionTs < 800) return { closed: false, reason: "throttled" };

    // 1. Fast path: known Bilibili close button selectors (light + shadow DOM)
    for (const sel of CLOSE_SELECTORS) {
      const matches = queryAllDeep(document, sel);
      const btn = matches.find((el) => isVisible(el));
      if (btn) {
        LOG("Found close button via selector:", sel, btn);
        lastActionTs = now;
        btn.click();
        incrementCounter();
        resumeVideo();
        showToast("Closed Bilibili login popup & resumed playback");
        return { closed: true, method: sel };
      }
    }

    // 2. Fallback: detect modal by Chinese/English login text cues and click its top-right close element
    const modal = findLoginModalFallback();
    if (modal) {
      const mRect = modal.getBoundingClientRect();
      LOG("Found login modal via text cue:", modal.className, mRect);
      let closeTarget = null;
      const candidates = queryAllDeep(modal, "div, button, span, svg, i, a");
      for (const c of candidates) {
        if (!isVisible(c)) continue;
        const r = c.getBoundingClientRect();
        if (
          r.width >= 12 && r.width <= 56 &&
          r.height >= 12 && r.height <= 56 &&
          r.left >= mRect.right - 95 &&
          r.top <= mRect.top + 95
        ) {
          closeTarget = c;
          break;
        }
      }
      lastActionTs = now;
      if (closeTarget) {
        LOG("Clicking top-right close element:", closeTarget);
        closeTarget.click();
      } else {
        LOG("No close button found inside modal; hiding modal directly");
        modal.style.display = "none";
      }
      incrementCounter();
      resumeVideo();
      showToast("Closed Bilibili login popup & resumed playback");
      return { closed: true, method: closeTarget ? "top-right-click" : "hide-modal" };
    }

    if (force) LOG("Manual scan: no visible login modal found");
    return { closed: false, reason: "no-modal-found" };
  }

  if (chrome?.runtime?.onMessage) {
    chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
      if (msg?.type === "FORCE_CLOSE_NOW") {
        sendResponse(tryCloseLoginPopup(true));
      }
    });
  }

  loadSettings();

  // Watch DOM mutations for instant reaction when Bilibili injects the login modal
  const observer = new MutationObserver(() => {
    tryCloseLoginPopup();
  });
  observer.observe(document.documentElement || document.body, {
    childList: true,
    subtree: true,
  });

  // Periodic safety net (every 1s) in case modal visibility toggles via CSS class
  setInterval(tryCloseLoginPopup, 1000);
  tryCloseLoginPopup();
})();
