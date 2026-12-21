const enabledEl = document.getElementById("enabled");
const autoResumeEl = document.getElementById("autoResume");
const closedCountEl = document.getElementById("closedCount");
const resetBtn = document.getElementById("resetBtn");

function refresh() {
  chrome.storage.local.get(
    { enabled: true, autoResume: true, closedCount: 0 },
    (res) => {
      enabledEl.checked = !!res.enabled;
      autoResumeEl.checked = !!res.autoResume;
      closedCountEl.textContent = String(res.closedCount || 0);
    }
  );
}

enabledEl.addEventListener("change", () => {
  chrome.storage.local.set({ enabled: enabledEl.checked });
});

autoResumeEl.addEventListener("change", () => {
  chrome.storage.local.set({ autoResume: autoResumeEl.checked });
});

const testBtn = document.getElementById("testBtn");
const testStatus = document.getElementById("testStatus");

resetBtn.addEventListener("click", () => {
  chrome.storage.local.set({ closedCount: 0 }, refresh);
});

testBtn.addEventListener("click", () => {
  chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
    const tab = tabs && tabs[0];
    if (!tab?.id) {
      testStatus.textContent = "No active tab";
      return;
    }
    chrome.tabs.sendMessage(tab.id, { type: "FORCE_CLOSE_NOW" }, (resp) => {
      if (chrome.runtime.lastError) {
        testStatus.textContent = "Refresh Bilibili tab first!";
        return;
      }
      testStatus.textContent = resp?.closed
        ? `Closed (${resp.method})`
        : `No popup (${resp?.reason || "none"})`;
      refresh();
    });
  });
});

refresh();
