# Bilibili Login Popup Closer & Auto-Resume (Chrome / Edge Extension)

Cross-platform Manifest V3 extension (works on **Windows, macOS, and Linux** in both **Google Chrome** and **Microsoft Edge**).

## Features
- Watches `*://*.bilibili.com/*` via `MutationObserver` (zero idle CPU).
- Detects mid-video Bilibili login modals in both **Chinese** (`密码登录`, `短信登录`, `扫描二维码`) and **English** (`Scan QR Code to Login`, `Password login`).
- Clicks the modal's close (`×`) button automatically and resumes the paused `<video>` playback.
- Toolbar popup with **Enable/Disable**, **Auto-resume**, and a **Popups closed** counter.

## Install (30 seconds)

### Google Chrome
1. Open `chrome://extensions`
2. Turn on **Developer mode** (top right)
3. Click **Load unpacked** and select this folder:
   `jepa/demos/bilibili_popup_extension`

### Microsoft Edge (Windows or macOS)
1. Open `edge://extensions`
2. Turn on **Developer mode** (left sidebar)
3. Click **Load unpacked** and select this folder:
   `jepa/demos/bilibili_popup_extension`
