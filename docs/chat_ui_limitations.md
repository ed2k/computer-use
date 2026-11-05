# WeChat Desktop UI Accessibility Limitations

This document details the architectural and accessibility limitations discovered when inspecting and automating WeChat macOS desktop client via `agent-desktop` (and macOS Accessibility / `AXUIElement` APIs).

---

## 1. Author Name (Sender Label) & Avatar Not Exposed in Accessibility Tree

### Observation
In the active conversation view (right column), each message bubble is visually preceded by:
1. **Sender Avatar (Icon)** to the left.
2. **Sender Nickname (Author Name)** immediately above the message bubble.

### Technical Limitation
When inspecting the accessibility hierarchy via `agent-desktop snapshot`, `agent-desktop find`, or raw macOS `AXUIElementCopyAttributeValue`:
* **Avatar Icons (`AXImage`):** Are completely omitted from the accessibility tree.
* **Sender Nicknames (`AXStaticText`):** Are **not** exposed as separate accessibility nodes or element titles.
* **Child Hierarchy:** `chat_message_list` contains flat child cells with `ax_identifier == "chat_bubble_item_view"`. None of these cells possess child elements, sub-views, or author metadata properties.
* **Only Quoted Senders Exist in Accessibility:** The only time a sender's name appears in the accessibility tree is when a message quotes another user's message, formatted inline as:
  ```text
  Quote <Quoted User>'s message: <Quoted text>
  ```
  The direct author of the outgoing/incoming message itself is omitted from accessibility.

### Workaround
To associate an author with each message bubble, use a hybrid visual approach:
* Take a window screenshot via `agent-desktop screenshot`.
* Run on-device OCR (e.g. Apple Vision framework via `VNRecognizeTextRequest` or Tesseract).
* Extract text blocks positioned at $X \approx 760$ immediately above the vertical bounds of each corresponding `chat_bubble_item_view`.

---

## 2. Bottom-Most Message Viewport Cutoff (0x0 Bounds)

### Observation
`agent-desktop snapshot` frequently returns `null` or empty strings (`""`) for the bottom-most message cell in `chat_message_list`.

### Technical Limitation
* WeChat implements list virtualization where cells near the bottom divider (bordering `chat_input_field`) are marked with state `offscreen` and zero-sized bounding boxes (`width: 0.0, height: 0.0`).
* In `agent-desktop snapshot`, elements with unmeasured/zero bounds have their text attributes serialized as `null` or excluded from `-i` (interactive) trees.
* However, the underlying accessibility element *does* have its message text stored in `AXTitle`.

### Workaround
Directly query `AXTitle` on all `chat_bubble_item_view` cells using native macOS accessibility bindings (or scroll down slightly before capturing the snapshot).

---

## 3. Virtualized List Node Alternation Across Snapshot Cycles

### Observation
Consecutive snapshot queries on `chat_message_list` alternate between two virtualized states:
* **State A:** Top partially visible bubble present; bottom bubble unmeasured/empty.
* **State B:** Bottom bubble measured; top partially visible bubble omitted from the tree.

### Workaround
Maintain a cumulative set of seen messages and perform suffix-to-prefix overlapping alignment across snapshots to prevent false-positive "new message" trigger events.

---

## 4. Multi-Process Architecture & `AMBIGUOUS_TARGET`

### Observation
Running `agent-desktop snapshot --app WeChat` occasionally fails with:
```text
AMBIGUOUS_TARGET: Multiple application instances matched 'WeChat'
```
or attempts to snapshot helper windows that fail with:
```text
ACTION_NOT_SUPPORTED: Window 'w-8569' exists but is not exposed through accessibility
```

### Technical Limitation
WeChat launches multiple auxiliary renderer processes (`WeChatAppEx`) with the same bundle identity and application name for Mini Programs, WebViews, and crash reporters. Several of these windows exist in macOS Window Server (`list-windows`) with `accessible: false`.

### Workaround
* Always use `agent-desktop list-windows` to resolve windows before snapshotting.
* Filter candidates strictly where `accessible == true` and window dimensions indicate a main chat interface (`width >= 400` and `height >= 400`).
* Pass `--window-id <id>` explicitly to `agent-desktop snapshot` rather than targeting by process name (`--app WeChat`).

