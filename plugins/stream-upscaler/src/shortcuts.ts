/**
 * Ctrl + Alt + key shortcuts. If the keyboard layout has its own character on that combination, Chromium on Windows
 * reports AltGraph and hides both Ctrl and Alt. On a Slovak keyboard this happens with P (an apostrophe), for example.
 * The left Alt reveals that it was a shortcut, so the right AltGr keeps typing characters.
 */
export function createShortcuts(actions: Readonly<Record<string, () => void>>): (event: KeyboardEvent) => void {
  let lastAlt = "";
  return (event) => {
    if (event.key === "Alt" || event.key === "AltGraph") lastAlt = event.code;
    const hidden = event.getModifierState("AltGraph") && lastAlt === "AltLeft";
    const pressed = (event.ctrlKey && event.altKey) || hidden;
    if (!pressed || event.repeat) return;
    const action = actions[event.code];
    if (!action) return;
    event.preventDefault();
    action();
  };
}
