/**
 * Skratky Ctrl + Alt + kláves. Ak má rozloženie na tejto kombinácii vlastný znak, Chromium vo Windowse
 * ohlási AltGraph a Ctrl ani Alt už nevidno. Na slovenskej klávesnici je to napríklad P (apostrof).
 * Podľa ľavého Altu sa pozná, že išlo o skratku, a pravý AltGr tak ďalej píše znaky.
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
