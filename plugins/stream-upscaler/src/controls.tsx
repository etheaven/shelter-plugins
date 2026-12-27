import type { JSX } from "solid-js";
import { For, Show } from "solid-js";

declare module "solid-js" {
  namespace JSX {
    // Solid handles a plain onClick on the document, which clicks on the controls deliberately never reach.
    interface CustomEvents {
      click: MouseEvent;
      mousedown: MouseEvent;
      input: InputEvent;
      change: Event;
    }
  }
}

export interface ControlSettings {
  enabled: boolean;
  compare: boolean;
  sharpness: number;
  vivid: number;
}

interface ControlsProps {
  settings: ControlSettings;
  expanded: boolean;
  status: string;
  onFullscreen: () => void;
}

const PANEL: JSX.CSSProperties = {
  display: "flex",
  "flex-direction": "column",
  "align-items": "center",
  gap: "8px",
  width: "max-content",
  padding: "8px 14px",
  "border-radius": "12px",
  background: "rgba(0, 0, 0, 0.8)",
  color: "#fff",
  font: "500 13px/1.4 sans-serif",
  "user-select": "none",
  "-webkit-app-region": "no-drag",
};
const ROW: JSX.CSSProperties = { display: "flex", "align-items": "center", gap: "14px" };
const LABEL: JSX.CSSProperties = { display: "flex", "align-items": "center", gap: "8px", "white-space": "nowrap" };
const VALUE: JSX.CSSProperties = { width: "40px", "font-variant-numeric": "tabular-nums" };

const buttonStyle = (active: boolean): JSX.CSSProperties => ({
  padding: "6px 12px",
  border: "0",
  "border-radius": "8px",
  background: active ? "#5865f2" : "#4e5058",
  color: "#fff",
  font: "inherit",
  cursor: "pointer",
});

const SLIDERS = [
  { key: "sharpness", label: "Sharpness" },
  { key: "vivid", label: "Contrast and colour" },
] as const;

/** Buttons and sliders right on top of the stream, so every change is visible at once. */
export function StreamControls(props: ControlsProps) {
  const toggleCompare = () => {
    props.settings.compare = !props.settings.compare;
    if (props.settings.compare) props.settings.enabled = true;
  };
  // Otherwise the button would keep focus and the space bar would press it again during a game.
  const keepFocus = (event: MouseEvent) => event.preventDefault();

  return (
    <div style={PANEL}>
      <Show when={props.expanded}>
        <div style={ROW}>
          <button
            type="button"
            style={buttonStyle(props.settings.enabled)}
            on:mousedown={keepFocus}
            on:click={() => (props.settings.enabled = !props.settings.enabled)}
          >
            Upscaling: {props.settings.enabled ? "on" : "off"}
          </button>
          <button
            type="button"
            style={buttonStyle(props.settings.compare)}
            on:mousedown={keepFocus}
            on:click={toggleCompare}
          >
            Compare
          </button>
          <button type="button" style={buttonStyle(false)} on:mousedown={keepFocus} on:click={props.onFullscreen}>
            Full screen
          </button>
          <For each={SLIDERS}>
            {({ key, label }) => (
              <label style={LABEL}>
                {label}
                <input
                  type="range"
                  min={0}
                  max={100}
                  step={5}
                  value={props.settings[key]}
                  style={{ width: "110px", "accent-color": "#5865f2" }}
                  on:input={(event) => (props.settings[key] = event.currentTarget.valueAsNumber)}
                  on:change={(event) => event.currentTarget.blur()}
                />
                <span style={VALUE}>{props.settings[key]}%</span>
              </label>
            )}
          </For>
        </div>
      </Show>
      <div>{props.status}</div>
    </div>
  );
}
