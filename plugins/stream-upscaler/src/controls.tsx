import type { JSX } from "solid-js";
import { For, Show } from "solid-js";

declare module "solid-js" {
  namespace JSX {
    // Bežné onClick chytá Solid až na dokumente, kam sa kliknutia z ovládania zámerne nedostanú.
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
  { key: "sharpness", label: "Ostrosť" },
  { key: "vivid", label: "Kontrast a farby" },
] as const;

/** Tlačidlá a posuvníky priamo nad streamom, aby bolo každú zmenu hneď vidno. */
export function StreamControls(props: ControlsProps) {
  const toggleCompare = () => {
    props.settings.compare = !props.settings.compare;
    if (props.settings.compare) props.settings.enabled = true;
  };
  // Bez toho by tlačidlo ostalo označené a medzerník by ho pri hre stláčal znova.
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
            Upscaling: {props.settings.enabled ? "zapnutý" : "vypnutý"}
          </button>
          <button
            type="button"
            style={buttonStyle(props.settings.compare)}
            on:mousedown={keepFocus}
            on:click={toggleCompare}
          >
            Porovnať
          </button>
          <button type="button" style={buttonStyle(false)} on:mousedown={keepFocus} on:click={props.onFullscreen}>
            Celá obrazovka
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
                <span style={VALUE}>{props.settings[key]} %</span>
              </label>
            )}
          </For>
        </div>
      </Show>
      <div>{props.status}</div>
    </div>
  );
}
