import { createEffect, createRoot, createSignal, Show } from "solid-js";
import { render } from "solid-js/web";
import { StreamControls, type ControlSettings } from "./src/controls.tsx";
import { describeReport } from "./src/describe.ts";
import { otherCopies } from "./src/duplicates.ts";
import { GpuUnavailableError } from "./src/gpu.ts";
import { UpscaleManager } from "./src/manager.ts";
import type { SmoothMode } from "./src/interpolation/policy.ts";
import type { FrameReport, OverlayOptions } from "./src/overlay.ts";
import type { MountPanel } from "./src/panel.ts";
import { restartIfStoreIsDetached } from "./src/persistence.ts";
import type { Detail, Mode } from "./src/pipeline.ts";
import { updateWhenIdle } from "./src/self-update.ts";
import { createShortcuts } from "./src/shortcuts.ts";
import { watchDocuments, watchLiveVideos, type PopoutWindows } from "./src/watcher.ts";

interface Settings extends ControlSettings {
  mode: Mode;
  detail: Detail;
  smooth: SmoothMode;
}

const {
  flux: { storesFlat },
  plugin,
  plugins,
  ui: { Header, HeaderTags, SelectItem, SelectOption, Slider, SwitchItem, Text, ToastColors, showToast },
  util: { log },
} = shelter;

const NAME = "Stream Upscaler";
const GPU_HELP = "Turn on hardware acceleration in Discord settings (in Legcord: Settings → Advanced) and restart it.";
const PANEL_HELP = "The controls are on the stream itself, just move the mouse over it.";
const REPORT_INTERVAL_MS = 500;
const DEFAULTS: Settings = {
  enabled: true,
  mode: "ai",
  detail: "auto",
  smooth: "auto",
  sharpness: 90,
  vivid: 40,
  compare: false,
};

const store = plugin.store as Settings;
for (const [key, value] of Object.entries(DEFAULTS)) plugin.store[key] ??= value;

const [problem, setProblem] = createSignal("");
const [lastSeen, setLastSeen] = createSignal("");
let lastReport = 0;
let options: OverlayOptions | null = null;
let stop = () => {};
let flash = () => {};

function readOptions(): OverlayOptions | null {
  if (!store.enabled) return null;
  return {
    mode: store.mode,
    detail: store.detail,
    smooth: store.smooth,
    sharpness: store.sharpness / 100,
    vivid: store.vivid / 100,
    split: store.compare ? 0.5 : 0,
  };
}

/**
 * A copy of the settings for rendering. Every read of `store` outside Solid creates a subscription
 * that is never removed, so reading it on every frame would slowly fill up the memory.
 */
const mirrorOptions = () =>
  createRoot((dispose) => {
    createEffect(() => (options = readOptions()));
    return dispose;
  });

const mountPanel: MountPanel = (host, toggleFullscreen) => {
  const [expanded, setExpanded] = createSignal(false);
  const [status, setStatus] = createSignal("Getting ready…");
  const dispose = render(
    () => (
      <StreamControls settings={store} expanded={expanded()} status={status()} onFullscreen={toggleFullscreen} />
    ),
    host,
  );
  return { expand: setExpanded, status: setStatus, dispose };
};

function handleReport(report: FrameReport) {
  const now = performance.now();
  if (now - lastReport < REPORT_INTERVAL_MS) return;
  lastReport = now;
  setLastSeen(describeReport(report));
}

function handleError(error: unknown) {
  const message = error instanceof GpuUnavailableError ? `The GPU is not available. ${GPU_HELP}` : String(error);
  // The same error can repeat on every frame, reporting it once is enough.
  if (message === problem()) return;
  log(["[stream-upscaler]", error], "error");
  setProblem(message);
  showToast({ title: NAME, content: message, color: ToastColors.CRITICAL, duration: 10000 });
}

function notify(content: string) {
  showToast({ title: NAME, content, duration: 1500 });
  flash();
}

const handleKey = createShortcuts({
  KeyU: () => {
    store.enabled = !store.enabled;
    notify(store.enabled ? "On" : "Off");
  },
  KeyP: () => {
    store.compare = !store.compare;
    notify(store.compare ? "Left: original, right: upscaled" : "Comparison off");
  },
});

function stopOtherCopies() {
  const copies = otherCopies(plugin.id, Object.keys(plugins.loadedPlugins()), plugins.installedPlugins());
  if (!copies.length) return;
  copies.forEach((copy) => plugins.stopPlugin(copy));
  showToast({ title: NAME, content: "Turned off an old copy of this plugin. You can delete it in Shelter.", duration: 6000 });
}

/** A copy loaded from a file, or one with updates turned off, is left alone. */
async function updateSelf() {
  const { local, update } = plugins.installedPlugins()[plugin.id];
  if (!local && update) await plugins.updatePlugin(plugin.id);
}

function start() {
  stopOtherCopies();
  const stopMirroring = mirrorOptions();
  const manager = new UpscaleManager({
    options: () => options,
    mountPanel,
    onReport: handleReport,
    onError: handleError,
  });
  flash = () => manager.flash();
  const popouts = storesFlat.PopoutWindowStore as unknown as PopoutWindows | undefined;
  const stopWatching = watchDocuments(document, popouts, (target) => {
    const stopVideos = watchLiveVideos(target, (video) => manager.attach(video));
    target.addEventListener("keydown", handleKey, true);
    return () => {
      stopVideos();
      target.removeEventListener("keydown", handleKey, true);
    };
  });
  const stopUpdating = updateWhenIdle({
    isIdle: () => manager.isIdle,
    update: updateSelf,
    onError: (error) => log(["[stream-upscaler]", error], "warn"),
  });
  stop = () => {
    stopUpdating();
    stopWatching();
    manager.stop();
    stopMirroring();
  };
}

export function onLoad() {
  const restart = () => {
    plugins.stopPlugin(plugin.id);
    plugins.startPlugin(plugin.id);
  };
  if (!restartIfStoreIsDetached(plugin.store, plugin.flushStore, restart)) start();
}

export function onUnload() {
  stop();
}

const statusText = () => {
  if (problem()) return problem();
  return `${lastSeen() ? `Last stream: ${lastSeen()}.` : "No stream processed yet."} ${PANEL_HELP}`;
};

export const settings = () => (
  <>
    <Text>{statusText()}</Text>
    <SwitchItem checked={store.enabled} onChange={(value) => (store.enabled = value)} note="Shortcut: Ctrl + Alt + U">
      Upscale streams
    </SwitchItem>
    <Show when={store.enabled}>
      <SelectItem
        label="Method"
        value={store.mode}
        onChange={(value) => (store.mode = value as Mode)}
        note="The neural network is trained on games, windows and small text. FSR is weaker but saves battery."
      >
        <SelectOption value="ai">Neural network</SelectOption>
        <SelectOption value="fsr">AMD FSR 1.0</SelectOption>
      </SelectItem>
      <SelectItem
        label="Network quality"
        value={store.detail}
        onChange={(value) => (store.detail = value as Detail)}
        note="Automatic measures your graphics card and picks the best network it can keep up with."
      >
        <SelectOption value="auto">Automatic</SelectOption>
        <SelectOption value="high">Detailed: most readable text</SelectOption>
        <SelectOption value="light">Light</SelectOption>
      </SelectItem>
      <SelectItem
        label="Smoothness (frame interpolation)"
        value={store.smooth}
        onChange={(value) => (store.smooth = value as SmoothMode)}
        note="Adds computed frames between the received ones. Delays the picture by about 30 ms."
      >
        <SelectOption value="auto">Automatic: 30 to 60 fps</SelectOption>
        <SelectOption value="max">Maximum: always double, if your display can show it</SelectOption>
        <SelectOption value="off">Off</SelectOption>
      </SelectItem>
      <Header tag={HeaderTags.HeadingSM}>Sharpness: {store.sharpness}%</Header>
      <Slider min={0} max={100} step={5} value={store.sharpness} onInput={(value) => (store.sharpness = value)} />
      <Header tag={HeaderTags.HeadingSM}>Contrast and colour: {store.vivid}%</Header>
      <Slider min={0} max={100} step={5} value={store.vivid} onInput={(value) => (store.vivid = value)} />
      <SwitchItem
        checked={store.compare}
        onChange={(value) => (store.compare = value)}
        note="The left half stays original, the right half is upscaled. Shortcut: Ctrl + Alt + P"
      >
        Before and after
      </SwitchItem>
    </Show>
  </>
);
