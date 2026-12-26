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
const GPU_HELP = "Zapni v nastaveniach Discordu (v Legcorde Settings → Advanced) hardvérovú akceleráciu a reštartuj ho.";
const PANEL_HELP = "Ovládanie je priamo na streame, stačí nad ním pohnúť myšou.";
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
 * Kópia nastavení pre vykresľovanie. Každé čítanie `store` mimo Solidu založí odber,
 * ktorý sa nezruší, takže čítať ho pri každej snímke by postupne zaplnilo pamäť.
 */
const mirrorOptions = () =>
  createRoot((dispose) => {
    createEffect(() => (options = readOptions()));
    return dispose;
  });

const mountPanel: MountPanel = (host, toggleFullscreen) => {
  const [expanded, setExpanded] = createSignal(false);
  const [status, setStatus] = createSignal("Pripravujem upscaling…");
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
  const message = error instanceof GpuUnavailableError ? `GPU nie je dostupná. ${GPU_HELP}` : String(error);
  // Tá istá chyba sa môže opakovať pri každej snímke, stačí ju ohlásiť raz.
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
    notify(store.enabled ? "Zapnutý" : "Vypnutý");
  },
  KeyP: () => {
    store.compare = !store.compare;
    notify(store.compare ? "Vľavo pôvodný obraz, vpravo upscalovaný" : "Porovnanie vypnuté");
  },
});

function stopOtherCopies() {
  const copies = otherCopies(plugin.id, Object.keys(plugins.loadedPlugins()), plugins.installedPlugins());
  if (!copies.length) return;
  copies.forEach((copy) => plugins.stopPlugin(copy));
  showToast({ title: NAME, content: "Vypol som starú kópiu pluginu, v Shelteri ju môžeš zmazať.", duration: 6000 });
}

/** Kópia nahratá zo súboru alebo s vypnutou aktualizáciou sa nemení. */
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
  return `${lastSeen() ? `Naposledy: ${lastSeen()}.` : "Zatiaľ som žiadny stream nespracoval."} ${PANEL_HELP}`;
};

export const settings = () => (
  <>
    <Text>{statusText()}</Text>
    <SwitchItem checked={store.enabled} onChange={(value) => (store.enabled = value)} note="Skratka: Ctrl + Alt + U">
      Upscalovať streamy
    </SwitchItem>
    <Show when={store.enabled}>
      <SelectItem
        label="Metóda"
        value={store.mode}
        onChange={(value) => (store.mode = value as Mode)}
        note="Neurónová sieť je učená na hrách a drobnom texte. FSR je slabší, ale šetrí batériu."
      >
        <SelectOption value="ai">Neurónová sieť</SelectOption>
        <SelectOption value="fsr">AMD FSR 1.0</SelectOption>
      </SelectItem>
      <SelectItem
        label="Kvalita siete"
        value={store.detail}
        onChange={(value) => (store.detail = value as Detail)}
        note="Automaticky zmeria grafickú kartu a vyberie najlepšiu sieť, ktorú stíha."
      >
        <SelectOption value="auto">Automaticky</SelectOption>
        <SelectOption value="high">Podrobná: najčitateľnejší text</SelectOption>
        <SelectOption value="light">Ľahká</SelectOption>
      </SelectItem>
      <SelectItem
        label="Plynulosť (medzisnímky)"
        value={store.smooth}
        onChange={(value) => (store.smooth = value as SmoothMode)}
        note="Dopočíta snímky medzi tie, ktoré prišli. Obraz sa oneskorí asi o 30 ms."
      >
        <SelectOption value="auto">Automaticky: z 30 na 60 fps</SelectOption>
        <SelectOption value="max">Maximum: vždy dvojnásobok, ak ho displej ukáže</SelectOption>
        <SelectOption value="off">Vypnuté</SelectOption>
      </SelectItem>
      <Header tag={HeaderTags.HeadingSM}>Doostrenie: {store.sharpness} %</Header>
      <Slider min={0} max={100} step={5} value={store.sharpness} onInput={(value) => (store.sharpness = value)} />
      <Header tag={HeaderTags.HeadingSM}>Kontrast a farby: {store.vivid} %</Header>
      <Slider min={0} max={100} step={5} value={store.vivid} onInput={(value) => (store.vivid = value)} />
      <SwitchItem
        checked={store.compare}
        onChange={(value) => (store.compare = value)}
        note="Ľavá polovica ostane pôvodná, pravá je upscalovaná. Skratka: Ctrl + Alt + P"
      >
        Porovnanie pred a po
      </SwitchItem>
    </Show>
  </>
);
