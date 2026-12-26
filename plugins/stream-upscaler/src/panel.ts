export interface PanelContent {
  /** Rozbalené ovládanie, alebo len riadok so stavom. */
  expand(expanded: boolean): void;
  status(text: string): void;
  dispose(): void;
}

export type MountPanel = (host: HTMLElement, toggleFullscreen: () => void) => PanelContent;

const INTRO_MS = 8000;
const IDLE_MS = 2500;
const REFRESH_MS = 500;
const MOVE_GAP_MS = 100;
/** Na webkameru ani malý náhľad sa ovládanie nezmestí. */
const MIN_WIDTH = 480;
const TOP_GAP = 12;
/** Kliknutie na ovládanie nesmie prejsť na Discord pod ním. */
const SWALLOWED = [
  "click", "dblclick", "contextmenu", "pointerdown", "pointerup", "mousedown", "mouseup", "wheel", "keydown", "keyup",
];

/**
 * Drží ovládanie hore v strede videa. Po štarte streamu ukáže stav, pri pohybe myšou aj tlačidlá.
 * V nastaveniach pluginu by to nešlo, lebo pri nich Discord stream skryje.
 */
export class StreamPanel {
  private readonly video: HTMLVideoElement;
  private readonly target: Document;
  private readonly view: Window;
  private readonly host: HTMLElement;
  private readonly content: PanelContent;
  private hideTimer = 0;
  private nextRefresh = 0;
  private nextMove = 0;
  private visible = false;

  constructor(video: HTMLVideoElement, mount: (host: HTMLElement) => PanelContent) {
    this.video = video;
    this.target = video.ownerDocument;
    this.view = this.target.defaultView!;
    this.host = this.target.createElement("div");
    this.host.dataset.streamUpscalerPanel = "";
    Object.assign(this.host.style, {
      position: "fixed",
      zIndex: "2147483647",
      transform: "translateX(-50%)",
      display: "none",
    });
    for (const type of SWALLOWED) this.host.addEventListener(type, (event) => event.stopPropagation());
    this.content = mount(this.host);
    this.target.addEventListener("pointermove", this.handleMove, { capture: true, passive: true });
  }

  /** Na chvíľu ukáže stav, napríklad po štarte streamu alebo po skratke. */
  flash() {
    this.show(INTRO_MS);
  }

  update(text: string) {
    const now = performance.now();
    if (!this.visible || now < this.nextRefresh) return;
    this.nextRefresh = now + REFRESH_MS;
    this.content.status(text);
    this.place();
  }

  dispose() {
    this.hide();
    this.target.removeEventListener("pointermove", this.handleMove, { capture: true });
    this.content.dispose();
    this.host.remove();
  }

  private readonly handleMove = (event: PointerEvent) => {
    const now = performance.now();
    if (now < this.nextMove) return;
    this.nextMove = now + MOVE_GAP_MS;
    if (!this.isOverVideo(event)) return;
    this.content.expand(true);
    this.show(IDLE_MS);
  };

  private isOverVideo({ clientX, clientY, target }: PointerEvent) {
    // Otvorené okno alebo ponuka Discordu leží nad streamom, tam ovládanie zavadzia.
    if ((target as Element | null)?.closest?.('[role="dialog"], [role="menu"]')) return false;
    const { left, right, top, bottom } = this.video.getBoundingClientRect();
    return clientX >= left && clientX <= right && clientY >= top && clientY <= bottom;
  }

  private show(duration: number) {
    this.visible = true;
    this.nextRefresh = 0;
    this.place();
    this.view.clearTimeout(this.hideTimer);
    this.hideTimer = this.view.setTimeout(() => {
      if (this.host.matches(":hover")) this.show(IDLE_MS);
      else this.hide();
    }, duration);
  }

  private hide() {
    this.visible = false;
    this.view.clearTimeout(this.hideTimer);
    this.host.style.display = "none";
    this.content.expand(false);
  }

  private place() {
    const { left, top, width } = this.video.getBoundingClientRect();
    // Na celej obrazovke vidno len to, čo je vnútri zväčšeného prvku.
    const parent = this.target.fullscreenElement ?? this.target.body;
    if (this.host.parentNode !== parent) parent.append(this.host);
    Object.assign(this.host.style, {
      left: `${left + width / 2}px`,
      top: `${top + TOP_GAP}px`,
      display: width >= MIN_WIDTH ? "block" : "none",
    });
  }
}
