/** Roztiahne video na celý jeho rámček bez ohľadu na rozmery, ktoré mu dal Discord. */
const FILL: Readonly<Record<string, string>> = {
  position: "absolute",
  inset: "0",
  width: "100%",
  height: "100%",
  "max-width": "none",
  "max-height": "none",
  margin: "0",
  "object-fit": "contain",
};

/**
 * Stream cez celý monitor. Discord aj na celej obrazovke nechá pod streamom lištu s účastníkmi, takže na 1080p
 * monitore má obraz len asi 1400×790. Na celú obrazovku preto ide priamo rámček videa aj s plátnom pluginu.
 */
export class Fullscreen {
  private readonly video: HTMLVideoElement;
  private readonly target: Document;
  private frame: Element | null = null;
  private originalStyle = "";

  constructor(video: HTMLVideoElement) {
    this.video = video;
    this.target = video.ownerDocument;
    this.target.addEventListener("fullscreenchange", this.handleChange);
  }

  /** Treba volať priamo z kliknutia, inak to prehliadač nedovolí. */
  async toggle() {
    if (this.frame) await this.target.exitFullscreen();
    else await this.video.parentElement?.requestFullscreen();
  }

  dispose() {
    this.target.removeEventListener("fullscreenchange", this.handleChange);
    if (!this.frame) return;
    this.restore();
    if (this.target.fullscreenElement) this.target.exitFullscreen().catch(() => {}); // okno sa už zatvára
  }

  private readonly handleChange = () => {
    const active = this.target.fullscreenElement;
    if (this.frame && active !== this.frame) this.restore();
    if (!this.frame && active && active === this.video.parentElement) this.fill(active);
  };

  private fill(frame: Element) {
    this.frame = frame;
    this.originalStyle = this.video.style.cssText;
    for (const [name, value] of Object.entries(FILL)) this.video.style.setProperty(name, value, "important");
  }

  private restore() {
    this.frame = null;
    this.video.style.cssText = this.originalStyle;
  }
}
