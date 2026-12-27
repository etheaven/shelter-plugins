/** Stretches the video over its whole frame, whatever size Discord gave it. */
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
 * The stream across the whole monitor. Even in full screen, Discord keeps the participant bar under the stream, so on
 * a 1080p monitor the picture is only about 1400×790. So the video frame itself goes full screen, with the plugin's canvas.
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

  /** Must be called directly from a click, otherwise the browser refuses. */
  async toggle() {
    if (this.frame) await this.target.exitFullscreen();
    else await this.video.parentElement?.requestFullscreen();
  }

  dispose() {
    this.target.removeEventListener("fullscreenchange", this.handleChange);
    if (!this.frame) return;
    this.restore();
    if (this.target.fullscreenElement) this.target.exitFullscreen().catch(() => {}); // the window is already closing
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
