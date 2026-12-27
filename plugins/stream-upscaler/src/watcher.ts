/** Video events do not bubble, but they do pass through the document in the capture phase. */
const VIDEO_EVENTS = ["loadedmetadata", "playing", "resize"] as const;
const CAPTURE = { capture: true };

/** A live stream has a MediaStream as its source, ordinary videos in messages have a URL. */
export function isLiveVideo(node: unknown): node is HTMLVideoElement {
  const video = node as Partial<HTMLVideoElement> | null;
  if (video?.nodeName !== "VIDEO") return false;
  const stream = video.srcObject as MediaStream | null | undefined;
  return typeof stream?.getVideoTracks === "function" && stream.getVideoTracks().length > 0;
}

/** Calls `onVideo` for every live video in the document, possibly repeatedly. Returns a function that stops it. */
export function watchLiveVideos(target: Document, onVideo: (video: HTMLVideoElement) => void): () => void {
  const check = (node: unknown) => {
    if (isLiveVideo(node)) onVideo(node);
  };
  const onEvent = (event: Event) => check(event.target);
  for (const type of VIDEO_EVENTS) target.addEventListener(type, onEvent, CAPTURE);
  target.querySelectorAll("video").forEach(check);
  return () => {
    for (const type of VIDEO_EVENTS) target.removeEventListener(type, onEvent, CAPTURE);
  };
}

export interface PopoutWindows {
  getWindowKeys(): string[];
  getWindow(key: string): Window | undefined;
  addChangeListener(listener: () => void): void;
  removeChangeListener(listener: () => void): void;
}

/** Runs `attach` for the main window and for every popout window Discord opens. */
export function watchDocuments(
  main: Document,
  popouts: PopoutWindows | undefined,
  attach: (target: Document) => () => void,
): () => void {
  const active = new Map<Document, () => void>([[main, attach(main)]]);

  const sync = () => {
    const open = new Set<Document>([main]);
    for (const key of popouts?.getWindowKeys() ?? []) {
      const popout = popouts?.getWindow(key);
      if (popout && !popout.closed) open.add(popout.document);
    }
    for (const [target, detach] of active) {
      if (open.has(target)) continue;
      detach();
      active.delete(target);
    }
    for (const target of open) if (!active.has(target)) active.set(target, attach(target));
  };

  sync();
  popouts?.addChangeListener(sync);
  return () => {
    popouts?.removeChangeListener(sync);
    active.forEach((detach) => detach());
    active.clear();
  };
}
