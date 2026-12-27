import assert from "node:assert/strict";
import { test } from "node:test";
import {
  isLiveVideo,
  watchDocuments,
  watchLiveVideos,
  type PopoutWindows,
} from "../../plugins/stream-upscaler/src/watcher.ts";

const stream = (tracks: number) => ({ getVideoTracks: () => Array(tracks).fill({}) });
const video = (srcObject: unknown) => ({ nodeName: "VIDEO", srcObject }) as unknown as HTMLVideoElement;

class FakeDocument extends EventTarget {
  videos: unknown[];
  constructor(videos: unknown[] = []) {
    super();
    this.videos = videos;
  }
  querySelectorAll() {
    return this.videos;
  }
  emit(type: string, target: unknown) {
    const event = new Event(type);
    Object.defineProperty(event, "target", { value: target });
    this.dispatchEvent(event);
  }
}
const asDocument = (fake: FakeDocument) => fake as unknown as Document;

test("only a video with a MediaStream and a picture counts as live", () => {
  assert.equal(isLiveVideo(video(stream(1))), true);
  assert.equal(isLiveVideo(video(stream(0))), false);
  assert.equal(isLiveVideo(video(null)), false);
  assert.equal(isLiveVideo({ nodeName: "AUDIO", srcObject: stream(1) }), false);
  assert.equal(isLiveVideo(null), false);
});

test("finds existing and later started videos, and stays quiet once stopped", () => {
  const existing = video(stream(1));
  const later = video(stream(1));
  const fake = new FakeDocument([existing, video(null)]);
  const seen: unknown[] = [];
  const stop = watchLiveVideos(asDocument(fake), (item) => seen.push(item));
  fake.emit("playing", later);
  assert.deepEqual(seen, [existing, later]);
  stop();
  fake.emit("playing", later);
  assert.equal(seen.length, 2);
});

test("attaches to a popout window and detaches once it closes", () => {
  const main = asDocument(new FakeDocument());
  const popout = { closed: false, document: asDocument(new FakeDocument()) };
  const windows = new Map<string, unknown>();
  const listeners = new Set<() => void>();
  const store: PopoutWindows = {
    getWindowKeys: () => [...windows.keys()],
    getWindow: (key) => windows.get(key) as Window,
    addChangeListener: (listener) => listeners.add(listener),
    removeChangeListener: (listener) => listeners.delete(listener),
  };
  const attached = new Set<Document>();
  const stop = watchDocuments(main, store, (target) => {
    attached.add(target);
    return () => attached.delete(target);
  });
  const change = () => listeners.forEach((listener) => listener());

  assert.deepEqual([...attached], [main]);
  windows.set("call", popout);
  change();
  assert.deepEqual([...attached], [main, popout.document]);
  popout.closed = true;
  change();
  assert.deepEqual([...attached], [main]);
  stop();
  assert.equal(attached.size, 0);
  assert.equal(listeners.size, 0);
});

test("works without PopoutWindowStore too", () => {
  let detached = 0;
  watchDocuments(asDocument(new FakeDocument()), undefined, () => () => detached++)();
  assert.equal(detached, 1);
});
