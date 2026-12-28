# shelter plugins

Plugins for [shelter](https://shelter.uwu.network/), a Discord client mod. The project started from the official [uwu/shelter-template](https://github.com/uwu/shelter-template).

## Quick start

Legcord always loads shelter, even when only Vencord is selected as its mod. Nothing else needs to be installed.

```sh
npm i
npx lune dev plugins/hello-world
```

In Discord: **Settings → Shelter → Settings → Developer Tools → Lune Dev Mode**. A green toast appears. The plugin reloads by itself every time you save a file.

Console (DevTools) in Legcord: `Cmd+Option+I`. The whole API is there under `shelter`.

## Plugins

### Stream Upscaler

Upscales the stream you are watching to your display's resolution on your GPU, sharpens it, cleans up small text and computes in-between frames (30 → 60 fps). Works in Legcord and in regular Discord with shelter, on Apple and NVIDIA, in full screen and in a popout window.

**Installation**

1. Turn on hardware acceleration: Legcord → Settings → Advanced → Hardware acceleration, in regular Discord Settings → Advanced. Restart it.
2. *Shelter → Settings → Add Plugin*, paste `https://etheaven.github.io/shelter-plugins/stream-upscaler` and turn it on. It downloads new versions by itself when Discord starts and every half hour while you are not watching anything. To update right away, use the *Check for update* icon next to the plugin, no Discord restart needed.

**The controls** are on the stream itself. For the first 8 seconds the top of the stream shows your card, the resolution and the real fps. Move the mouse over the stream to get buttons for turning it off, comparing with the original picture and **full screen**, plus sliders for sharpness and contrast. Discord's own full screen keeps the participant bar at the bottom, which leaves the stream only about 1400 px wide on a 1080p monitor. The plugin's button really fills the whole monitor, press Esc to go back. Shortcuts: `Ctrl + Alt + U` turns it on and off, `Ctrl + Alt + P` compares. Everything else is in the plugin settings, but Discord hides the stream while those are open.

**Text.** The network draws 1080p directly from 720p, so letters land on the monitor's pixels. It remembers previous frames and uses them to piece together text that compression erases in places while the background moves. It recognises text on its own and the sharpness slider leaves it alone, otherwise the letters would get thicker.

Text in windows is harder than in-game chat. The League client, champion select or a browser does not grow with the monitor's resolution, so in a 720p stream its letters are often only 5 to 8 pixels tall. The network has learned on hundreds of such screens in about a hundred fonts. Where a letter cannot be made out, it leaves it slightly blurred instead of drawing a sharp wrong one.

**Measurements** on six LoL clips the network has never seen: 430 lines of chat, 11 to 18 px, 720p30, 2.5 to 4 Mb/s, default settings. Readability is the share of characters that the macOS OCR reads at 1080p.

| | All text | 11 to 13 px | 14 to 18 px | Lines without a mistake |
|---|---|---|---|---|
| Original in 1080p | 99.4% | 99.3% | 99.5% | 405 |
| Without the plugin | 90.7% | 85.6% | 94.7% | 267 |
| Previous detailed network (desktop) | 95.3% | 92.5% | 97.5% | 297 |
| **Sparse network (desktop)** | **94.9%** | **92.2%** | **97.1%** | **297** |
| Previous medium network (Apple) | 93.8% | 90.3% | 96.6% | 290 |
| **Sparse network (Apple)** | **93.5%** | **90.1%** | **96.1%** | **282** |

The same for windows: 458 lines on 14 screens laid out like the League client, champion select and web pages, on 1080p and 1440p desktops, half of them in fonts the networks have never seen. Sizes are font heights in the 720p stream.

| | All text | Under 6 px | 6 to 7.5 px | 7.5 to 9 px | Over 9 px | Lines without a mistake |
|---|---|---|---|---|---|---|
| Original in 1080p | 98.5% | 94.9% | 99.0% | 99.5% | 99.9% | 422 |
| Without the plugin | 83.2% | 53.0% | 82.8% | 94.0% | 98.4% | 249 |
| Previous detailed network (desktop) | 88.8% | 67.6% | 90.2% | 94.5% | 99.4% | 296 |
| **Sparse network (desktop)** | **88.9%** | **65.3%** | **91.7%** | **95.3%** | **99.4%** | **299** |
| Previous medium network (Apple) | 88.4% | 63.4% | 91.8% | 94.8% | 99.4% | 299 |
| **Sparse network (Apple)** | **88.7%** | **65.0%** | **91.6%** | **94.9%** | **99.2%** | **289** |

| GPU time per stream frame | Previous version | This version |
|---|---|---|
| RTX 4060 Ti (imitated on an RTX 4090), 1080p | 21.3 ms | **8.5 ms** |
| Apple M4 Pro, 3024×1701 | 19.1 ms | **10.4 ms** |

This is everything together: upscaling, sharpening and one in-between frame. A card that cannot run the network in time gets AMD FSR instead, and so does a stream that is too demanding for it, such as 1080p60 across a whole MacBook display. When the card stops keeping up, frame interpolation is paused first and text stays sharp.

**After installation and after every new version**, the first stream has to compile the network for your card. FSR does the upscaling meanwhile and the status on the stream says that the network is getting ready. It takes about 10 to 20 seconds. Only a few shaders are compiled at a time, so that neither Discord nor your game stutters.

**Why it is fast**

- Most weights of the network are zero. They were removed during training by how little they matter and how much time they cost, then the rest learned to make up for them. The remaining ones are numbers right in the shader code, so the zero ones are never computed, and channels nobody needs are never read or written.
- Apple chips and desktop cards have a network of their own size, because each is slowed down by something else.
- Layers with stride 2 read "folded" textures, in which 2×2 pixels lie in one point. Cards read textures four to five times faster when neighbouring invocations read neighbouring pixels.
- The small layers of the interpolation network mostly waited for memory. Now several invocations share one output and each of them computes several distant pixels with the weights it has already loaded.

**How it is built:** `watcher` finds a live video, `manager` holds the GPU and the networks, `overlay` the canvas, `panel` and `controls` the controls on the stream, `network` and `pipeline` upscale, `interpolation/` computes the in-between frames. The networks are trained on game footage and on windows full of text, compressed the way Discord does it.

## Commands

| What | Command |
|---|---|
| New plugin | `cd plugins && npx lune init my-plugin --author etheaven --desc "What it does"` |
| Development with hot reload | `npx lune dev plugins/my-plugin` |
| Build all into `dist/` | `npx lune ci` |
| Tests and type check | `npm test`, `npm run typecheck` |
| Try installing from a URL | `npx http-server dist/ --cors`, in shelter **Add Plugin** → `http://localhost:8080/my-plugin` |

## What a plugin consists of

```
plugins/my-plugin/
  plugin.json   name, author, description
  index.jsx     or .tsx / .js / .ts
```

Optional exports from `index`:

- `onLoad()` is called after the plugin is turned on. Code at the top level of the file runs before it.
- `onUnload()` is called after it is turned off. Not needed if everything goes through `shelter.plugin.scoped`.
- `settings` is a Solid component, shown under the cog icon.

The UI is written in [Solid](https://www.solidjs.com/tutorial/), not React. The JSX looks the same, but state is made of signals (`count()`), not hooks.

## The API you will use

| API | What for |
|---|---|
| `shelter.plugin.scoped.*` | subscribe, intercept, observeDom, patcher, CSS. Cleans up by itself when the plugin is turned off |
| `shelter.plugin.store` | persistent data. Saved when a top-level key changes |
| `shelter.flux.storesFlat` | Discord's data: `UserStore`, `ChannelStore`, `MessageStore`… |
| `shelter.flux.awaitStore(name)` | when you need a store right at startup |
| `shelter.http` | requests to the Discord API and changing them |
| `shelter.util.getFiber`, `reactFiberWalker` | get data (a message, a user) from an HTML element |
| `shelter.ui` | ready-made components in Discord's style, toasts, modals |

## Four basic patterns

**1. React to an event**

```js
shelter.plugin.scoped.flux.subscribe("MESSAGE_CREATE", ({ message, channelId }) => {});
```

To find event names, turn on *Log FluxDispatcher events to the console* in Developer Tools.

**2. Change or block an event**

```js
shelter.plugin.scoped.flux.intercept((dispatch) => {
  if (dispatch.type === "TYPING_START") return false; // blocks it, you won't see who is typing
});
```

**3. Change an outgoing request**

```js
shelter.plugin.scoped.http.intercept("post", /\/channels\/\d+\/messages/, (req, send) => {
  if (typeof req.body?.content === "string") req.body.content = req.body.content.replaceAll(":(", ":)");
  return send(req);
});
```

**4. Draw something into the page**

```js
const { getFiber, reactFiberWalker } = shelter.util;

function addUsername(el) {
  el.dataset.myPlugin = "1"; // so that the element is not processed twice
  const message = reactFiberWalker(getFiber(el), "message", true)?.pendingProps?.message;
  if (message) el.append(` (${message.author.username})`);
}

for (const type of ["MESSAGE_CREATE", "CHANNEL_SELECT", "LOAD_MESSAGES_SUCCESS"])
  shelter.plugin.scoped.flux.subscribe(type, () => {
    const stop = shelter.observeDom("[id^=message-username-]:not([data-my-plugin])", addUsername);
    setTimeout(stop, 500);
  });
```

## Pitfalls

1. **Settings from the first run are lost.** Right after installation `plugin.store` is a plain object: the UI does not react to it, changes do not survive a restart and `flushStore()` throws. After installing a plugin, turn it off and on once. This is a bug in shelter (`createStorage` in `packages/shelter/src/plugins.tsx`), verified on 26 December 2026.
2. **Dev Mode has no persistent data.** When `lune dev` ends, the `store` of the plugin under development is deleted.
3. **`observeDom` does not finish the whole batch once cancelled**, although the documentation says it does. When two different parent elements change at once, you get only the first one. That is why pattern 4 stops observing with a timer and not in the callback.
4. **Mistakes in the official guide:** `message.author_id` does not exist, `message.author.id` is correct. `SwitchItem` has `checked`, `value` is deprecated. `SelectItem` takes its heading in `label` and its options are its children.
5. **A text filter in `http.intercept` is an exact match** of the whole URL. Use a RegExp to match part of it.
6. **A change inside an object may not be saved.** For `store.a.b = 1` the documentation recommends calling `flushStore()`.
7. **Do not read `store` in a loop.** Every read outside Solid creates a subscription that is never removed. Copy the values into a plain variable with `createEffect`.
8. **NVIDIA and Apple want opposite shaders.** Many weights placed directly in the code are three times faster on NVIDIA and three times slower on Apple than a uniform. Always measure on both.
9. **Ctrl + Alt shortcuts may not arrive on some keyboards.** If the combination has its own character (on a Slovak keyboard P is an apostrophe), Chromium on Windows reports `AltGraph` and both `ctrlKey` and `altKey` are `false`. The solution is in `plugins/stream-upscaler/src/shortcuts.ts`.
10. **Do not cover a video with a fully opaque canvas.** Chromium then almost stops updating the video. Set the WebGPU canvas to `alphaMode: "premultiplied"`.

## Publishing

Every push to `main` runs `.github/workflows/deploy.yml`: it checks types, runs the tests, builds the plugins and puts them on GitHub Pages. *Settings → Pages → Source: GitHub Actions* has to be turned on.

A plugin is installed from `https://<name>.github.io/<repo>/my-plugin` and updates itself when Discord starts. The main page lists the plugins, clicking one copies its address.

## Risks

- Client mods are against Discord's terms of service. The riskiest thing is sending your own requests through `shelter.http.get/post/…`, they look like a selfbot.
- A plugin has access to your whole account. Read other people's plugins before installing them.

## Sources

- [Guides](https://shelter.uwu.network/guides/), [API](https://shelter.uwu.network/reference), [UI components](https://shelter.uwu.network/ui)
- [shelter source code](https://github.com/uwu/shelter), the documentation is in `packages/shelter-docs/docs`
