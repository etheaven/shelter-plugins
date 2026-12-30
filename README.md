# Stream Upscaler

A plugin for [shelter](https://shelter.uwu.network/), a Discord client mod. It upscales the stream you are watching to your display's resolution on your GPU, sharpens it, cleans up small text and computes in-between frames (30 → 60 fps). Works in Legcord and in regular Discord with shelter, on Apple and NVIDIA, in full screen and in a popout window.

## Installation

1. Get shelter. Legcord always loads it, even when only Vencord is selected as its mod, so nothing else needs to be installed there. For regular Discord follow the [shelter guide](https://shelter.uwu.network/guides/).
2. Turn on hardware acceleration: Legcord → Settings → Advanced → Hardware acceleration, in regular Discord Settings → Advanced. Restart it.
3. *Shelter → Settings → Add Plugin*, paste `https://etheaven.github.io/shelter-plugins/stream-upscaler` and turn it on.

It downloads new versions by itself when Discord starts and every half hour while you are not watching anything. To update right away, use the *Check for update* icon next to the plugin, no Discord restart needed.

After installation and after every new version, the first stream has to compile the network for your card. FSR does the upscaling meanwhile and the status on the stream says that the network is getting ready. It takes about 10 to 20 seconds. Only a few shaders are compiled at a time, so that neither Discord nor your game stutters.

## Controls

The controls are on the stream itself. For the first 8 seconds the top of the stream shows your card, the resolution and the real fps. Move the mouse over the stream to get buttons for turning it off, comparing with the original picture and **full screen**, plus sliders for sharpness and contrast. Discord's own full screen keeps the participant bar at the bottom, which leaves the stream only about 1400 px wide on a 1080p monitor. The plugin's button really fills the whole monitor, press Esc to go back. Shortcuts: `Ctrl + Alt + U` turns it on and off, `Ctrl + Alt + P` compares. Everything else is in the plugin settings, but Discord hides the stream while those are open.

## Text

The network draws 1080p directly from 720p, so letters land on the monitor's pixels. It remembers previous frames and uses them to piece together text that compression erases in places while the background moves. It recognises text on its own and the sharpness slider leaves it alone, otherwise the letters would get thicker.

Text in windows is harder than in-game chat. The League client, champion select or a browser does not grow with the monitor's resolution, so in a 720p stream its letters are often only 5 to 8 pixels tall. The network has learned on hundreds of such screens in about a hundred fonts. Where a letter cannot be made out, it leaves it slightly blurred instead of drawing a sharp wrong one.

## Measurements

Measured on six LoL clips the network has never seen: 430 lines of chat, 11 to 18 px, 720p30, 2.5 to 4 Mb/s, default settings. Readability is the share of characters that the macOS OCR reads at 1080p.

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

## Why it is fast

- Most weights of the network are zero. They were removed during training by how little they matter and how much time they cost, then the rest learned to make up for them. The remaining ones are numbers right in the shader code, so the zero ones are never computed, and channels nobody needs are never read or written.
- Apple chips and desktop cards have a network of their own size, because each is slowed down by something else.
- Layers with stride 2 read "folded" textures, in which 2×2 pixels lie in one point. Cards read textures four to five times faster when neighbouring invocations read neighbouring pixels.
- The small layers of the interpolation network mostly waited for memory. Now several invocations share one output and each of them computes several distant pixels with the weights it has already loaded.

## How it is built

Everything is in `plugins/stream-upscaler/src`: `watcher` finds a live video, `manager` holds the GPU and the networks, `overlay` the canvas, `panel` and `controls` the controls on the stream, `network` and `pipeline` upscale, `interpolation/` computes the in-between frames. The networks are trained on game footage and on windows full of text, compressed the way Discord does it.

## Development

| What | Command |
|---|---|
| Install dependencies | `npm i` |
| Development with hot reload | `npx lune dev plugins/stream-upscaler` |
| Tests and type check | `npm test`, `npm run typecheck` |
| Build into `dist/` | `npm run build` |
| Try installing the build | `npx http-server dist/ --cors`, in shelter **Add Plugin** → `http://localhost:8080/stream-upscaler` |

For hot reload turn on *Settings → Shelter → Settings → Developer Tools → Lune Dev Mode* in Discord. The plugin's settings are deleted when `lune dev` ends.

Every push to `main` runs `.github/workflows/deploy.yml`: it checks types, runs the tests, builds the plugin and puts it on GitHub Pages. Installed copies update from there.

## Pitfalls

1. **Settings from the first run are lost.** Right after installation shelter gives a plugin a plain object instead of persistent storage (a bug in `createStorage` in `packages/shelter/src/plugins.tsx`, verified on 26 December 2026). The plugin restarts itself once to get around it, see `persistence.ts`.
2. **Do not read `store` in a loop.** Every read outside Solid creates a subscription that is never removed. `mirrorOptions` in `index.tsx` copies the values into a plain variable.
3. **NVIDIA and Apple want opposite shaders.** Many weights placed directly in the code are three times faster on NVIDIA and three times slower on Apple than a uniform. Always measure on both.
4. **Ctrl + Alt shortcuts may not arrive on some keyboards.** If the combination has its own character (on a Slovak keyboard P is an apostrophe), Chromium on Windows reports `AltGraph` and both `ctrlKey` and `altKey` are `false`. The solution is in `plugins/stream-upscaler/src/shortcuts.ts`.
5. **Do not cover a video with a fully opaque canvas.** Chromium then almost stops updating the video. Set the WebGPU canvas to `alphaMode: "premultiplied"`.

## Risks

Client mods are against Discord's terms of service.

## Credits

Started from the official [uwu/shelter-template](https://github.com/uwu/shelter-template). Frame interpolation is based on RIFE and the fallback upscaler on AMD FSR, licenses are in [THIRD_PARTY.md](plugins/stream-upscaler/THIRD_PARTY.md).
