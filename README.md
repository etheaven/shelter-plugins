# shelter pluginy

Pluginy pre [shelter](https://shelter.uwu.network/) (mod do Discordu). Projekt vychádza z oficiálnej šablóny [uwu/shelter-template](https://github.com/uwu/shelter-template).

## Rýchly štart

Legcord načítava shelter vždy, aj keď je v ňom ako mod vybraný len Vencord. Nič ďalšie netreba inštalovať.

```sh
npm i
npx lune dev plugins/hello-world
```

V Discorde: **Nastavenia → Shelter → Settings → Developer Tools → Lune Dev Mode**. Vyskočí zelený toast. Po každom uložení súboru sa plugin sám znova načíta.

Konzola (DevTools) v Legcorde: `Cmd+Option+I`. V nej je celé API pod `shelter`.

## Pluginy

### Stream Upscaler

Zväčší sledovaný stream cez GPU na rozlíšenie displeja, doostrí ho, vyčistí drobný text a dopočíta medzisnímky (30 → 60 fps). Je pre Legcord aj bežný Discord so shelterom, pre Apple aj NVIDIU, na celú obrazovku aj do samostatného okna.

**Inštalácia**

1. Zapni hardvérovú akceleráciu: Legcord → Settings → Advanced → Hardware acceleration, v bežnom Discorde Nastavenia → Pokročilé. Reštartuj ho.
2. *Shelter → Settings → Add Plugin*, vlož `https://etheaven.github.io/shelter-plugins/stream-upscaler` a zapni ho. Nové verzie si stiahne sám pri štarte Discordu a každú polhodinu, keď práve nič nepozeráš. Hneď sa dá aktualizovať ikonkou *Check for update* pri plugine, Discord netreba reštartovať.

**Ovládanie** je priamo na streame. Po spustení sa hore na 8 sekúnd ukáže karta, rozlíšenie a skutočné fps. Keď nad streamom pohneš myšou, pribudnú tlačidlá na vypnutie, porovnanie s pôvodným obrazom a **celú obrazovku** a posuvníky ostrosti a kontrastu. Discord na svojej celej obrazovke nechá dole lištu s účastníkmi a stream má na 1080p monitore len asi 1400 px. Tlačidlo pluginu ho dá naozaj cez celý monitor, späť sa ide klávesom Esc. Skratky: `Ctrl + Alt + U` zapne a vypne, `Ctrl + Alt + P` porovná. Zvyšok je v nastaveniach pluginu, tie však stream na ten čas skryjú.

**Text.** Sieť kreslí z 720p priamo 1080p, takže písmená sadnú na pixely monitora. Pamätá si predošlé snímky a text, ktorý kompresia pri pohybe pozadia miestami vymaže, si z nich poskladá. Miesta s textom sama spozná a posuvník ostrosti sa ich netýka, inak by písmená zhrubli.

**Merania** na šiestich záberoch z LoL, ktoré sieť nikdy nevidela: 430 riadkov chatu veľkosti 11 až 18 px, 720p30, 2,5 až 4 Mb/s, predvolené nastavenia. Čitateľnosť je podiel písmen, ktoré na 1080p prečíta OCR v macOS.

| | Všetok text | 11 až 13 px | 14 až 18 px | Riadky bez chyby |
|---|---|---|---|---|
| Originál v 1080p | 99,4 % | 99,3 % | 99,5 % | 405 |
| Bez pluginu | 90,7 % | 85,6 % | 94,7 % | 267 |
| Verzia pred touto sieťou | 92,1 % | 87,3 % | 95,9 % | 247 |
| Ľahká sieť | 93,6 % | 89,6 % | 96,7 % | 270 |
| **Podrobná sieť** | **95,7 %** | **92,4 %** | **98,2 %** | **297** |

| Čas GPU | Podrobná | Ľahká | Medzisnímka |
|---|---|---|---|
| RTX 4090 | 3,1 ms | 0,7 ms | 4,4 ms |
| RTX 4060 Ti | 9,3 ms | 2,2 ms | 10,2 ms |

RTX 4060 Ti drží stream 1080p stabilne 30 → 60 fps s podrobnou sieťou, zaťažená je na 68 %. Na kartách, ktoré ju nestihnú do 17 ms (napríklad Apple M4 Pro), sa použije ľahká. Keď karta prestane stíhať, najprv sa na chvíľu vypnú medzisnímky, text ostane ostrý.

**Po inštalácii a po každej novej verzii** sa pri prvom streame siete najprv preložia pre tvoju kartu. Obraz zatiaľ zväčšuje ľahká sieť, asi po 16 sekundách pribudne 60 fps a asi po 37 podrobná sieť (Ryzen 5 5600G s RTX 4060 Ti). Stav na streame vtedy píše „podrobná sa pripravuje“. Prekladá sa len po pár shaderov naraz, aby Discord ani hra nesekali. Pri ďalších spusteniach Discordu je všetko hotové asi do 9 sekúnd.

**Ako je postavený:** `watcher` nájde živé video, `manager` drží GPU a siete, `overlay` plátno, `panel` a `controls` ovládanie na streame, `network` a `pipeline` zväčšujú, `interpolation/` dopočítava medzisnímky. Siete sú natrénované na záberoch z hier stlačených tak ako v Discorde.

## Príkazy

| Čo | Príkaz |
|---|---|
| Nový plugin | `cd plugins && npx lune init moj-plugin --author etheaven --desc "Čo robí"` |
| Vývoj s hot reloadom | `npx lune dev plugins/moj-plugin` |
| Build všetkých do `dist/` | `npx lune ci` |
| Testy a kontrola typov | `npm test`, `npm run typecheck` |
| Skúška inštalácie z URL | `npx http-server dist/ --cors`, v shelteri **Add Plugin** → `http://localhost:8080/moj-plugin` |

## Z čoho sa plugin skladá

```
plugins/moj-plugin/
  plugin.json   name, author, description
  index.jsx     alebo .tsx / .js / .ts
```

Voliteľné exporty z `index`:

- `onLoad()` sa zavolá po zapnutí. Kód na najvyššej úrovni súboru beží ešte pred ním.
- `onUnload()` sa zavolá po vypnutí. Netreba, ak všetko ide cez `shelter.plugin.scoped`.
- `settings` je Solid komponent, zobrazí sa pod ozubeným kolieskom.

UI sa píše v [Solid](https://www.solidjs.com/tutorial/), nie v Reacte. JSX vyzerá rovnako, ale stav sú signály (`count()`), nie hooky.

## API, ktoré budeš používať

| API | Na čo |
|---|---|
| `shelter.plugin.scoped.*` | subscribe, intercept, observeDom, patcher, CSS. Pri vypnutí sa uprace samo |
| `shelter.plugin.store` | trvalé dáta. Ukladá sa pri zmene kľúča na najvyššej úrovni |
| `shelter.flux.storesFlat` | dáta Discordu: `UserStore`, `ChannelStore`, `MessageStore`… |
| `shelter.flux.awaitStore(meno)` | keď store potrebuješ hneď pri štarte |
| `shelter.http` | požiadavky na Discord API a ich úprava |
| `shelter.util.getFiber`, `reactFiberWalker` | z HTML prvku získa dáta (správu, používateľa) |
| `shelter.ui` | hotové komponenty v štýle Discordu, toasty, modály |

## Štyri základné vzory

**1. Reagovať na udalosť**

```js
shelter.plugin.scoped.flux.subscribe("MESSAGE_CREATE", ({ message, channelId }) => {});
```

Názvy udalostí zistíš tak, že v Developer Tools zapneš *Log FluxDispatcher events to the console*.

**2. Zmeniť alebo zablokovať udalosť**

```js
shelter.plugin.scoped.flux.intercept((dispatch) => {
  if (dispatch.type === "TYPING_START") return false; // zablokuje, neuvidíš kto píše
});
```

**3. Upraviť odosielanú požiadavku**

```js
shelter.plugin.scoped.http.intercept("post", /\/channels\/\d+\/messages/, (req, send) => {
  if (typeof req.body?.content === "string") req.body.content = req.body.content.replaceAll(":(", ":)");
  return send(req);
});
```

**4. Dokresliť niečo do stránky**

```js
const { getFiber, reactFiberWalker } = shelter.util;

function addUsername(el) {
  el.dataset.mojPlugin = "1"; // aby sa prvok nespracoval dvakrát
  const message = reactFiberWalker(getFiber(el), "message", true)?.pendingProps?.message;
  if (message) el.append(` (${message.author.username})`);
}

for (const type of ["MESSAGE_CREATE", "CHANNEL_SELECT", "LOAD_MESSAGES_SUCCESS"])
  shelter.plugin.scoped.flux.subscribe(type, () => {
    const stop = shelter.observeDom("[id^=message-username-]:not([data-moj-plugin])", addUsername);
    setTimeout(stop, 500);
  });
```

## Pasce

1. **Nastavenia z prvého spustenia sa stratia.** Hneď po inštalácii je `plugin.store` obyčajný objekt: UI naň nereaguje, zmeny neprežijú reštart a `flushStore()` spadne. Po nainštalovaní plugin raz vypni a zapni. Je to chyba v shelteri (`createStorage` v `packages/shelter/src/plugins.tsx`), overené 26. 12. 2026.
2. **Dev Mode nemá trvalé dáta.** Po ukončení `lune dev` sa `store` vývojového pluginu zmaže.
3. **`observeDom` po zrušení nedobehne celú dávku**, hoci to dokumentácia tvrdí. Keď sa naraz zmenia dva rôzne rodičovské prvky, dostaneš len prvý. Preto vzor 4 ruší sledovanie časovačom, nie v callbacku.
4. **Chyby v oficiálnom návode:** `message.author_id` neexistuje, správne je `message.author.id`. `SwitchItem` má `checked`, `value` je zastarané. `SelectItem` má nadpis v `label` a možnosti sú jeho deti.
5. **Textový filter v `http.intercept` je presná zhoda** celej URL. Na časť URL použi RegExp.
6. **Zmena vnútri objektu sa nemusí uložiť.** Dokumentácia pri `store.a.b = 1` radí zavolať `flushStore()`.
7. **`store` nečítaj v slučke.** Každé čítanie mimo Solidu založí odber, ktorý sa nezruší. Hodnoty si cez `createEffect` skopíruj do obyčajnej premennej.
8. **NVIDIA a Apple chcú opačné shadery.** Veľa váh priamo v kóde je na NVIDII trikrát rýchlejších, na Apple trikrát pomalších než cez uniform. Vždy merať na oboch.
9. **Skratky s Ctrl + Alt na slovenskej klávesnici nemusia prísť.** Ak má kombinácia vlastný znak (P je apostrof), Chromium vo Windowse nahlási `AltGraph` a `ctrlKey` aj `altKey` sú `false`. Riešenie je v `plugins/stream-upscaler/src/shortcuts.ts`.
10. **Neprekrývaj video úplne nepriehľadným plátnom.** Chromium potom video takmer prestane obnovovať. WebGPU plátno nastav na `alphaMode: "premultiplied"`.

## Zverejnenie

Každý push do vetvy `main` spustí `.github/workflows/deploy.yml`: skontroluje typy, pustí testy, zbuilduje pluginy a dá ich na GitHub Pages. Treba mať zapnuté *Settings → Pages → Source: GitHub Actions*.

Plugin sa inštaluje z `https://<meno>.github.io/<repo>/moj-plugin` a aktualizuje sa sám pri štarte Discordu. Na hlavnej stránke je zoznam pluginov, kliknutím sa adresa skopíruje.

## Riziká

- Úpravy klienta sú proti podmienkam Discordu. Najrizikovejšie je posielať vlastné požiadavky cez `shelter.http.get/post/…`, tie vyzerajú ako selfbot.
- Plugin má prístup k celému účtu. Cudzie si pred inštaláciou prečítaj.

## Zdroje

- [Návody](https://shelter.uwu.network/guides/), [API](https://shelter.uwu.network/reference), [UI komponenty](https://shelter.uwu.network/ui)
- `reference/shelter`: zdrojáky shelteru, dokumentácia je v `packages/shelter-docs/docs`
- `reference/yellowsink-plugins`: 17 pluginov z tímu shelteru (Yellowsink), dobré na opisovanie
