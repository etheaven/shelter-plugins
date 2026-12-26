const {
  flux: { storesFlat },
  plugin: { store, scoped },
  ui: { Header, HeaderTags, SwitchItem, TextBox, ToastColors, showToast },
} = shelter;

// Predvolené hodnoty. `store` prežije reštart Discordu.
store.greeting ??= "Ahoj zo shelteru!";
store.announceChannel ??= false;

function announceChannel({ channelId }) {
  if (!store.announceChannel) return;

  // Store čítame až tu, pri štarte Discordu ešte nemusí existovať.
  const channel = storesFlat.ChannelStore?.getChannel(channelId);
  showToast({ title: "Kanál", content: channel?.name || "Súkromná správa", duration: 1500 });
}

// `scoped` sa pri vypnutí pluginu uprace sám, preto tu nie je onUnload.
scoped.flux.subscribe("CHANNEL_SELECT", announceChannel);

export function onLoad() {
  showToast({ title: "Hello World", content: store.greeting, color: ToastColors.SUCCESS });
}

export const settings = () => (
  <>
    <Header tag={HeaderTags.HeadingSM}>Pozdrav pri zapnutí</Header>
    <TextBox value={store.greeting} onInput={(value) => (store.greeting = value)} />
    <SwitchItem
      checked={store.announceChannel}
      onChange={(value) => (store.announceChannel = value)}
      note="Pri prepnutí kanála ukáže toast s jeho názvom."
    >
      Hlásiť prepnutie kanála
    </SwitchItem>
  </>
);
