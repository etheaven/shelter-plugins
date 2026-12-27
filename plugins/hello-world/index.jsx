const {
  flux: { storesFlat },
  plugin: { store, scoped },
  ui: { Header, HeaderTags, SwitchItem, TextBox, ToastColors, showToast },
} = shelter;

// Default values. `store` survives a Discord restart.
store.greeting ??= "Hello from shelter!";
store.announceChannel ??= false;

function announceChannel({ channelId }) {
  if (!store.announceChannel) return;

  // Read the store only here, it may not exist yet while Discord is starting.
  const channel = storesFlat.ChannelStore?.getChannel(channelId);
  showToast({ title: "Channel", content: channel?.name || "Direct message", duration: 1500 });
}

// `scoped` cleans up after itself when the plugin is turned off, so there is no onUnload.
scoped.flux.subscribe("CHANNEL_SELECT", announceChannel);

export function onLoad() {
  showToast({ title: "Hello World", content: store.greeting, color: ToastColors.SUCCESS });
}

export const settings = () => (
  <>
    <Header tag={HeaderTags.HeadingSM}>Greeting on start</Header>
    <TextBox value={store.greeting} onInput={(value) => (store.greeting = value)} />
    <SwitchItem
      checked={store.announceChannel}
      onChange={(value) => (store.announceChannel = value)}
      note="Shows a toast with the channel name when you switch channels."
    >
      Announce channel switches
    </SwitchItem>
  </>
);
