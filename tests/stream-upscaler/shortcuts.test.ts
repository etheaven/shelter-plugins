import assert from "node:assert/strict";
import { test } from "node:test";
import { createShortcuts } from "../../plugins/stream-upscaler/src/shortcuts.ts";

interface Press {
  code: string;
  key?: string;
  ctrlKey?: boolean;
  altKey?: boolean;
  altGraph?: boolean;
  repeat?: boolean;
}

function setup() {
  const calls: string[] = [];
  const handle = createShortcuts({ KeyP: () => calls.push("P") });
  /** Returns whether the plugin took the key, so that it is not typed into the message. */
  const press = ({ code, key = "", ctrlKey = false, altKey = false, altGraph = false, repeat = false }: Press) => {
    let prevented = false;
    const getModifierState = (name: string) => name === "AltGraph" && altGraph;
    const preventDefault = () => (prevented = true);
    handle({ code, key, ctrlKey, altKey, repeat, getModifierState, preventDefault } as unknown as KeyboardEvent);
    return prevented;
  };
  return { calls, press };
}

test("Ctrl + Alt + P on a US keyboard and on a Mac", () => {
  const { calls, press } = setup();
  press({ code: "ControlLeft", key: "Control", ctrlKey: true });
  press({ code: "AltLeft", key: "Alt", ctrlKey: true, altKey: true });
  assert.equal(press({ code: "KeyP", key: "p", ctrlKey: true, altKey: true }), true);
  assert.deepEqual(calls, ["P"]);
});

test("on a Slovak keyboard Chromium reports Ctrl + Alt + P as AltGraph", () => {
  const { calls, press } = setup();
  press({ code: "ControlLeft", key: "Control", ctrlKey: true });
  press({ code: "AltLeft", key: "Alt", ctrlKey: true, altKey: true });
  assert.equal(press({ code: "KeyP", key: "'", altGraph: true }), true);
  assert.deepEqual(calls, ["P"]);
});

test("the right AltGr still types an apostrophe", () => {
  const { calls, press } = setup();
  press({ code: "ControlLeft", key: "Control", ctrlKey: true });
  press({ code: "AltRight", key: "AltGraph", altGraph: true });
  assert.equal(press({ code: "KeyP", key: "'", altGraph: true }), false);
  assert.deepEqual(calls, []);
});

test("ordinary typing, other keys and a held key trigger nothing", () => {
  const { calls, press } = setup();
  press({ code: "KeyP", key: "p" });
  press({ code: "KeyP", key: "p", ctrlKey: true });
  press({ code: "KeyX", key: "x", ctrlKey: true, altKey: true });
  press({ code: "KeyP", key: "p", ctrlKey: true, altKey: true, repeat: true });
  assert.deepEqual(calls, []);
});
