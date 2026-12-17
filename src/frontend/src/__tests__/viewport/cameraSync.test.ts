// `currentCameraSnapshot` / `subscribeCameraChange` / `currentViewElements` (viewport/api/cameraSync.ts):
// a follower's read-only window onto the active viewport, without the whole `ViewportApi` surface.

import assert from "node:assert/strict";
import { test } from "node:test";

const { setActiveViewport } = await import("@/viewport/api/viewportApi");
const { currentCameraSnapshot, subscribeCameraChange, currentViewElements } = await import("@/viewport/api/cameraSync");

type Api = Parameters<typeof setActiveViewport>[0];

test("currentCameraSnapshot is null with no active viewport", () => {
  assert.equal(currentCameraSnapshot(), null);
});

test("currentCameraSnapshot reads the active viewport's pose", () => {
  const pose = { eye: [1, 2, 3], target: [0, 0, 0], up: [0, 0, 1], fovDeg: 50 };
  const release = setActiveViewport({ cameraPose: () => pose } as unknown as Api);
  try {
    assert.deepEqual(currentCameraSnapshot(), { ...pose, orthographic: false });
  } finally {
    release();
  }
});

test("currentCameraSnapshot is null before the viewport has a camera (an empty scene)", () => {
  const release = setActiveViewport({ cameraPose: () => null } as unknown as Api);
  try {
    assert.equal(currentCameraSnapshot(), null);
  } finally {
    release();
  }
});

test("subscribeCameraChange forwards to the active viewport and unsubscribes cleanly", () => {
  let calls = 0;
  let unsubscribed = false;
  const release = setActiveViewport({
    cameraPose: () => null,
    onCameraChange: (listener: () => void) => {
      calls++;
      listener(); // sanity: the viewport may call back synchronously (it does not here, but could)
      return () => void (unsubscribed = true);
    },
  } as unknown as Api);
  try {
    let fired = 0;
    const off = subscribeCameraChange(() => void fired++);
    assert.equal(calls, 1);
    assert.equal(fired, 1);
    off();
    assert.equal(unsubscribed, true);
  } finally {
    release();
  }
});

test("subscribeCameraChange is a harmless no-op with no active viewport", () => {
  const off = subscribeCameraChange(() => {
    throw new Error("must never be called: there is no viewport to raise the event");
  });
  assert.equal(typeof off, "function");
  off(); // must not throw
});

test("currentViewElements is null with no active viewport, or one that does not implement it", () => {
  assert.equal(currentViewElements(), null);
  const release = setActiveViewport({ cameraPose: () => null } as unknown as Api);
  try {
    assert.equal(currentViewElements(), null, "the three.js viewport has no elements() of its own");
  } finally {
    release();
  }
});

test("currentViewElements reads the active viewport's view/input pair", () => {
  const els = { view: {} as HTMLElement, input: {} as HTMLElement };
  const release = setActiveViewport({ cameraPose: () => null, elements: () => els } as unknown as Api);
  try {
    assert.equal(currentViewElements(), els);
  } finally {
    release();
  }
});
