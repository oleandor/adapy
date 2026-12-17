// A read-only window onto the active viewport -- its camera, and the element its view fills --
// for a feature that draws OUTSIDE the viewport's own renderer (a linked external canvas: e.g. an
// ocean/environment layer with its own WebGPU device) and must follow it every frame, without
// depending on the whole `ViewportApi` surface (selection, undo, picking, ...) that
// `activeViewport()` hands a viewport-internal caller.
//
// Z-up, metres, degrees -- the active viewport's own convention (`ViewportCameraPose`). A caller
// in a Y-up world (most WebGPU demos, including the ones this seam was added for) swaps axes
// itself: (x, y, z) -> (x, z, -y) keeps a right-handed frame and the usual "camera looks down -Z"
// convention the same way our Z-up -> their Y-up does for ada-cpp's own shaders.
import { activeViewport } from "./viewportApi";

export interface CameraSnapshot {
    eye: [number, number, number];
    target: [number, number, number];
    up: [number, number, number];
    fovDeg: number;
    /** True when the active viewport is drawing an orthographic projection -- a follower with no
     *  orthographic mode of its own should fall back to its own perspective rather than mis-scale. */
    orthographic?: boolean;
}

/** Where the active viewport's camera is right now; null with no active viewport or no camera yet
 *  (an empty scene before the first frame). Cheap: reads the viewport's own camera state, nothing
 *  is computed or allocated beyond the small object returned. */
export function currentCameraSnapshot(): CameraSnapshot | null {
    const pose = activeViewport()?.cameraPose() ?? null;
    if (!pose) return null;
    return { eye: pose.eye, target: pose.target, up: pose.up, fovDeg: pose.fovDeg, orthographic: false };
}

/** Called whenever the active viewport's camera moves (drag, keyboard, a fit/view command) OR the
 *  active viewport itself changes (a follower polling once a frame does not need this, but a
 *  push-driven one does). Returns the unsubscribe function; a no-op subscription (and function)
 *  with no active viewport yet -- call again once one is mounted, or simply poll
 *  `currentCameraSnapshot` on your own render loop, which is the simpler choice for a follower that
 *  already redraws continuously (an animated environment). */
export function subscribeCameraChange(listener: () => void): () => void {
    return activeViewport()?.onCameraChange(listener) ?? (() => {});
}

/** The element the active viewport's view fills -- what `ViewportApi.elements` already gives
 *  in-tree code that draws a scene of its own through the viewport (the cell builder,
 *  components/viewer/cellbuilder/nativeViewHost.ts). A follower outside the viewport (an ocean
 *  layer's own canvas) inserts itself as a DOM sibling here, BEFORE the viewport's own canvas
 *  (its first child): same stacking context, no z-index juggling, no new seam beyond re-exporting
 *  what already exists. Null when there is no active viewport, or it draws no such element (the
 *  three.js viewport keeps its own scene and does not implement `elements`). */
export function currentViewElements(): {view: HTMLElement; input: HTMLElement} | null {
    return activeViewport()?.elements?.() ?? null;
}
