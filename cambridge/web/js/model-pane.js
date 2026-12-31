// The 3D pane: the camera, the light, and the buildings standing on the map.

import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { Buildings } from "./buildings.js";
import { Ground } from "./ground.js";
import { oncePerFrame } from "./redraw.js";

const SKY = "#dfe7ea";
const FIELD_OF_VIEW = 38; // degrees
const DISTANCE_PER_WIDTH = 1.35; // meters from the camera for each meter of map width shown
const MAX_CLICK_MOVE = 6; // pixels
const SHADOWS_UP_TO_M = 1500; // from the camera
const MAX_SHADOW_RADIUS_M = 900;

// Radians. `tilt` 0 looks straight down. `turn` 0 has north at the top.
const DEFAULT_ANGLE = { tilt: 0.95, turn: -0.25 };
const FROM_ABOVE = { tilt: 0.001, turn: 0 }; // at exactly 0, the camera wouldn't know which way is up

export class ModelPane {
  #container;
  #view;
  #onPick;
  #renderer;
  #controls;
  #buildings;
  #ground;
  #scene = new THREE.Scene();
  #camera = new THREE.PerspectiveCamera(FIELD_OF_VIEW, 1, 5, 16000);
  #sun = new THREE.DirectionalLight("#fff4dc", 0.6);
  #isFollowing = false; // true while the camera moves because the map did

  // `onPick` gets the part that was clicked, or null.
  constructor(container, view, tiles, onPick) {
    this.#container = container;
    this.#view = view;
    this.#onPick = onPick;
    this.requestDraw = oncePerFrame(() => this.#draw());

    this.#renderer = this.#createRenderer();
    this.#setUpScene();
    this.#controls = this.#createControls();
    this.#buildings = new Buildings(this.#scene);
    const anisotropy = this.#renderer.capabilities.getMaxAnisotropy();
    this.#ground = new Ground(this.#scene, tiles, anisotropy);

    view.onMove((source) => {
      if (source !== this) this.#followView();
    });
    this.#listenToClicks();
    this.#resize();
    new ResizeObserver(() => this.#resize()).observe(container);
    this.resetAngle();
  }

  async build(parts, onProgress) {
    await this.#buildings.build(parts, this.#view, (share) => {
      onProgress(share);
      this.requestDraw();
    });
    this.requestDraw();
  }

  colorBy(scheme) {
    this.#buildings.colorBy(scheme);
    this.requestDraw();
  }

  set selected(part) {
    this.#buildings.select(part);
    this.requestDraw();
  }

  lookFromAbove() {
    this.angle = FROM_ABOVE;
  }

  resetAngle() {
    this.angle = DEFAULT_ANGLE;
  }

  get angle() {
    return {
      tilt: this.#controls.getPolarAngle(),
      turn: this.#controls.getAzimuthalAngle(),
    };
  }

  set angle({ tilt, turn }) {
    const { x, y, width } = this.#view;
    const distance = width * DISTANCE_PER_WIDTH;
    const across = distance * Math.sin(Math.max(tilt, FROM_ABOVE.tilt));
    this.#controls.target.set(x, 0, y);
    this.#camera.position.set(
      x + across * Math.sin(turn),
      distance * Math.cos(tilt),
      y + across * Math.cos(turn),
    );
    this.#controls.update();
    this.requestDraw();
  }

  // ---- Setup ----

  #createRenderer() {
    const renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.outputEncoding = THREE.sRGBEncoding;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.#container.append(renderer.domElement);
    return renderer;
  }

  #setUpScene() {
    this.#scene.background = new THREE.Color(SKY);
    this.#scene.fog = new THREE.Fog(SKY, 4000, 14000);
    this.#scene.add(new THREE.HemisphereLight("#ffffff", "#b9ad92", 0.6));
    this.#sun.shadow.mapSize.set(4096, 4096);
    // Without these, walls would cast stripes of shadow on themselves.
    this.#sun.shadow.bias = -0.0006;
    this.#sun.shadow.normalBias = 0.2;
    this.#scene.add(this.#sun, this.#sun.target);
  }

  #createControls() {
    const controls = new OrbitControls(this.#camera, this.#renderer.domElement);
    controls.maxPolarAngle = 1.5; // just above the ground
    controls.minDistance = 20;
    controls.maxDistance = 11000;
    controls.screenSpacePanning = false; // dragging moves along the ground
    controls.mouseButtons = {
      LEFT: THREE.MOUSE.PAN,
      MIDDLE: THREE.MOUSE.DOLLY,
      RIGHT: THREE.MOUSE.ROTATE,
    };
    controls.touches = { ONE: THREE.TOUCH.PAN, TWO: THREE.TOUCH.DOLLY_ROTATE };
    controls.addEventListener("change", () => {
      this.requestDraw();
      if (!this.#isFollowing) this.#moveView();
    });
    return controls;
  }

  #resize() {
    const { clientWidth, clientHeight } = this.#container;
    if (!clientWidth) return; // hidden
    this.#renderer.setSize(clientWidth, clientHeight, false);
    this.#camera.aspect = clientWidth / clientHeight;
    this.#camera.updateProjectionMatrix();
    this.#draw();
  }

  // ---- Camera ----

  get #cameraDistance() {
    return this.#camera.position.distanceTo(this.#controls.target);
  }

  // The map moved, so move the camera, but keep its angle.
  #followView() {
    const { minDistance, maxDistance, target } = this.#controls;
    const distance = this.#view.width * DISTANCE_PER_WIDTH;
    const offset = this.#camera.position
      .clone()
      .sub(target)
      .setLength(Math.min(Math.max(distance, minDistance), maxDistance));
    this.#isFollowing = true;
    target.set(this.#view.x, 0, this.#view.y);
    this.#camera.position.copy(target).add(offset);
    this.#controls.update();
    this.#isFollowing = false;
    this.requestDraw();
  }

  // The camera moved, so move the map.
  #moveView() {
    const { x, z } = this.#controls.target;
    this.#view.move({ x, y: z, width: this.#cameraDistance / DISTANCE_PER_WIDTH }, this);
  }

  // ---- Drawing ----

  #draw() {
    if (!this.#container.clientWidth) return;
    const distance = this.#cameraDistance;
    const pixelsPerMeter = (this.#renderer.domElement.width * DISTANCE_PER_WIDTH) / distance;
    this.#ground.update(this.#view, distance, pixelsPerMeter);
    this.#buildings.showEdgesNear(this.#view, distance);
    this.#camera.near = Math.max(1, distance / 60);
    this.#camera.updateProjectionMatrix();
    this.#scene.fog.near = Math.max(1800, distance * 1.6);
    this.#scene.fog.far = this.#scene.fog.near * 3.5;
    this.#placeSun(distance);
    this.#renderer.render(this.#scene, this.#camera);
  }

  // Shadows cover only the ground in view, since spreading them over the city would blur them.
  #placeSun(cameraDistance) {
    const { x, y } = this.#view;
    this.#sun.castShadow = cameraDistance < SHADOWS_UP_TO_M;
    if (!this.#sun.castShadow) return;
    this.#sun.target.position.set(x, 0, y);
    this.#sun.position.set(x - 300, 420, y + 210);
    const radius = Math.min(cameraDistance * 0.9, MAX_SHADOW_RADIUS_M);
    const area = { left: -radius, right: radius, top: radius, bottom: -radius };
    Object.assign(this.#sun.shadow.camera, area, { near: 10, far: 1500 });
    this.#sun.shadow.camera.updateProjectionMatrix();
  }

  // ---- Clicking ----

  #listenToClicks() {
    const canvas = this.#renderer.domElement;
    let pressed = null;
    canvas.addEventListener("pointerdown", (event) => {
      pressed = event;
    });
    canvas.addEventListener("click", (event) => {
      if (!pressed) return;
      const moveX = event.clientX - pressed.clientX;
      const moveY = event.clientY - pressed.clientY;
      if (Math.hypot(moveX, moveY) < MAX_CLICK_MOVE) this.#onPick(this.#partAt(event));
    });
  }

  #partAt({ clientX, clientY }) {
    const box = this.#renderer.domElement.getBoundingClientRect();
    // From -1 to 1 across the pane, and up.
    const point = new THREE.Vector2(
      ((clientX - box.left) / box.width) * 2 - 1,
      1 - ((clientY - box.top) / box.height) * 2,
    );
    const raycaster = new THREE.Raycaster();
    raycaster.setFromCamera(point, this.#camera);
    return this.#buildings.partOn(raycaster);
  }
}
