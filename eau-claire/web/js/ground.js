// The map lying on the ground of the 3D view: sharp tiles near the middle, coarser ones around.

import * as THREE from "three";

const BACKDROP_WIDTH_PX = 3000; // the level that covers the whole city is smaller than this

export class Ground {
  #scene;
  #tiles;
  #anisotropy;
  #square = new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2);
  #meshes = new Map();

  // `anisotropy` keeps the map sharp at a low angle. The graphics card sets the limit.
  constructor(scene, tiles, anisotropy) {
    this.#scene = scene;
    this.#tiles = tiles;
    this.#anisotropy = anisotropy;
  }

  // Lay out the tiles around a point, for a camera at this distance from it.
  update({ x, y }, cameraDistance, pixelsPerMeter) {
    if (!this.#tiles.isOpen) return;
    const backdrop = this.#tiles.levelBelow(BACKDROP_WIDTH_PX);
    const sharpest = this.#tiles.levelFor(pixelsPerMeter);
    const shown = new Set();
    for (let level = backdrop; level >= Math.min(sharpest, backdrop); level--) {
      const radius = this.#radius(level, { backdrop, sharpest, cameraDistance });
      const area = { left: x - radius, top: y - radius, right: x + radius, bottom: y + radius };
      for (const tile of this.#tiles.tilesIn(level, area)) {
        this.#tiles.want(tile);
        if (!tile.image) continue;
        shown.add(tile.key);
        if (!this.#meshes.has(tile.key)) this.#addTile(tile);
      }
    }
    for (const [key, mesh] of this.#meshes) {
      if (!shown.has(key)) this.#removeTile(key, mesh);
    }
    this.#tiles.trim();
  }

  // How far from the middle a level reaches. Each coarser level reaches about twice as far.
  #radius(level, { backdrop, sharpest, cameraDistance }) {
    if (level === backdrop) return Infinity;
    const share = level === sharpest ? 0.55 : 1.1 * 2 ** (level - sharpest - 1);
    return Math.max(this.#tiles.tileSize(level) * 1.15, cameraDistance * share);
  }

  #addTile(tile) {
    const [width, depth] = [tile.right - tile.left, tile.bottom - tile.top];
    // The levels all lie at the same height, so the order of drawing decides which one shows.
    const material = new THREE.MeshLambertMaterial({ map: this.#texture(tile), depthWrite: false });
    const mesh = new THREE.Mesh(this.#square, material);
    mesh.scale.set(width, 1, depth);
    mesh.position.set(tile.left + width / 2, 0, tile.top + depth / 2);
    mesh.receiveShadow = true;
    mesh.renderOrder = -tile.level - 1; // sharper tiles last
    this.#meshes.set(tile.key, mesh);
    this.#scene.add(mesh);
  }

  #removeTile(key, mesh) {
    this.#scene.remove(mesh);
    mesh.material.dispose();
    this.#meshes.delete(key);
  }

  #texture(tile) {
    if (!tile.texture) {
      tile.texture = new THREE.CanvasTexture(tile.image);
      tile.texture.encoding = THREE.sRGBEncoding;
      tile.texture.anisotropy = this.#anisotropy;
      // The image's first row is its north edge, so turn it over, and leave out the padding.
      tile.texture.flipY = false;
      tile.texture.repeat.set(tile.usedWidth, -tile.usedHeight);
      tile.texture.offset.set(0, tile.usedHeight);
    }
    return tile.texture;
  }
}
