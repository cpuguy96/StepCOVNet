/**
 * Pure-Node (zero external deps) PNG mipmap generator for Android launcher icons.
 * Decodes 8-bit RGBA PNG ../resources/icon.png using node:zlib, bilinear-resizes,
 * and writes standard ic_launcher.png, ic_launcher_round.png, and adaptive
 * ic_launcher_foreground.png across mdpi..xxxhdpi densities.
 */
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";

const mobileRoot = path.resolve(import.meta.dirname, "..");
const srcPath = path.resolve(mobileRoot, "../resources/icon.png");
const resRoot = path.join(mobileRoot, "android/app/src/main/res");

const BG_COLOR = [6, 8, 12, 255]; // #06080C StepCOVNet obsidian

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c ^= buf[i];
    for (let k = 0; k < 8; k++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
  }
  return (c ^ 0xffffffff) >>> 0;
}

function makeChunk(type, data) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const typeBuf = Buffer.from(type, "ascii");
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 0);
  return Buffer.concat([len, typeBuf, data, crcBuf]);
}

function encodePngRgba(width, height, rgba) {
  const sig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const stride = width * 4;
  const raw = Buffer.alloc((stride + 1) * height);
  for (let y = 0; y < height; y++) {
    raw[y * (stride + 1)] = 0; // filter None
    rgba.copy(raw, y * (stride + 1) + 1, y * stride, (y + 1) * stride);
  }
  const idat = zlib.deflateSync(raw, { level: 9 });
  return Buffer.concat([
    sig,
    makeChunk("IHDR", ihdr),
    makeChunk("IDAT", idat),
    makeChunk("IEND", Buffer.alloc(0)),
  ]);
}

function paeth(a, b, c) {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  if (pb <= pc) return b;
  return c;
}

function decodePngRgba(buf) {
  const sig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  if (!buf.subarray(0, 8).equals(sig)) {
    throw new Error("Invalid PNG signature");
  }
  let pos = 8;
  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colorType = 0;
  const idats = [];

  while (pos < buf.length) {
    const length = buf.readUInt32BE(pos);
    const type = buf.subarray(pos + 4, pos + 8).toString("ascii");
    const data = buf.subarray(pos + 8, pos + 8 + length);
    pos += 12 + length;
    if (type === "IHDR") {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      bitDepth = data[8];
      colorType = data[9];
    } else if (type === "IDAT") {
      idats.push(data);
    } else if (type === "IEND") {
      break;
    }
  }
  if (bitDepth !== 8 || (colorType !== 6 && colorType !== 2)) {
    throw new Error(`Unsupported PNG format: bitDepth=${bitDepth}, colorType=${colorType}`);
  }
  const bpp = colorType === 6 ? 4 : 3;
  const stride = width * bpp;
  const inflated = zlib.inflateSync(Buffer.concat(idats));
  const recon = Buffer.alloc(stride * height);

  for (let y = 0; y < height; y++) {
    const filter = inflated[y * (stride + 1)];
    const rowStart = y * (stride + 1) + 1;
    const outStart = y * stride;
    for (let x = 0; x < stride; x++) {
      const raw = inflated[rowStart + x];
      const left = x >= bpp ? recon[outStart + x - bpp] : 0;
      const up = y > 0 ? recon[outStart - stride + x] : 0;
      const upLeft = y > 0 && x >= bpp ? recon[outStart - stride + x - bpp] : 0;
      let val = raw;
      if (filter === 1) val = (raw + left) & 0xff;
      else if (filter === 2) val = (raw + up) & 0xff;
      else if (filter === 3) val = (raw + Math.floor((left + up) / 2)) & 0xff;
      else if (filter === 4) val = (raw + paeth(left, up, upLeft)) & 0xff;
      recon[outStart + x] = val;
    }
  }

  if (colorType === 6) {
    return { width, height, rgba: recon };
  }
  const rgba = Buffer.alloc(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    rgba[i * 4] = recon[i * 3];
    rgba[i * 4 + 1] = recon[i * 3 + 1];
    rgba[i * 4 + 2] = recon[i * 3 + 2];
    rgba[i * 4 + 3] = 255;
  }
  return { width, height, rgba };
}

function resizeRgba(src, srcW, srcH, dstW, dstH) {
  const dst = Buffer.alloc(dstW * dstH * 4);
  for (let dy = 0; dy < dstH; dy++) {
    const sy = ((dy + 0.5) * srcH) / dstH - 0.5;
    const y0 = Math.max(0, Math.min(srcH - 1, Math.floor(sy)));
    const y1 = Math.max(0, Math.min(srcH - 1, y0 + 1));
    const fy = Math.max(0, Math.min(1, sy - y0));

    for (let dx = 0; dx < dstW; dx++) {
      const sx = ((dx + 0.5) * srcW) / dstW - 0.5;
      const x0 = Math.max(0, Math.min(srcW - 1, Math.floor(sx)));
      const x1 = Math.max(0, Math.min(srcW - 1, x0 + 1));
      const fx = Math.max(0, Math.min(1, sx - x0));

      const i00 = (y0 * srcW + x0) * 4;
      const i10 = (y0 * srcW + x1) * 4;
      const i01 = (y1 * srcW + x0) * 4;
      const i11 = (y1 * srcW + x1) * 4;
      const di = (dy * dstW + dx) * 4;

      // Premultiplied alpha bilinear interpolation for clean edges
      const a00 = src[i00 + 3] / 255;
      const a10 = src[i10 + 3] / 255;
      const a01 = src[i01 + 3] / 255;
      const a11 = src[i11 + 3] / 255;
      const w00 = (1 - fx) * (1 - fy);
      const w10 = fx * (1 - fy);
      const w01 = (1 - fx) * fy;
      const w11 = fx * fy;

      const outA = a00 * w00 + a10 * w10 + a01 * w01 + a11 * w11;
      if (outA > 1 / 100000) {
        for (let c = 0; c < 3; c++) {
          const premul =
            src[i00 + c] * a00 * w00 +
            src[i10 + c] * a10 * w10 +
            src[i01 + c] * a01 * w01 +
            src[i11 + c] * a11 * w11;
          dst[di + c] = Math.round(Math.min(255, Math.max(0, premul / outA)));
        }
      }
      dst[di + 3] = Math.round(Math.min(255, Math.max(0, outA * 255)));
    }
  }
  return dst;
}

function compositeOnBackground(rgba, size, roundMask = false) {
  const out = Buffer.alloc(size * size * 4);
  const center = (size - 1) / 2;
  const radius = size / 2;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const i = (y * size + x) * 4;
      let maskA = 1;
      if (roundMask) {
        const dist = Math.hypot(x - center, y - center);
        maskA = Math.max(0, Math.min(1, radius - dist + 0.5));
      }
      const sa = rgba[i + 3] / 255;
      const r = rgba[i] * sa + BG_COLOR[0] * (1 - sa);
      const g = rgba[i + 1] * sa + BG_COLOR[1] * (1 - sa);
      const b = rgba[i + 2] * sa + BG_COLOR[2] * (1 - sa);
      out[i] = Math.round(r);
      out[i + 1] = Math.round(g);
      out[i + 2] = Math.round(b);
      out[i + 3] = Math.round(255 * maskA);
    }
  }
  return out;
}

function placeCentered(iconRgba, iconSize, canvasSize) {
  const out = Buffer.alloc(canvasSize * canvasSize * 4);
  const offset = Math.floor((canvasSize - iconSize) / 2);
  for (let y = 0; y < iconSize; y++) {
    for (let x = 0; x < iconSize; x++) {
      const si = (y * iconSize + x) * 4;
      const di = ((y + offset) * canvasSize + (x + offset)) * 4;
      out[di] = iconRgba[si];
      out[di + 1] = iconRgba[si + 1];
      out[di + 2] = iconRgba[si + 2];
      out[di + 3] = iconRgba[si + 3];
    }
  }
  return out;
}

const source = decodePngRgba(fs.readFileSync(srcPath));
const DENSITIES = [
  { name: "mipmap-mdpi", launcher: 48, foreground: 108 },
  { name: "mipmap-hdpi", launcher: 72, foreground: 162 },
  { name: "mipmap-xhdpi", launcher: 96, foreground: 216 },
  { name: "mipmap-xxhdpi", launcher: 144, foreground: 324 },
  { name: "mipmap-xxxhdpi", launcher: 192, foreground: 432 },
];

for (const d of DENSITIES) {
  const dir = path.join(resRoot, d.name);
  fs.mkdirSync(dir, { recursive: true });

  const scaledLauncher = resizeRgba(source.rgba, source.width, source.height, d.launcher, d.launcher);
  fs.writeFileSync(
    path.join(dir, "ic_launcher.png"),
    encodePngRgba(d.launcher, d.launcher, compositeOnBackground(scaledLauncher, d.launcher, false)),
  );
  fs.writeFileSync(
    path.join(dir, "ic_launcher_round.png"),
    encodePngRgba(d.launcher, d.launcher, compositeOnBackground(scaledLauncher, d.launcher, true)),
  );

  // Adaptive icon foreground: 66/108 safe zone keeps full emblem cleanly unclipped
  const innerSize = Math.round(d.foreground * 0.62);
  const scaledFg = resizeRgba(source.rgba, source.width, source.height, innerSize, innerSize);
  fs.writeFileSync(
    path.join(dir, "ic_launcher_foreground.png"),
    encodePngRgba(d.foreground, d.foreground, placeCentered(scaledFg, innerSize, d.foreground)),
  );
}

console.log(`[generate-android-icons] Generated mipmap launcher icons (${DENSITIES.length} densities) from resources/icon.png.`);
