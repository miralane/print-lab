// In-browser print engine: runs the same Python code (printfx.py, lab.py) through Pyodide.
// Nothing is uploaded; the artwork never leaves this device.
importScripts("https://cdn.jsdelivr.net/pyodide/v0.26.4/full/pyodide.js");
let py, lab;
const say = text => postMessage({ type: "progress", text });
const ready = (async () => {
  say("Loading the print engine…");
  py = await loadPyodide();
  say("Loading the print engine… (first visit takes about a minute)");
  await py.loadPackage(["numpy", "opencv-python"]);
  for (const f of ["printfx.py", "lab.py"]) {
    const r = await fetch(f);
    if (!r.ok) throw new Error("Could not load " + f);
    py.FS.writeFile(f, await r.text());
  }
  lab = py.pyimport("lab");
  postMessage({ type: "ready", tones: lab.tones().toJs({ dict_converter: Object.fromEntries }) });
})();
ready.catch(e => postMessage({ type: "fatal", error: String(e.message || e) }));

// 300 dpi tag for the exported PNG (canvas PNGs carry no print size)
const CRC = (() => { const t = []; for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; } return t; })();
const crc = b => { let c = 0xffffffff; for (const x of b) c = CRC[(c ^ x) & 255] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; };
async function withDpi(blob) {
  const png = new Uint8Array(await blob.arrayBuffer());
  const body = new Uint8Array(13), v = new DataView(body.buffer);
  body.set([112, 72, 89, 115]); v.setUint32(4, 11811); v.setUint32(8, 11811); body[12] = 1; // "pHYs", px per metre
  const chunk = new Uint8Array(21), cv = new DataView(chunk.buffer);
  cv.setUint32(0, 9); chunk.set(body, 4); cv.setUint32(17, crc(body));
  return new Blob([png.slice(0, 33), chunk, png.slice(33)], { type: "image/png" }); // after the IHDR chunk
}

onmessage = async e => {
  const m = e.data;
  try {
    await ready;
    if (m.type === "image") {
      const bmp = await createImageBitmap(m.blob);
      const k = Math.min(1, 4096 / Math.max(bmp.width, bmp.height));
      const w = Math.round(bmp.width * k), h = Math.round(bmp.height * k);
      const c = new OffscreenCanvas(w, h), ctx = c.getContext("2d", { willReadFrequently: true });
      ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, w, h); ctx.drawImage(bmp, 0, 0, w, h);
      lab.set_image(m.name, ctx.getImageData(0, 0, w, h).data, w, h);
      return postMessage({ type: "imageReady", id: m.id, name: m.name });
    }
    if (m.type === "render") {
      const t0 = performance.now();
      const res = lab.render_rgba(m.name, py.toPy(m.q), m.edge);
      const [buf, w, h] = res.toJs(); res.destroy();
      const c = new OffscreenCanvas(w, h);
      c.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(buf.buffer, buf.byteOffset, buf.length), w, h), 0, 0);
      let blob = await c.convertToBlob(m.png ? { type: "image/png" } : { type: "image/jpeg", quality: 0.88 });
      if (m.png) blob = await withDpi(blob);
      postMessage({ type: "rendered", id: m.id, blob, w, h, ms: Math.round(performance.now() - t0) });
    }
  } catch (err) {
    postMessage({ type: "error", id: m.id, error: String(err.message || err).split("\n").slice(-2).join(" ") });
  }
};
