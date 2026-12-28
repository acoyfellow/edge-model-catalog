// Execution planner and SQLite layer store for running a frozen spine that is bigger than one Durable Object.
//
// Terms: the spine is the quantized base model and is what gets paged. A .lobe file is a ~33 KiB adapter
// cartridge applied at the head, so it always stays in memory.
//
// Three ways to run a spine:
//   resident             whole spine in one DO's flat Wasm memory
//   sqlite_layer_stream  one DO, spine in ctx.storage.sql, weights staged through a fixed flat Wasm scratchpad
//   k_do_pipeline        layers spread over K DOs, every layer stays resident
//
// bench/lobe-pager runs all three in workerd on LFM2-1.2B and checks that their logits are bit-identical.

const MIB = 1024 * 1024;
export const DO_RESIDENT_BUDGET_BYTES = 30 * MIB; // weights kept hot per DO
export const DO_SQLITE_READ_MBPS = 165;           // production DO read rate, taken from ivar/libgit2wasm, not re-measured here
export const DO_WASM_WATCHDOG_MS = 40_000;        // one uninterrupted Wasm turn hit exceededWallTime at 40-55 s there
export const ALIGNED_BLOCK_BYTES = 4 * MIB;       // Workers Cache block
export const CHUNK_BYTES = 64 * 1024;             // SQLite row payload
export const MAX_SCRATCHPAD_BYTES = 16 * MIB;     // bigger units are staged in row slices

export const DEFAULT_PAGER_FLAGS = Object.freeze({
  strategy: 'auto',        // auto | resident | sqlite_layer_stream | k_do_pipeline
  r2Cache: 'aligned_4mb',  // aligned_4mb | direct
  verifyChunkHash: true,
  yieldEveryLayers: 4,
  scratchpadBytes: MAX_SCRATCHPAD_BYTES
});

const FNV_BASIS = 0x811c9dc5, FNV_PRIME = 0x01000193;

export function fnv1a32(bytes, h = FNV_BASIS) {
  for (let i = 0; i < bytes.length; i++) h = Math.imul(h ^ bytes[i], FNV_PRIME);
  return h >>> 0;
}

// FNV-1a over 32-bit words, seeded with the chunk's position so a chunk stored under the wrong key also fails.
// Every step is a bijection of the running hash, so any change confined to one word is always caught.
export function chunkHash(layerId, chunkIdx, bytes) {
  let h = Math.imul(FNV_BASIS ^ layerId, FNV_PRIME);
  h = Math.imul(h ^ chunkIdx, FNV_PRIME);
  h = Math.imul(h ^ bytes.length, FNV_PRIME);
  const aligned = bytes.byteOffset % 4 === 0 ? bytes : bytes.slice();
  const n = aligned.length >> 2, words = new Uint32Array(aligned.buffer, aligned.byteOffset, n);
  for (let i = 0; i < n; i++) h = Math.imul(h ^ words[i], FNV_PRIME);
  return fnv1a32(aligned.subarray(n << 2), h);
}

export function planAlignedBlocks(offset, length, blockSize = ALIGNED_BLOCK_BYTES) {
  if (length <= 0) return [];
  const startBlock = Math.floor(offset / blockSize);
  const endBlock = Math.floor((offset + length - 1) / blockSize);
  const blocks = [];
  for (let b = startBlock; b <= endBlock; b++) {
    const blockStart = b * blockSize;
    const sliceStart = Math.max(offset, blockStart) - blockStart;
    const sliceEnd = Math.min(offset + length, blockStart + blockSize) - blockStart;
    blocks.push({ blockIndex: b, blockStart, blockSize, sliceStart, sliceEnd });
  }
  return blocks;
}

export function planLobeExecution(spec, userFlags = {}) {
  const flags = { ...DEFAULT_PAGER_FLAGS, ...userFlags };
  const totalBytes = Math.max(1, Number(spec.totalBytes));
  const layers = Math.max(1, Number(spec.layers || 16));
  const hiddenSize = Math.max(64, Number(spec.hiddenSize || 1024));
  const activeRatio = Math.min(1, Math.max(0.001, Number(spec.activeExpertRatio ?? 1)));
  const outputTokens = Math.max(1, Number(spec.outputTokens || 1));
  // Layers are rarely equal, so pass largestLayerBytes when it is known.
  const layerBytes = Math.ceil(Number(spec.largestLayerBytes) || totalBytes / layers);
  const activeBytesPerToken = Math.ceil(totalBytes * activeRatio);

  let strategy = flags.strategy;
  if (strategy === 'auto') {
    if (totalBytes <= DO_RESIDENT_BUDGET_BYTES) strategy = 'resident';
    else if (outputTokens <= 4 || activeBytesPerToken <= 64 * MIB) strategy = 'sqlite_layer_stream';
    else strategy = 'k_do_pipeline';
  }

  const plan = {
    strategy, doCount: 1, scratchpadBytes: totalBytes, staging: 'none',
    sqliteIoMsPerPass: 0, passes: outputTokens, sqliteIoMsTotal: 0,
    rpcActivationBytesPerHop: 0, yieldsPerPass: 0, watchdogSafe: true,
    alignedCacheBlocks: flags.r2Cache === 'aligned_4mb' ? planAlignedBlocks(0, totalBytes).length : 0
  };

  if (strategy === 'sqlite_layer_stream') {
    // The prompt goes through each layer as a batch before the next layer is read, so prefill costs one pass
    // over the weights and each further output token costs one more.
    const active = Math.ceil(layerBytes * activeRatio);
    const io = activeBytesPerToken / MIB / DO_SQLITE_READ_MBPS * 1000;
    plan.staging = active <= flags.scratchpadBytes ? 'layer' : 'row_slice';
    plan.scratchpadBytes = Math.min(active, flags.scratchpadBytes);
    plan.sqliteIoMsPerPass = +io.toFixed(1);
    plan.sqliteIoMsTotal = +(io * outputTokens).toFixed(1);
    plan.yieldsPerPass = Math.ceil(layers / Math.max(1, flags.yieldEveryLayers));
    plan.watchdogSafe = io / plan.yieldsPerPass < DO_WASM_WATCHDOG_MS; // I/O only; compute is not modelled
  } else if (strategy === 'k_do_pipeline') {
    // Whole layers only. A layer over the budget is split into row shards.
    const layersPerDo = Math.max(1, Math.floor(DO_RESIDENT_BUDGET_BYTES / layerBytes));
    const shardsPerLayer = Math.ceil(layerBytes / DO_RESIDENT_BUDGET_BYTES);
    plan.layersPerDo = layersPerDo;
    plan.doCount = shardsPerLayer > 1 ? layers * shardsPerLayer : Math.max(2, Math.ceil(layers / layersPerDo));
    plan.scratchpadBytes = shardsPerLayer > 1 ? Math.ceil(layerBytes / shardsPerLayer) : Math.min(layers, layersPerDo) * layerBytes;
    plan.rpcActivationBytesPerHop = hiddenSize * 4; // f32, as the bench sends it
    plan.yieldsPerPass = plan.doCount - 1;
  }
  return plan;
}

// Weights in SQLite rows. `sqlExec(sql, ...params)` returns an iterable of rows: pass
// `(q, ...p) => ctx.storage.sql.exec(q, ...p)` in a Durable Object, or an adapter over node:sqlite in tests.
// Reads fail closed: a wrong, missing, extra, short or misplaced chunk throws and the caller must not use dest.
export class SqliteLayerStore {
  constructor(sqlExec, { chunkBytes = CHUNK_BYTES, verifyHash = true } = {}) {
    if (chunkBytes % 4) throw new Error('chunkBytes must be a multiple of 4');
    this.sqlExec = sqlExec;
    this.chunkBytes = chunkBytes;
    this.verifyHash = verifyHash;
    this.meta = new Map();
    sqlExec(`CREATE TABLE IF NOT EXISTS lobe_chunks (
      layer_id INTEGER NOT NULL, chunk_idx INTEGER NOT NULL, hash32 INTEGER NOT NULL, data BLOB NOT NULL,
      PRIMARY KEY (layer_id, chunk_idx))`);
    sqlExec('CREATE TABLE IF NOT EXISTS lobe_layers (layer_id INTEGER PRIMARY KEY, bytes INTEGER NOT NULL, chunk_bytes INTEGER NOT NULL)');
  }

  writeLayer(layerId, bytes) {
    const buf = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    if (!buf.length) throw new Error(`layer ${layerId} is empty`);
    this.meta.delete(layerId);
    this.sqlExec('DELETE FROM lobe_layers WHERE layer_id = ?', layerId);
    this.sqlExec('DELETE FROM lobe_chunks WHERE layer_id = ?', layerId);
    let idx = 0;
    for (let off = 0; off < buf.length; off += this.chunkBytes) {
      const slice = buf.subarray(off, Math.min(buf.length, off + this.chunkBytes));
      this.sqlExec('INSERT INTO lobe_chunks (layer_id, chunk_idx, hash32, data) VALUES (?, ?, ?, ?)', layerId, idx, chunkHash(layerId, idx, slice), slice);
      idx++;
    }
    // Written last, so a layer with no row here is incomplete.
    this.sqlExec('INSERT INTO lobe_layers (layer_id, bytes, chunk_bytes) VALUES (?, ?, ?)', layerId, buf.length, this.chunkBytes);
    return { layerId, bytes: buf.length, chunks: idx };
  }

  layer(layerId) {
    let m = this.meta.get(layerId);
    if (!m) {
      const [row] = [...this.sqlExec('SELECT bytes, chunk_bytes FROM lobe_layers WHERE layer_id = ?', layerId)];
      if (!row) throw new Error(`LayerMissing: layer ${layerId} is not stored or its write did not finish`);
      this.meta.set(layerId, m = { bytes: row.bytes, chunkBytes: row.chunk_bytes });
    }
    return m;
  }

  // Copies bytes [offset, offset + length) of a layer to the start of dest. Whole chunks are verified even when only
  // part of one is copied.
  readRangeInto(layerId, offset, length, dest) {
    const { bytes, chunkBytes } = this.layer(layerId);
    if (offset < 0 || length <= 0 || offset + length > bytes) throw new Error(`RangeError: layer ${layerId} has ${bytes} bytes, asked for ${offset}+${length}`);
    if (length > dest.length) throw new Error(`ScratchpadOverflow: layer ${layerId} needs ${length} bytes, scratchpad has ${dest.length}`);
    const first = Math.floor(offset / chunkBytes), last = Math.floor((offset + length - 1) / chunkBytes);
    let want = first;
    for (const row of this.sqlExec('SELECT chunk_idx, hash32, data FROM lobe_chunks WHERE layer_id = ? AND chunk_idx BETWEEN ? AND ? ORDER BY chunk_idx', layerId, first, last)) {
      const data = row.data instanceof Uint8Array ? row.data : new Uint8Array(row.data);
      const at = want * chunkBytes;
      const fail = (why) => { throw new Error(`PageCorruptionError: layer ${layerId} chunk ${want} ${why}`); };
      if (row.chunk_idx !== want) fail('is missing');
      if (data.length !== Math.min(chunkBytes, bytes - at)) fail('has the wrong length');
      if (this.verifyHash && chunkHash(layerId, want, data) !== row.hash32 >>> 0) fail('hash mismatch');
      const from = Math.max(offset, at), to = Math.min(offset + length, at + data.length);
      dest.set(data.subarray(from - at, to - at), from - offset);
      want++;
    }
    if (want !== last + 1) throw new Error(`PageCorruptionError: layer ${layerId} chunk ${want} is missing`);
    return length;
  }

  readLayerInto(layerId, scratchpad) {
    return this.readRangeInto(layerId, 0, this.layer(layerId).bytes, scratchpad);
  }
}
