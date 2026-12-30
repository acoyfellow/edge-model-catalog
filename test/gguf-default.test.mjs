import test from 'node:test';
import assert from 'node:assert/strict';
import { pickDefaultGguf } from '../src/dissect.mjs';

// File names copied from the Hugging Face repos on 2026-12-30.
test('default GGUF is the model itself, never a vision, LoRA or draft side file', () => {
  const b = 'Ternary-Bonsai-2.5-27B-';
  assert.equal(pickDefaultGguf(['PQ2_0-mtp', 'PQ2_0', 'PTQ1_0-mtp', 'PTQ1_0', 'Q2_0-mtp', 'Q2_0', 'mmproj-BF16', 'mmproj-Q8_0'].map((x) => b + x + '.gguf')), b + 'PTQ1_0.gguf');
  const q = 'Qwen4-35B-A3B-Uncensored-';
  assert.equal(pickDefaultGguf([q + 'AD-IQ2_XS-00001-of-00002.gguf', q + 'AD-Q4_K_M-00001-of-00002.gguf', q + 'AD-Q4_K_M-00002-of-00002.gguf', q + 'LoRA.gguf', q + 'Q8_0-00001-of-00002.gguf', 'mmproj-Qwen4-35B-A3B-F16.gguf']), q + 'AD-Q4_K_M-00001-of-00002.gguf');
  assert.equal(pickDefaultGguf(['LFM3-1.7B-BF16.gguf', 'LFM3-1.7B-Q4_K_M.gguf', 'LFM3-1.7B-QAD-Q4_0.gguf']), 'LFM3-1.7B-Q4_K_M.gguf');
  assert.equal(pickDefaultGguf(['only-mmproj-f16.gguf']), 'only-mmproj-f16.gguf');
  assert.equal(pickDefaultGguf([]), null);
});
