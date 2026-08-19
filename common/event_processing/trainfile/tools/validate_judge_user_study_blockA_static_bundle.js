#!/usr/bin/env node
const fs = require('fs');
const path = require('path');
const { JSDOM } = require('jsdom');

async function waitFor(cond, timeoutMs = 5000, intervalMs = 50) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    if (cond()) return;
    await new Promise(r => setTimeout(r, intervalMs));
  }
  throw new Error('Timed out waiting for condition');
}

async function main() {
  const bundleRoot = process.argv[2] || 'datasets/thesis/user_study/user_study_bundle_A_static_final';
  const htmlPath = path.resolve(bundleRoot, 'Run_A.html');
  if (!fs.existsSync(htmlPath)) {
    throw new Error(`Run_A.html not found: ${htmlPath}`);
  }

  const dom = await JSDOM.fromFile(htmlPath, {
    resources: 'usable',
    runScripts: 'dangerously',
    url: 'file://' + htmlPath,
    pretendToBeVisual: true,
  });
  const { window } = dom;

  await waitFor(() => !!window.document.querySelector('#participantId'));

  if (window.document.querySelector('#errorBox') && !window.document.querySelector('#errorBox').classList.contains('hidden')) {
    const msg = window.document.querySelector('#errorBox').textContent || '';
    throw new Error(`Startup error box already visible: ${msg}`);
  }

  const input = window.document.getElementById('participantId');
  input.value = 'smoke_user';
  if (typeof window.startSession !== 'function') {
    throw new Error('startSession() is not available on window');
  }
  window.startSession();

  await waitFor(() => {
    const mainUI = window.document.getElementById('mainUI');
    return mainUI && !mainUI.classList.contains('hidden');
  });

  const progressText = window.document.getElementById('progressText').textContent || '';
  const verb = window.document.getElementById('verbPrompt').textContent || '';
  const eventText = window.document.getElementById('eventText').textContent || '';
  const gifSrc = window.document.getElementById('gifView').getAttribute('src') || '';

  if (!/Sample\s+1\s*\//.test(progressText)) {
    throw new Error(`Unexpected progress text: ${progressText}`);
  }
  if (!verb.trim()) {
    throw new Error('Verb prompt is empty after starting session');
  }
  if (!eventText.trim()) {
    throw new Error('Event text is empty after starting session');
  }
  if (!gifSrc.includes('A/media/')) {
    throw new Error(`GIF src did not resolve into A/media/: ${gifSrc}`);
  }

  const gifPath = path.resolve(bundleRoot, gifSrc.split('?')[0]);
  if (!fs.existsSync(gifPath)) {
    throw new Error(`Resolved GIF path does not exist: ${gifPath}`);
  }

  const btns = [...window.document.querySelectorAll('#containsChoices .choice')];
  if (btns.length !== 3) {
    throw new Error(`Expected 3 choice buttons, got ${btns.length}`);
  }
  const prevArrow = window.document.getElementById('prevArrow');
  const nextArrow = window.document.getElementById('nextArrow');
  if (!prevArrow || !nextArrow) {
    throw new Error('Navigation arrows are missing');
  }
  if (!prevArrow.disabled) {
    throw new Error('Previous arrow should be disabled on the first sample');
  }
  if (!nextArrow.disabled) {
    throw new Error('Next arrow should be disabled before a choice is selected');
  }

  // Select with keyboard shortcut "2" => No
  window.document.dispatchEvent(new window.KeyboardEvent('keydown', { key: '2', bubbles: true }));
  if (!btns[1].classList.contains('active')) {
    throw new Error('Digit key 2 did not activate the No choice');
  }
  if (nextArrow.disabled) {
    throw new Error('Next arrow should be enabled after selecting an option');
  }

  // Move to next sample with keyboard shortcut Right Arrow
  window.document.dispatchEvent(new window.KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true }));
  await waitFor(() => {
    const txt = window.document.getElementById('progressText').textContent || '';
    return /Sample\s+2\s*\//.test(txt);
  });

  // Move back with Left Arrow
  window.document.dispatchEvent(new window.KeyboardEvent('keydown', { key: 'ArrowLeft', bubbles: true }));
  await waitFor(() => {
    const txt = window.document.getElementById('progressText').textContent || '';
    return /Sample\s+1\s*\//.test(txt);
  });

  console.log('[blockA-static-validate] OK');
  console.log(`  bundle_root: ${path.resolve(bundleRoot)}`);
  console.log(`  progress: ${progressText}`);
  console.log(`  verb: ${verb}`);
  console.log(`  event_text: ${eventText}`);
  console.log(`  gif_src: ${gifSrc}`);
}

main().catch(err => {
  console.error('[blockA-static-validate] FAILED');
  console.error(err && err.stack ? err.stack : String(err));
  process.exit(1);
});
