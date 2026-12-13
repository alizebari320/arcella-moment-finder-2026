// Run against an empty, disposable Arcella instance. Requires Playwright and espeak-ng.
const assert = require('node:assert/strict');
const {execFileSync} = require('node:child_process');
const fs = require('node:fs');
const http = require('node:http');
const os = require('node:os');
const path = require('node:path');
const {chromium} = require(process.env.PLAYWRIGHT_MODULE || 'playwright');

async function checkClearCam(page, source, port, caption) {
  const name = 'ClearCam - Yard north - 2026-12-04.mp4';
  const size = fs.statSync(source).size;
  const requests = [];
  const server = http.createServer((req, res) => {
    const url = new URL(req.url, 'http://127.0.0.1');
    const camera = url.searchParams.get('cam');
    requests.push(camera);
    if (req.method !== 'GET' || url.pathname !== '/export' || url.searchParams.get('date') !== '2026-12-04') {
      res.writeHead(404).end();
    } else if (camera === 'Interrupted camera') {
      res.writeHead(200, {'Content-Type': 'video/mp4', 'Content-Length': size});
      res.end('partial recording');
    } else if (camera === 'Yard north') {
      res.writeHead(200, {'Content-Type': 'video/mp4', 'Content-Length': size});
      fs.createReadStream(source).pipe(res);
    } else {
      res.writeHead(404).end();
    }
  });
  await new Promise((resolve, reject) => server.once('error', reject).listen(port, '127.0.0.1', resolve));
  try {
    await page.setViewportSize({width: 320, height: 800});
    await page.getByText('Import from ClearCam', {exact: true}).click();
    for (const code of ['ckb', 'kmr-x-badini', 'kmr', 'ar', 'en']) {
      await page.locator('#locale').selectOption(code);
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), code);
    }
    const submit = page.getByRole('button', {name: 'Import recording'});
    await page.getByLabel('Recording date').fill('2026-12-04');
    await page.getByLabel('Camera name').fill('Interrupted camera');
    await submit.click();
    await page.getByText(/The ClearCam export ended early/).waitFor();
    const afterFailure = await (await page.request.get('/api/videos')).json();
    assert.equal(afterFailure.videos.length, 1);
    assert.equal(fs.readdirSync(path.dirname(afterFailure.videos[0].path)).some(file => file.endsWith('.part')), false);

    await page.getByLabel('Camera name').fill('Yard north');
    await submit.click();
    await page.getByText(`${name} is ready to search and play.`, {exact: true}).waitFor({timeout: 180_000});
    const {videos} = await (await page.request.get('/api/videos')).json();
    const imported = videos.find(video => video.name === name);
    assert.ok(imported);
    assert.deepEqual(fs.readFileSync(imported.path), fs.readFileSync(source));
    await page.locator('#q').fill(caption);
    await page.getByRole('button', {name: 'Find', exact: true}).click();
    await page.locator('#answerJump').waitFor();
    await page.waitForFunction(media => {
      const video = document.querySelector('#v');
      return video.getAttribute('src') === media && !video.seeking && video.currentTime >= 7 && video.videoWidth > 0;
    }, imported.media_url);
    await page.once('dialog', dialog => dialog.accept());
    await page.getByRole('button', {name: `Remove ${name}`}).click();
    await page.getByText('Video removed.', {exact: true}).waitFor();
    assert.ok(fs.existsSync(source));
    assert.equal(fs.existsSync(imported.path), false);
    assert.deepEqual(requests, ['Interrupted camera', 'Yard north']);
    console.log('ClearCam: five mobile locales, recoverable interrupted export, import, search/play, and copy-only deletion');
  } finally {
    await new Promise(resolve => server.close(resolve));
  }
}

async function main() {
  const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'arcella-test-'));
  const demo = path.join(__dirname, '../data/videos/demo_clip_1.mp4');
  const short = path.join(temp, 'short.mp4');
  const captions = path.join(temp, 'caption.srt');
  const speech = path.join(temp, 'speech.wav');
  const caption = 'The quartz lantern was delivered.';
  fs.writeFileSync(captions, `1\n00:00:07,000 --> 00:00:08,000\n${caption}\n\n2\n00:00:08,250 --> 00:00:09,250\n${caption}\n`);
  execFileSync('espeak-ng', ['-s', '125', '-w', speech, 'A bright purple umbrella. The bright purple umbrella is ready.']);
  execFileSync('ffmpeg', ['-v', 'error', '-i', demo, '-i', captions, '-itsoffset', '1.5', '-i', speech,
    '-map', '0:v:0', '-map', '1:s:0', '-map', '2:a:0', '-t', '12', '-c:v', 'copy',
    '-c:s', 'mov_text', '-c:a', 'aac', short]);
  execFileSync('.venv/bin/python', ['-c', `
import sys
import numpy as np
from src.media.ingest import iter_audio_chunks

with_audio = iter_audio_chunks(sys.argv[1])
try:
    _, samples = next(with_audio)
    first_audible_sample = np.flatnonzero(np.abs(samples) > 0.02)[0]
    assert 1.4 < first_audible_sample / 16000 < 1.9, first_audible_sample
finally:
    with_audio.close()
`, short], {cwd: path.join(__dirname, '..')});
  const browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH,
    args: ['--autoplay-policy=no-user-gesture-required']});
  try {
    const baseURL = process.env.ARCELLA_TEST_URL || 'http://127.0.0.1:8876';
    const page = await browser.newPage({baseURL, permissions: ['clipboard-read', 'clipboard-write']});
    const errors = [];
    const remote = [];
    page.on('pageerror', error => errors.push(String(error)));
    await page.route('**/*', route => {
      if (new URL(route.request().url()).origin === new URL(baseURL).origin) return route.continue();
      remote.push(route.request().url());
      return route.abort();
    });
    async function get(url) { return (await page.request.get(url)).json(); }
    async function search(q, lang) { return (await page.request.post('/api/search', {data: {q, lang}})).json(); }
    assert.deepEqual((await get('/api/videos')).videos, [], 'Use an empty test instance');
    await page.goto('/');
    await page.waitForLoadState('networkidle');
    await page.locator('#welcome-title').waitFor();
    assert.equal(await page.locator('#q').isVisible(), false);
    assert.equal(await page.locator('.brand-wordmark').textContent(), 'Arcella');
    assert.equal(await page.locator('.brand img').count(), 0);
    const enter = page.locator('.enter');
    if (process.env.ARCELLA_SCREENSHOT_DIR) {
      await page.screenshot({path: path.join(process.env.ARCELLA_SCREENSHOT_DIR, 'entrance.png'), fullPage: true});
    }
    await page.setViewportSize({width: 320, height: 800});
    for (const code of ['ckb', 'kmr-x-badini', 'kmr', 'ar', 'en']) {
      await page.locator('#locale').selectOption(code);
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), code);
    }
    if (process.env.ARCELLA_SCREENSHOT_DIR) {
      await page.screenshot({path: path.join(process.env.ARCELLA_SCREENSHOT_DIR, 'entrance-mobile.png'), fullPage: true});
    }
    await enter.focus();
    await page.keyboard.press('Enter');
    await page.waitForFunction(() => document.activeElement?.id === 'search-title');
    assert.equal(await page.locator('#welcome').isVisible(), false);
    await page.goBack();
    await page.locator('#welcome-title').waitFor();
    await page.goForward();
    await page.locator('#q').waitFor();
    for (const [code, direction] of [['ckb', 'rtl'], ['kmr-x-badini', 'rtl'], ['kmr', 'ltr'], ['ar', 'rtl'], ['en', 'ltr']]) {
      await page.locator('#locale').selectOption(code);
      assert.equal(await page.locator('html').getAttribute('dir'), direction);
      assert.equal(await page.locator('html').getAttribute('lang'), code);
      await page.locator('#lang').selectOption(code);
      assert.equal(await page.locator('.examples, #chips').count(), 0);
      assert.equal(await page.locator('#q').getAttribute('placeholder'), null);
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth), code);
    }
    await page.setViewportSize({width: 360, height: 800});
    await page.locator('#locale').selectOption('ckb');
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth));
    await page.locator('#locale').selectOption('en');
    await page.setViewportSize({width: 1440, height: 900});
    console.log('Entrance and workspace: text wordmark, keyboard navigation, browser history, all five locales at 320 px, and no suggestions');

    const [chooser] = await Promise.all([
      page.waitForEvent('filechooser'),
      page.getByText('Drop videos here or click to choose').click(),
    ]);
    await chooser.setFiles([demo, short]);
    await page.waitForFunction(() => document.querySelectorAll('#upStatus .ok').length === 2, null, {timeout: 180_000});
    const [first, second] = (await get('/api/videos')).videos;
    assert.equal(second.name, 'short.mp4');
    console.log('Upload: both files indexed through the browser picker');
    const status = await get('/api/index/status');
    assert.equal(status.caption_segments, 2);
    assert.ok(status.speech_segments > 0);
    const captionSearch = await search(caption, 'en');
    assert.equal(captionSearch.answer.kind, 'caption');
    assert.equal(captionSearch.answer.timestamp_sec, captionSearch.results[captionSearch.answer.result_index].start_sec);
    const captionsFound = captionSearch.results;
    assert.deepEqual(captionsFound.filter(hit => hit.video_id === second.id && hit.timed_text_source === 'caption'
      && hit.speech_text === caption).map(hit => hit.start_sec).sort((a, b) => a - b), [7, 8.25]);
    const speechSearch = await search('bright purple umbrella', 'en');
    assert.equal(speechSearch.answer.kind, 'speech');
    const spoken = speechSearch.results;
    assert.ok(spoken.some(hit => hit.video_id === second.id && hit.timed_text_source === 'speech'
      && /purple umbrella/i.test(hit.speech_text) && hit.start_sec >= 0.9 && hit.start_sec < 3), JSON.stringify(spoken));
    const spokenQuestion = await search('When does someone say "bright purple umbrella"?', 'en');
    assert.equal(spokenQuestion.answer.kind, 'speech');
    assert.equal(spokenQuestion.answer.timestamp_sec, speechSearch.answer.timestamp_sec);
    const unspokenQuestion = await search('Where did someone say "quartz lantern"?', 'en');
    assert.equal(unspokenQuestion.answer.timestamp_sec, null);
    assert.deepEqual(unspokenQuestion.results, []);
    console.log('Timed text: both captions from the same visual window and delayed Whisper speech kept their own timestamps');

    const library = page.locator('#lib2');
    await page.locator('#filter').fill(second.name);
    assert.equal(await library.locator('[data-play]').count(), 1);
    await page.locator('#filter').clear();
    for (const entry of [first, second]) {
      await library.getByRole('button', {name: `Play ${entry.name}`}).click();
      await page.waitForFunction(([src, duration]) => {
        const v = document.querySelector('#v');
        return v.getAttribute('src') === src && Math.abs(v.duration - duration) < 0.2
          && v.videoWidth > 0 && v.currentTime > 0.25 && !v.paused;
      }, [entry.media_url, entry.duration]);
      await page.locator('#v').evaluate(video => { video.currentTime = 8; });
      await page.waitForFunction(() => {
        const v = document.querySelector('#v');
        return !v.seeking && v.currentTime >= 8;
      });
      const partial = await page.request.get(entry.media_url, {headers: {Range: 'bytes=-128'}});
      assert.equal(partial.status(), 206);
      assert.equal(partial.headers()['content-type'], 'video/webm');
      assert.equal((await partial.body()).length, 128);
    }
    console.log('Playback: Chromium decoded, played and sought both formerly unsupported files');

    await page.locator('#v').evaluate(video => { video.pause(); video.currentTime = 3; });
    await page.locator('#q').fill(caption);
    await page.getByRole('button', {name: 'Find', exact: true}).click();
    const answer = page.locator('#answerText');
    const timeButton = answer.getByRole('button');
    await timeButton.waitFor();
    assert.equal(await timeButton.count(), 1);
    assert.equal(await timeButton.textContent(), captionSearch.answer.timecode);
    assert.equal(await answer.textContent(), captionSearch.answer.text);
    assert.equal(await page.locator('.hit').count(), 0);
    const selectedCaption = captionSearch.results[captionSearch.answer.result_index];
    await page.waitForFunction(([media, timestamp]) => {
      const v = document.querySelector('#v');
      return v.getAttribute('src') === media && v.readyState >= 2 && !v.seeking && v.paused
        && Math.abs(v.currentTime - timestamp) < .05;
    }, [selectedCaption.media_url, captionSearch.answer.timestamp_sec]);
    assert.equal(await page.locator('#markers span').count(), 1);
    const scrubTime = await page.locator('#scrub').getAttribute('aria-valuetext');
    const [hours, minutes, seconds] = scrubTime.split(':').map(Number);
    assert.ok(Math.abs(hours * 3600 + minutes * 60 + seconds - captionSearch.answer.timestamp_sec) < .11);
    await page.locator('#copy').click();
    await page.getByText('Timecode copied', {exact: true}).waitFor();
    assert.equal(await page.evaluate(() => navigator.clipboard.readText()), `${second.name} ${captionSearch.answer.timecode}`);
    console.log('Repeated captions: one timeline marker; automatic seek paused at the same timecode as the answer and copy');

    await page.locator('#q').fill('Where does a red car appear?');
    await page.getByRole('button', {name: 'Find', exact: true}).click();
    await page.getByText("I couldn't verify a red car in the checked frames.", {exact: true}).waitFor();
    assert.equal(await timeButton.isVisible(), false);
    assert.equal(await page.locator('#v').getAttribute('src'), second.media_url);
    assert.equal(await page.locator('#v').evaluate(v => v.currentTime), captionSearch.answer.timestamp_sec);
    assert.equal(await page.locator('#markers span').count(), 0);
    const unsupported = await search('a red circle', 'en');
    assert.ok(unsupported.results.length > 0, 'Ranked visual candidates remain available to benchmarks');
    assert.equal(unsupported.answer.timestamp_sec, null);
    const badiniPhrase = await search('ئۆتۆمبێلەکا سۆر', 'kmr-x-badini');
    assert.ok(badiniPhrase.results.length > 0, 'Bare Badini object phrases keep visual candidates');
    assert.equal(badiniPhrase.answer.timestamp_sec, null);
    assert.ok(badiniPhrase.timings_ms.total < 1000, `Badini phrase took ${badiniPhrase.timings_ms.total} ms`);
    await page.locator('#q').fill('a red circle');
    await page.getByRole('button', {name: 'Find', exact: true}).click();
    await page.locator('#rankedResults').waitFor();
    assert.equal(await page.locator('#rankedList button').count(), Math.min(5, unsupported.results.length));
    const candidate = unsupported.results[0];
    await page.locator('#rankedList button').first().click();
    await page.waitForFunction(([media, timestamp]) => {
      const v = document.querySelector('#v');
      return v.getAttribute('src') === media && v.readyState >= 1 && !v.seeking
        && Math.abs(v.currentTime - timestamp) < .15;
    }, [candidate.media_url, candidate.preview_sec]);
    assert.equal(await page.locator('#markers span').count(), 0);
    console.log('Ranked candidates: unverified top-five results are reviewable without presenting a false timecode');
    console.log('Visual search: unsupported similarity matches have no timecode, even with ranked candidates');
    const missing = await search('When does an elephant appear?', 'en');
    assert.equal(missing.answer.timestamp_sec, null);
    assert.deepEqual(missing.results, []);
    const captionOnly = await search('When does the quartz lantern appear?', 'en');
    assert.equal(captionOnly.answer.timestamp_sec, null);
    assert.deepEqual(captionOnly.results, []);
    await page.locator('#q').fill('When does an elephant appear?');
    await page.getByRole('button', {name: 'Find', exact: true}).click();
    await page.getByText("I couldn't verify an elephant in the checked frames.", {exact: true}).waitFor();
    assert.equal(await timeButton.isVisible(), false);
    assert.equal(await page.locator('#v').getAttribute('src'), second.media_url);
    assert.equal(await page.locator('#markers span').count(), 0);
    console.log('Appearance search: absent subjects and caption-only mentions supplied no timestamp');
    if (process.env.ARCELLA_SCREENSHOT_DIR) {
      await page.screenshot({path: path.join(process.env.ARCELLA_SCREENSHOT_DIR, 'desktop.png'), fullPage: true});
      await page.setViewportSize({width: 390, height: 844});
      await page.locator('#locale').selectOption('ckb');
      await page.screenshot({path: path.join(process.env.ARCELLA_SCREENSHOT_DIR, 'sorani-mobile.png'), fullPage: true});
      await page.locator('#locale').selectOption('en');
      await page.setViewportSize({width: 1440, height: 900});
    }

    page.once('dialog', dialog => dialog.accept());
    await library.getByRole('button', {name: `Remove ${first.name}`}).click();
    await page.waitForFunction(() => document.querySelector('#libraryStatus').textContent === 'Video removed.',
      null, {timeout: 120_000});
    assert.equal(fs.existsSync(first.path), false);
    assert.equal(fs.existsSync(second.path), true);
    assert.equal((await page.request.get(first.media_url)).status(), 404);
    assert.deepEqual((await get('/api/videos')).videos.map(row => row.id), [second.id]);
    const survivorHits = (await search(caption, 'en')).results;
    assert.ok(survivorHits.length && survivorHits.every(hit => hit.video_id === second.id));
    assert.ok(survivorHits.some(hit => hit.timed_text_source === 'caption' && hit.speech_text === caption));
    const thumbnail = await page.request.get(`/api/thumb/${second.id}?t=8`);
    assert.equal(thumbnail.status(), 200);
    assert.equal(thumbnail.headers()['content-type'], 'image/jpeg');

    page.once('dialog', dialog => dialog.accept());
    await page.getByRole('button', {name: 'Clear all'}).click();
    await library.getByText('No videos indexed yet.').waitFor();
    assert.equal(fs.existsSync(second.path), false);
    assert.equal((await page.request.post('/api/search', {data: {q: 'red circle'}})).status(), 503);
    console.log('Remove and Clear all: source files, playback URLs and search updated correctly');

    await page.locator('#file').setInputFiles({name: 'invalid.mp4', mimeType: 'video/mp4', buffer: Buffer.from('not a video')});
    await page.locator('#upStatus .bad').waitFor({timeout: 120_000});
    assert.deepEqual((await get('/api/videos')).videos, []);
    await page.locator('#file').setInputFiles(demo);
    await page.waitForFunction(() => document.querySelectorAll('#upStatus .ok').length === 1, null, {timeout: 120_000});
    const [newVideo] = (await get('/api/videos')).videos;
    assert.ok(newVideo.id > second.id && fs.existsSync(demo));
    if (process.env.ARCELLA_TEST_CLEARCAM_PORT) {
      await checkClearCam(page, short, Number(process.env.ARCELLA_TEST_CLEARCAM_PORT), caption);
    }
    assert.deepEqual(errors, []);
    assert.deepEqual(remote, []);
    console.log('Invalid upload: failure displayed, then re-upload indexed under a new ID; no browser errors or external requests');
  } finally {
    await browser.close();
    fs.rmSync(temp, {recursive: true});
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
