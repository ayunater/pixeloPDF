// Regression check for upload progress and Cancel, through real Edge:
//
//   python -m src.server --port 8777   # then
//   node scripts/upload-check.mjs BIG.pdf SMALL.pdf
//
// BIG.pdf must be large enough that indexing takes a few embedding batches;
// SMALL.pdf is a one-page text PDF. The check cancels BIG.pdf (expecting the
// progress bar, a cancelled notice and no new document), then adds SMALL.pdf,
// waits for it to complete and removes it again. The upload panel must name
// both text embedding and image embedding instead of pages or a progress bar.
//
// Optional env: SHOT_URL, UPLOAD_SHOT=/path/to/progress.png
import { chromium } from 'playwright'

const base = process.env.SHOT_URL || 'http://127.0.0.1:8777/'
const big = process.argv[2]
const small = process.argv[3]
if (!big || !small) {
  console.error('usage: node scripts/upload-check.mjs BIG.pdf SMALL.pdf')
  process.exit(2)
}

const browser = await chromium.launch({ channel: 'msedge', headless: true })
const page = await browser.newPage({ viewport: { width: 1260, height: 820 } })
const problems = []
page.on('pageerror', (error) => problems.push(String(error)))
page.on('console', (message) => {
  if (message.type() === 'error') problems.push(message.text())
})
page.on('dialog', (dialog) => dialog.accept())

const mineCount = () => page.locator('.docspage .docsection').first().locator('.docrow').count()

await page.goto(base)
await page.waitForSelector('.empty')
await page.locator('.navitem', { hasText: 'Documents' }).click()
await page.waitForSelector('.docspage')
const before = await mineCount()

// -- cancel a big upload ---------------------------------------------------
await page.locator('input[type=file]').setInputFiles(big)
await page.waitForSelector('.uploadprogress', { timeout: 15000 })

await page
  .waitForFunction(
    () => {
      const text = document.querySelector('.embedphase[data-phase="text"]')
      if (!text) return false
      if (text.classList.contains('done')) return true
      const state = text.querySelector('.embedphasestate')?.textContent || ''
      return text.classList.contains('running') && /\d+%/.test(state)
    },
    undefined,
    { timeout: 60000 },
  )
  .catch(() => problems.push('text embedding progress never appeared'))

const progress = {
  head: (await page.locator('.uploadprogresshead').innerText()).trim(),
  foot: (await page.locator('.uploadprogressfoot span').innerText()).trim(),
  phases: await page.locator('.embedphase').allInnerTexts(),
  button: (await page.locator('.cancelupload').innerText()).trim(),
}
console.log('progress |', JSON.stringify(progress))
const phaseText = progress.phases.join(' | ').replace(/\s+/g, ' ')
if (progress.phases.length !== 2) problems.push(`expected two embedding phases, got ${progress.phases.length}`)
if (!/Text embedding/.test(phaseText)) problems.push('upload panel did not name text embedding')
if (!/Image embedding/.test(phaseText)) problems.push('upload panel did not name image embedding')
if (!/text chunks embedded|page images embedded/.test(phaseText)) {
  problems.push('upload panel did not show embedding counts')
}
if ((await page.locator('.progressbar').count()) !== 0) {
  problems.push('upload panel still rendered a generic progress bar')
}

if (process.env.UPLOAD_SHOT) {
  await page.screenshot({ path: process.env.UPLOAD_SHOT })
  console.log('shot |', process.env.UPLOAD_SHOT)
}

await page.locator('.cancelupload').click()
await page.waitForSelector('.uploadnotice', { timeout: 30000 })
await page.waitForSelector('.uploadprogress', { state: 'detached', timeout: 30000 })
const notice = (await page.locator('.uploadnotice').innerText()).trim()
console.log('cancelled |', JSON.stringify(notice))
if (!/cancelled/i.test(notice)) problems.push('cancel did not show a cancelled notice')
if ((await mineCount()) !== before) problems.push('a cancelled upload added a document row')
if (await page.locator('.uploaderror').count()) problems.push('cancel rendered as an upload error')

// -- add a small PDF and remove it ----------------------------------------
await page.locator('input[type=file]').setInputFiles(small)
await page.waitForFunction(
  (count) => document.querySelectorAll('.docspage .docsection:first-of-type .docrow').length === count + 1,
  before,
  { timeout: 60000 },
)
await page.waitForSelector('.uploadprogress', { state: 'detached', timeout: 30000 })
const row = page.locator('.docspage .docsection').first().locator('.docrow', { hasText: 'upload-check' })
if ((await row.count()) !== 1) problems.push('the small PDF did not appear under Your PDFs')
console.log('added |', JSON.stringify((await row.first().innerText()).trim().replace(/\s+/g, ' ')))

await row.first().locator('.removedoc').click()
await page.waitForFunction(
  (count) => document.querySelectorAll('.docspage .docsection:first-of-type .docrow').length === count,
  before,
  { timeout: 30000 },
)
console.log('removed | mine now', await mineCount())

await browser.close()
if (problems.length > 0) {
  console.error('problems:', problems)
  process.exit(1)
}
console.log('upload check: ok')
