// Drives Settings -> Index maintenance in real Edge against a running server.
//
//   python -m src.server --port 8799
//   node scripts/settings-check.mjs [out.png]
//
// Optional flags:
//   SETTINGS_REBUILD=1       click "Rebuild text index" and wait for its summary
//   SETTINGS_DELETE_CACHE=1  delete the app-owned image-model cache and confirm
//
// Uses the installed Edge (channel: msedge), like the other check scripts.
import { chromium } from 'playwright'

const base = process.env.SETTINGS_URL || 'http://127.0.0.1:8799/'
const out = process.argv[2] || 'settings.png'
const rebuild = process.env.SETTINGS_REBUILD === '1'
const deleteCache = process.env.SETTINGS_DELETE_CACHE === '1'

const browser = await chromium.launch({ channel: 'msedge', headless: true })
const context = await browser.newContext({
  viewport: { width: 1260, height: 900 },
  deviceScaleFactor: 1,
})
const page = await context.newPage()

const problems = []
const report = (text) => console.log(`[${new Date().toISOString().slice(11, 19)}] ${text}`)
page.on('pageerror', (error) => problems.push(`pageerror: ${error}`))
page.on('console', (message) => {
  if (message.type() === 'error') problems.push(`console: ${message.text()}`)
})

await page.goto(base, { waitUntil: 'load' })
await page.waitForSelector('.navitem', { timeout: 15000 })
await page.locator('.navitem', { hasText: 'Settings' }).click()
await page.waitForSelector('text=Index maintenance', { timeout: 15000 })

const bodyText = await page.locator('body').innerText()
for (const stale of ['python -m src.embed', 'scripts/build_visual_index', 'src.corpus --build']) {
  if (bodyText.includes(stale)) problems.push(`Settings still shows the source command: ${stale}`)
}

const commands = await page.locator('.commandrow code.cmd').allInnerTexts()
report(`copyable commands: ${JSON.stringify(commands)}`)
if (!commands.some((text) => text.includes('rebuild-text --force'))) {
  problems.push('no copyable rebuild-text command')
}
if (!commands.some((text) => text.includes('rebuild-visual --force'))) {
  problems.push('no copyable rebuild-visual command')
}

const buttons = await page.getByRole('button').allInnerTexts()
for (const label of [
  'Rebuild text index',
  'Rebuild page-image index',
  'Delete text index',
  'Delete page-image index',
]) {
  if (!buttons.some((text) => text.trim() === label)) problems.push(`missing button: ${label}`)
}

await page.waitForSelector('.visionbox', { timeout: 60000 }).catch(() => {
  problems.push('the page-image retrieval status never appeared')
})
const cacheBox = page.locator('.visionbox', { hasText: 'Image model storage' })
await cacheBox.waitFor({ timeout: 60000 }).catch(() => {
  problems.push('the image model storage box never appeared')
})
report(`cache box: ${(await cacheBox.innerText().catch(() => '')).replace(/\s+/g, ' ')}`)

if (rebuild) {
  await page.getByRole('button', { name: 'Rebuild text index' }).first().click()
  const progress = page.locator('.uploadprogress')
  await progress.waitFor({ timeout: 15000 })
  report(`progress: ${(await progress.innerText()).replace(/\s+/g, ' ')}`)
  const note = page.locator('.settingsnote', { hasText: 'Text index rebuilt:' })
  await note.waitFor({ timeout: 420000 })
  report(`done: ${(await note.innerText()).replace(/\s+/g, ' ')}`)
  if (await progress.count()) problems.push('the rebuild progress box stayed after finishing')
}

if (deleteCache) {
  await page.getByRole('button', { name: 'Delete image model cache' }).click()
  await page.getByRole('button', { name: 'Confirm delete' }).click()
  const note = page.locator('.settingsnote', { hasText: 'Deleted app-owned image-model cache' })
  await note.waitFor({ timeout: 30000 })
  report(`deleted: ${(await note.innerText()).replace(/\s+/g, ' ')}`)
  await page.waitForFunction(
    () => {
      const box = [...document.querySelectorAll('.visionbox')].find((node) =>
        node.textContent.includes('Image model storage'),
      )
      return box && /not downloaded yet/.test(box.textContent)
    },
    undefined,
    { timeout: 30000 },
  )
  report(`after delete: ${(await cacheBox.innerText()).replace(/\s+/g, ' ')}`)
}

await page.screenshot({ path: out, fullPage: true })
console.log(JSON.stringify({ out, commands, problems }, null, 2))
await browser.close()
if (problems.length) process.exitCode = 1
