// Regression check for Stop, through real Edge:
//
//   python -m src.server --port 8777   # then
//   node scripts/stop-check.mjs
//
// Two things are easy to get wrong here: pressing Stop must not look like a
// failed question, and the half answer must not enter History. The check drives
// the button and Escape, then asks again to prove the composer is usable.
import { chromium } from 'playwright'

const base = process.env.SHOT_URL || 'http://127.0.0.1:8777/'
const browser = await chromium.launch({ channel: 'msedge', headless: true })
const page = await browser.newPage({ viewport: { width: 1260, height: 820 } })
const problems = []
page.on('pageerror', (error) => problems.push(String(error)))
page.on('console', (message) => {
  if (message.type() === 'error') problems.push(message.text())
})

const saved = () =>
  page.evaluate(() => JSON.parse(localStorage.getItem('pixelopdf.history') || '[]').length)

await page.goto(base)
await page.waitForSelector('.empty')
const before = await saved()

// -- the button ------------------------------------------------------------
await page.locator('.prompt').fill('What is a process?')
await page.keyboard.press('Enter')
await page.waitForSelector('.send.stop', { timeout: 20000 })

// Wait for the model to paint something, so the stop has text to keep. The
// first piece is slow on LM Studio (about 12 s), so this is the long wait.
await page
  .waitForFunction(
    () => (document.querySelector('.answer .ansbody')?.innerText || '').length > 40,
    undefined,
    { timeout: 180000 },
  )
  .catch(() => problems.push('no streamed text arrived before the stop'))
const partial = (await page.locator('.answer .ansbody').innerText()).trim()
console.log('painted before stop |', JSON.stringify(partial.slice(0, 60)))

await page.locator('.send.stop').click()
await page.waitForSelector('.stopped', { timeout: 20000 })
await page.waitForSelector('.send.stop', { state: 'detached', timeout: 20000 })

console.log('stop note |', (await page.locator('.stopped').innerText()).trim())
if (await page.locator('.errorbox').count()) problems.push('stop rendered as an error box')
if ((await page.locator('.sourcerow').count()) > 0) {
  problems.push('a stopped turn claims sources it never received')
}
if ((await saved()) !== before) problems.push('a stopped answer was written to History')

// -- Escape, and the composer still works ----------------------------------
await page.locator('.prompt').fill('What is a thread?')
await page.keyboard.press('Enter')
await page.waitForSelector('.send.stop', { timeout: 20000 })
await page.waitForTimeout(1500)
await page.keyboard.press('Escape')
await page.waitForSelector('.send.stop', { state: 'detached', timeout: 20000 })
const notes = await page.locator('.stopped').count()
console.log('stopped turns |', notes)

await page.locator('.prompt').fill('What is a process?')
const send = page.locator('.send:not(.stop)')
if (await send.isDisabled()) problems.push('send stayed disabled after a stop')
console.log('draft |', await page.locator('.prompt').inputValue())
await page.locator('.send:not(.stop)').click()
await page.waitForTimeout(700)
console.log(
  'after click | busy button:',
  await page.locator('.send.stop').count(),
  '| status:',
  (await page.locator('.status').innerText()).trim(),
  '| turns:',
  await page.locator('.turn').count(),
)
await page.waitForSelector('.send.stop', { timeout: 20000 })
await page.waitForSelector('.sourcerow', { timeout: 180000 })
console.log('third ask | sources', await page.locator('.sourcerow').count())
if ((await page.locator('.errorbox').count()) > 0) problems.push('the ask after a stop failed')

await browser.close()
if (problems.length > 0) {
  console.error('problems:', problems)
  process.exit(1)
}
console.log('stop check: ok')
