/** Tiny runner: works on Node 14+ (no node:test dependency). */
import * as stitch from './stitch.test.mjs'
import * as resample from './resample.test.mjs'

const cases = Object.entries({ ...stitch, ...resample })
let failed = 0
for (const [name, fn] of cases) {
  try {
    await fn()
    console.log(`ok  ${name}`)
  } catch (err) {
    failed++
    console.error(`FAIL ${name}: ${err.message}`)
  }
}
console.log(`${cases.length - failed}/${cases.length} passed`)
if (failed) process.exit(1)
