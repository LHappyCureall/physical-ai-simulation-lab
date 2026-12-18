// Optional Chromium check for the complete offline V11 viewer.
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const {pathToFileURL} = require("node:url");
const path = require("node:path");
const rows = require("../reference/motion/test/score.json").rows;
(async () => {
  const browser = await chromium.launch({headless:true, channel:process.env.CHROME_CHANNEL,
                                         args:["--disable-gpu"]});
  try {
    const page = await browser.newPage({viewport:{width:1380,height:1170}});
    const errors = [];
    page.on("pageerror", err => errors.push(err.message));
    await page.route(/^https?:/, route => route.abort());
    await page.goto(pathToFileURL(path.resolve("reference/motion/index.html")).href);
    assert.equal(await page.locator("#case option").count(), rows.length);
    for (const [index,row] of rows.entries()) {
      await page.selectOption("#case",String(index));
      for (let i=0; i<5; i++) {
        await page.locator("#probe").fill(String(i));
        await page.locator("#photo").evaluate(async im => { await im.decode(); });
      }
      for (const tick of [0,30,60,72]) await page.locator("#replay").fill(String(tick));
      assert.equal(await page.innerText("#identifiedScore"), row.identified_mm.toFixed(2)+" mm");
      assert.doesNotMatch(await page.innerText("body"),/NaN|undefined|Infinity/);
    }
    await page.click("#worst");
    const worst = Math.max(...rows.map(r=>r.identified_mm));
    assert.equal(await page.innerText("#identifiedScore"),worst.toFixed(2)+" mm");
    await page.click("#back");
    assert.equal(await page.inputValue("#replay"),"71");
    await page.click("#step");
    await page.click("#play");
    await page.waitForFunction(()=>+document.querySelector("#replay").value < 72);
    await page.click("#play");
    await page.selectOption("#case","2");
    await page.locator("#replay").fill("72");
    await page.check("#active");
    if (process.argv[2]) await page.screenshot({path:process.argv[2],timeout:8000});
    for (const width of [1100,880,730,390]) {
      await page.setViewportSize({width,height:940});
      assert.ok(await page.evaluate(()=>document.body.scrollWidth<=innerWidth),String(width));
    }
    assert.deepEqual(errors,[]);
    console.log("Verified 24 cases, 120 images, scores, controls and responsive layout.");
  } finally { await browser.close(); }
})().catch(e=>{console.error(e);process.exitCode=1});
