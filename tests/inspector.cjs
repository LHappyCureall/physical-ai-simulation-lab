// Optional end-to-end test with Playwright and a local Chromium install.
const {chromium} = require("playwright");
const {pathToFileURL} = require("node:url");
const path = require("node:path");
const assert = require("node:assert/strict");

async function check() {
  const browser = await chromium.launch({headless: true, channel: process.env.CHROME_CHANNEL});
  try {
    const page = await browser.newPage({viewport:{width:1250,height:910}});
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(pathToFileURL(path.resolve(process.argv[2] || "reference/franka/inspect.html")).href);
    assert.equal(await page.locator("section").count(), 2);
    assert.equal(await page.locator(".row output").count(), 8);
    if (process.argv[3]) await page.screenshot({path:process.argv[3],fullPage:true});
    const actions = await page.evaluate(() => {
      const fire = (id, value) => {
        const el = document.getElementById(id);
        el.value = value;
        el.dispatchEvent(new Event("change"));
      };
      let total = 0;
      for (const p of ["prior","adaptive"]) {
        fire("policy",p);
        for (let i=0;i<document.getElementById("case").length;i++) {
          fire("case",i);
          for (let k=0;k<document.getElementById("action").length;k++) {
            fire("action",k);
            const time = document.getElementById("time");
            for (const step of [0,48,time.max]) {
              time.value = step;
              time.dispatchEvent(new Event("input"));
              if (/NaN|undefined|Infinity/.test(document.body.innerText)) throw Error("Invalid metric");
            }
            total++;
          }
        }
      }
      return total;
    });
    await page.setViewportSize({width:390,height:850});
    assert.ok(await page.evaluate(()=>document.body.scrollWidth <= innerWidth));
    assert.deepEqual(errors,[]);
    console.log("Checked",actions,"action comparisons at three time points plus mobile layout.");
  } finally {
    await browser.close();
  }
}
check().catch(error=>{ console.error(error); process.exitCode=1; });
