// Optional offline browser audit. Run from the project root with Playwright installed.
const {chromium}=require("playwright");
const assert=require("node:assert/strict");
const path=require("node:path");
const {pathToFileURL}=require("node:url");
(async()=>{
  const browser=await chromium.launch({headless:true, channel:process.env.CHROME_CHANNEL,
                                       args:["--disable-gpu"]});
  try {
    const page=await browser.newPage({viewport:{width:1440,height:1110}});
    const errors=[];
    page.on("pageerror",e=>errors.push(e.message));
    await page.route(/^https?:/,r=>r.abort());
    await page.goto(pathToFileURL(path.resolve("reference/joint/index.html")).href);
    for (const split of ["camera","test","shift"]){
      const {panels}=require("../reference/joint/"+split+"/scores.json");
      await page.selectOption("#split",split);
      assert.equal(await page.locator("#world option").count(), panels.length);
      const rows=await page.evaluate(()=>{
        const world=document.getElementById("world");
        const row=[];
        for(let i=0;i<world.options.length;i++){
          world.value=i;
          world.dispatchEvent(new Event("change"));
          const chosen=+document.querySelector('#plans [aria-pressed=true]').dataset.plan;
          const costs=Array.from(document.querySelectorAll("#plans button"),b=>{
            b.click();
            return Number(document.getElementById("truthScore").textContent);
          });
          row.push({chosen,costs});
        }
        return row;
      });
      for (const [i,r] of rows.entries()){
        assert.equal(r.chosen,panels[i].learned.choice);
        assert.equal(r.costs.length,8);
        r.costs.forEach((v,j)=>assert.ok(Math.abs(v-panels[i].cost_mm[j])<.0051));
      }
      await page.click("#worst");
      await page.click("#oracle");
      await page.click("#chosen");
      await page.locator("#photo").evaluate(im=>im.decode());
      await page.locator("#replay").fill("20");
      await page.click("#step");
      assert.equal(await page.inputValue("#replay"),"21");
      await page.click("#play");
      await page.waitForFunction(()=>+document.querySelector("#replay").value>21);
      await page.click("#play");
      await page.locator("#replay").fill("40");
      assert.doesNotMatch(await page.innerText("body"),/NaN|undefined|Infinity/);
      if (process.argv[2]) await page.screenshot({path:process.argv[2]+split+".png",timeout:9000});
    }
    for(const width of [1100,780,460,375]){
      await page.setViewportSize({width,height:900});
      assert.ok(await page.evaluate(()=>document.body.scrollWidth<=innerWidth),String(width));
    }
    assert.deepEqual(errors,[]);
    console.log("Verified 216 worlds, 1,728 scores, model choices, playback, offline and mobile.");
  } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
