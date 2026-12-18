// Optional real-browser check. A local build of Chromium with MP4 playback is required.
const assert=require("node:assert/strict");
const path=require("node:path");
const {pathToFileURL}=require("node:url");
const {chromium}=require("playwright");
(async()=>{
  const browser=await chromium.launch({headless:true,channel:process.env.CHROME_CHANNEL});
  try{
    const page=await browser.newPage({viewport:{width:1360,height:930}});
    const errors=[];
    page.on("pageerror",e=>errors.push(e.message));
    await page.route(/^https?:/,route=>{errors.push(route.request().url());return route.abort()});
    await page.goto(pathToFileURL(path.resolve(process.argv[2]||"reference/assets/index.html")).href);
    if(process.argv[3])await page.screenshot({path:process.argv[3],fullPage:true});
    const sample=()=>page.locator("#viewport").evaluate(c=>{
      const data=c.getContext("2d").getImageData(0,0,c.width,c.height).data;
      let hash=0,drawn=0;
      for(let i=0;i<data.length;i+=124){
        if(data[i+3])drawn++;
        hash=(Math.imul(hash,31)+data[i]+data[i+1])>>>0;
      }
      if(drawn<3)throw new Error("No geometry rendered");
      return hash;
    });
    for(const id of ["canopy","player","pepper"]){
      await page.click("#"+id);
      await page.click("#geometry");
      const initial=await sample();
      await page.press("#viewport","ArrowRight");
      assert.notEqual(await sample(),initial);
      await page.click("#plus");
      await page.click("#rotate");
      assert.equal(await page.getAttribute("#rotate","aria-pressed"),"true");
      await page.click("#reset");
      assert.equal(await sample(),initial);
      await page.click("#overlay");
      assert.notEqual(await sample(),initial);
      await page.click("#collision");
      assert.notEqual(await sample(),initial);
      if(await page.isVisible("#explode")){
        await page.fill("#explode","65");
        assert.equal(await page.textContent("#percent"),"65%");
      }else assert.equal(await page.textContent("#count"),"1");
      await page.click("#simulation");
      await page.waitForFunction(()=>document.querySelector("#film").readyState>=1);
      await page.fill("#timeline","60");
      assert.equal(await page.textContent("#sample"),"Frame 060");
      assert.equal(await page.textContent("#position b"),"2.00");
      assert.equal(await page.locator("#film").evaluate(f=>f.currentTime),2);
      await page.selectOption("#signal",{index:1});
      await page.click("#play");
      await page.waitForFunction(()=>Number(document.getElementById("timeline").value)>60);
      await page.click("#play");
      await page.fill("#timeline","120");
      assert.equal(await page.textContent("#sample"),"Frame 120");
      await page.click("#plot");
      assert.ok(Math.abs(Number(await page.inputValue("#timeline"))-60)<=1);
      assert.doesNotMatch(await page.locator("body").innerText(),/NaN|undefined|Infinity/);
    }
    await page.setViewportSize({width:375,height:860});
    for(const view of ["simulation","geometry"]){
      await page.click("#"+view);
      assert.ok(await page.evaluate(()=>document.body.scrollWidth<=innerWidth));
    }
    assert.deepEqual(errors,[]);
    console.log("Verified 3 offline models, geometry layers, orbit, video playback, recorded signals and mobile layout.");
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
