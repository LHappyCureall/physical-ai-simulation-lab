// Offline smoke test. Use node tests/graph_replay.cjs [screenshot-prefix].
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const path = require("node:path");
const {pathToFileURL} = require("node:url");

(async () => {
  const browser = await chromium.launch({
    headless:true, channel:process.env.CHROME_CHANNEL, args:["--disable-gpu"]
  });
  try {
    const page = await browser.newPage({viewport:{width:1380,height:1000}});
    const errors = [];
    page.on("pageerror", e=>errors.push(e.message));
    await page.route(/^https?:/, route=>{
      errors.push("External request " + route.request().url());
      return route.abort();
    });
    await page.goto(pathToFileURL(path.resolve("reference/graph/replay.html")).href);
    assert.equal(await page.getAttribute("[data-mode][aria-pressed=true]", "data-mode"), "gnn");
    const labels = await page.locator("#scene option").allTextContents();
    assert.ok(labels.length > 1);
    assert.equal(new Set(labels).size, labels.length);
    const arms = [];
    for (let i=0; i<labels.length; i++) {
      await page.selectOption("#scene", String(i));
      const check = await page.evaluate(async index=>{
        const sample = JSON.parse(document.querySelector("#data").textContent)[index];
        const el = id=>document.getElementById(id);
        const read = id=>el(id).textContent;
        const last = sample.truth.length-1;
        const mistakes = [];
        const seek = t=>{
          el("scrub").value=t;
          el("scrub").dispatchEvent(new Event("input"));
        };
        if (+el("scrub").max !== last || sample.attrs.length !== el("bodyRows").rows.length) mistakes.push("sizes");
        if (el("view").hidden === !!sample.rgb) mistakes.push("view controls");
        if (sample.rgb) {
          for (const view of ["rgb","truth","depth","rgb"]) {
            document.querySelector('[data-view="'+view+'"]').click();
            if (el("truth").hidden !== (view!=="truth")) mistakes.push("graph toggle");
            if (el("camera").hidden !== (view==="truth")) mistakes.push("camera toggle");
            if (el("depthKey").hidden !== (view!=="depth")) mistakes.push("legend toggle");
            if (view==="truth")continue;
            for (const t of [0,Math.floor(last/2),last]) {
              seek(t);
              await el("camera").decode();
              if (!el("camera").naturalWidth || el("camera").src!==sample[view][t]) mistakes.push("camera sync");
            }
          }
        }
        for (const b of document.querySelectorAll("[data-mode]")) {
          const k = b.dataset.mode;
          if (b.hidden !== !(k in sample)) mistakes.push("mode visibility");
          if (b.hidden) continue;
          b.click();
          for (const t of [0,1,Math.floor(last/2),last-1,last]) {
            seek(t);
            if (el("back").disabled !== (t===0) || el("step").disabled !== (t===last)) mistakes.push("bounds");
            let total=0;
            for (const [j,[x,y]] of sample.truth[t].entries()) {
              const [px,py] = sample[k][t][j];
              const error = Math.hypot(px-x,py-y);
              total+=error;
              if (Math.abs(parseFloat(read("error-"+j))-error)>.00501) mistakes.push("per sphere");
              if (sample.valid && (read("valid-"+j)==="Yes")!==!!sample.valid[t][j]) mistakes.push("tracking");
            }
            if (Math.abs(+read("now")-total/sample.attrs.length)>.00501 || read("v-"+k)!==read("now")) {
              mistakes.push(k+" error at "+t);
            }
            if (read("time")!==(t/30).toFixed(2)+" s") mistakes.push("clock");
          }
        }
        const tracks = [sample.events];
        if (sample.valid)tracks.push(sample.valid.map(row=>row.every(Boolean)));
        if (tracks.length!==document.querySelectorAll(".lane").length) mistakes.push("lane count");
        document.querySelectorAll(".lane").forEach((button,i)=>{
          const marks=tracks[i].flatMap((hit,t)=>hit?[t]:[]);
          if (button.disabled !== !marks.length || parseInt(button.querySelector("b").textContent)!==marks.length) {
            mistakes.push("event count");
          }
          if (marks.length) {
            seek(marks.at(-1));
            button.click();
            if (+el("scrub").value!==marks[0]) mistakes.push("wraparound");
            button.click();
            if (+el("scrub").value!==(marks[1]??marks[0])) mistakes.push("next mark");
          }
        });
        return {id:sample.id, camera:!!sample.rgb, mistakes};
      }, i);
      assert.equal(check.id, labels[i]);
      assert.deepEqual(check.mistakes, []);
      if (check.camera) arms.push(i);
    }
    await page.click("#next");
    assert.equal(await page.inputValue("#scene"), "0");
    await page.click("#prev");
    assert.equal(await page.inputValue("#scene"), String(labels.length-1));
    assert.ok(arms.length && arms.length<labels.length, "Expected both Franka and simulated arena examples");
    const scrub = page.locator("#scrub");
    await scrub.fill("0");
    await page.click("#step");
    assert.equal(await scrub.inputValue(), "1");
    await page.click("#back");
    await page.selectOption("#speed","1");
    await page.click("#play");
    await page.waitForFunction(()=>+document.getElementById("scrub").value>0);
    if (await page.isVisible("#play:has-text('Pause')"))await page.click("#play");
    await page.uncheck("#ghost");
    await page.check("#ghost");
    await scrub.fill(await scrub.getAttribute("max"));
    await page.click("#chart",{position:{x:5,y:25}});
    assert.ok(+await scrub.inputValue() < +await scrub.getAttribute("max"));
    for (const i of [labels.length-1,arms[0]]) {
      await page.selectOption("#scene",String(i));
      const arm=arms.includes(i);
      await page.click(arm?'[data-mode="feedback"]':'[data-mode="gnn"]');
      if (arm)await page.locator("#camera").evaluate(img=>img.decode());
      for (const width of [1380,1120,1070,820,650,600,411,375,320]) {
        await page.setViewportSize({width,height:1000});
        assert.ok(await page.evaluate(()=>document.body.scrollWidth<=innerWidth),"Overflow at "+width);
        assert.ok(await page.evaluate(()=>[...document.querySelectorAll("button")].every(
          b=>!b.offsetWidth || (b.scrollWidth<=b.clientWidth+1 && b.offsetHeight<=38)
        )), "Wrapped buttons at "+width);
        assert.doesNotMatch(await page.innerText("body"), /NaN|undefined|Infinity/);
        if (process.argv[2] && [1380,375].includes(width)) {
          const suffix=arm?"graph":"arena";
          await page.screenshot({path:process.argv[2]+suffix+width+".png",fullPage:true,timeout:10000});
        }
      }
    }
    assert.deepEqual(errors,[]);
    console.log("Verified",labels.length,"replays,",arms.length,"camera cases, model switches, event jumps and mobile layout.");
  } finally {
    await browser.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1});
