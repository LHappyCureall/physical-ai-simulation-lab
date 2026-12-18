// Optional offline audit. Use node tests/unified_replay.cjs [screenshot-prefix].
const {chromium}=require("playwright");
const assert=require("node:assert/strict");
const path=require("node:path");
const {pathToFileURL}=require("node:url");

(async()=>{
  const browser=await chromium.launch({
    headless:true,channel:process.env.CHROME_CHANNEL,args:["--disable-gpu"]
  });
  try {
    const page=await browser.newPage({viewport:{width:1380,height:1000}});
    const errors=[];
    page.on("pageerror",e=>errors.push(e.message));
    await page.route(/^https?:/, route=>{
      errors.push("External request "+route.request().url());
      return route.abort();
    });
    await page.goto(pathToFileURL(path.resolve("reference/unified/replay.html")).href);
    assert.equal(await page.getAttribute("[data-mode][aria-pressed=true]","data-mode"),"optical");
    const labels=await page.locator("#scene option").allTextContents();
    assert.match(await page.title(),/Markerless RGB-D/);
    assert.match(await page.getAttribute("header a","href"),/docs\/UNIFIED\.md$/);
    assert.deepEqual(labels,["test","long"].flatMap(split=>Array.from({length:8},
      (_,i)=>"rgbd-"+split+"-"+String(i).padStart(3,"0"))));
    const scans=new Set();
    for(let i=0;i<labels.length;i++){
      await page.selectOption("#scene",String(i));
      const check=await page.evaluate(index=>{
        const el=id=>document.getElementById(id);
        const {cases,fps,cell,updateHz}=JSON.parse(el("data").textContent);
        const sample=cases[index],last=sample.truth.length-1;
        const failures=[];
        if(fps!==10 || updateHz!==5 || last!==(sample.name.includes("long")?240:120))failures.push("duration");
        if(!sample.optical || !sample.updates || sample.cells.length!==3)failures.push("RGB-D data");
        const key=([x,y])=>x+","+y;
        for(const [n,label] of ["Yellow target","Red","Green"].entries()){
          const xy=sample.cells[n],xs=xy.map(v=>v[0]),ys=xy.map(v=>v[1]);
          const expected=xy.map(([x,y])=>key([
            Math.round((x-Math.min(...xs))/cell),Math.round((Math.max(...ys)-y)/cell)
          ])).sort().join(" ");
          const button=document.querySelector('[data-focus="'+n+'"]');
          for(const target of [button,el("scores").rows[n].cells[0]]){
            if(target.textContent!==label)failures.push("shape label");
            const icon=target.querySelector("svg.glyph");
            const squares=[...icon.querySelectorAll("rect")].map(rect=>
              [rect.x.baseVal.value,rect.y.baseVal.value]);
            if(squares.map(key).sort().join(" ")!==expected)failures.push("stale scan icon");
            const box=icon.viewBox.baseVal;
            if(squares.some(([x,y])=>x<box.x||y<box.y||x+1>box.x+box.width||y+1>box.y+box.height)){
              failures.push("clipped scan icon");
            }
          }
          // Each top quad must still match the active scan after switching groups.
          const tops=shapes[n].filter(face=>face.normal[2]===1);
          if(tops.length!==xy.length || tops.some(({center})=>
            !xy.some(([x,y])=>Math.hypot(center[0]-x,center[1]-y)<1e-8))){
            failures.push("stale replay geometry");
          }
        }
        function seek(t){
          el("scrub").value=t;
          el("scrub").dispatchEvent(new Event("input"));
        }
        function compare(id,ref){
          const val=parseFloat(el(id).textContent);
          if(!Number.isFinite(val) || Math.abs(val-ref)>.00501)failures.push(id+" "+val+" expected "+ref);
        }
        if(+el("scrub").max!==last || el("scores").rows.length!==3)failures.push("sizes");
        if(el("opticalKey").hidden===!!sample.optical)failures.push("legend visibility");
        for(const id of ["posChart","rotChart"]){
          if(el(id).querySelectorAll("polyline").length!==(sample.optical?3:2))failures.push("curve count");
        }
        for(const b of document.querySelectorAll("[data-mode]")){
          const k=b.dataset.mode;
          if(b.hidden!==(k in sample?false:true))failures.push("mode visibility");
          if(b.hidden)continue;
          b.click();
          if(b.getAttribute("aria-pressed")!=="true")failures.push("mode selection");
          for(const focus of document.querySelectorAll("[data-focus]")){
            focus.click();
            const j=+focus.dataset.focus;
            for(const t of [0,1,2,3,9,10,11,last-2,last-1,last]){
              seek(t);
              if(el("back").disabled!==(t===0)||el("step").disabled!==(t===last))failures.push("controls");
              const values=sample.truth[t].map((p,n)=>{
                const q=sample[k][t][n];
                const d=Math.hypot(...q.slice(0,3).map((x,u)=>x-p[u]))*1000;
                // Independent geodesic check using the shorter quaternion chord.
                const r=q.slice(3),s=p.slice(3);
                const chord=sign=>Math.hypot(...r.map((v,u)=>v-sign*s[u]));
                const angle=4*Math.atan2(Math.min(chord(1),chord(-1)),Math.max(chord(1),chord(-1)))*180/Math.PI;
                compare("d"+n,d);compare("a"+n,angle);
                return [d,angle];
              });
              const metric=u=>j<0?values.reduce((a,row)=>a+row[u],0)/3:values[j][u];
              compare("position",metric(0));compare("angle",metric(1));
              if(el("time").textContent!==(t/fps).toFixed(2)+" s")failures.push("clock");
            }
          }
          const lanes=[sample.events];
          const scheduled=sample.events.map((_,j)=>j>0 && j<last && j%2===0);
          if(scheduled.filter(Boolean).length!==last/2-1 ||
             sample.updates.some((hit,t)=>hit && !scheduled[t]))failures.push("5 Hz schedule");
          if(k!=="forecast" && !el("explain").textContent.includes("5 Hz"))failures.push("cadence label");
          if(k==="reset")lanes.push(scheduled);
          if(k==="optical"){
            lanes.push(sample.updates);
            const skipped=scheduled.map((due,t)=>due && !sample.updates[t]);
            if(skipped.some(Boolean))lanes.push(skipped);
            if(el("events").textContent.includes("Skipped")!==skipped.some(Boolean))failures.push("missed update");
          }
          const buttons=document.querySelectorAll(".lane");
          if(buttons.length!==lanes.length)failures.push("lane count");
          buttons.forEach((button,n)=>{
            const marks=lanes[n].flatMap((hit,t)=>hit?[t]:[]);
            if(button.disabled!==!marks.length || parseInt(button.querySelector("b").textContent)!==marks.length){
              failures.push("mark count");
            }
            if(marks.length){
              seek(marks.at(-1));button.click();
              if(+el("scrub").value!==marks[0])failures.push("event wrap");
              button.click();
              if(+el("scrub").value!==(marks[1]??marks[0]))failures.push("next event");
            }
          });
        }
        return {id:sample.name,failures,scan:JSON.stringify(sample.cells)};
      },i);
      assert.equal(check.id,labels[i]);
      assert.deepEqual(check.failures,[]);
      scans.add(check.scan);
    }
    assert.equal(scans.size,2);
    await page.click("#next");
    assert.equal(await page.inputValue("#scene"),"0");
    await page.click("#prev");
    assert.equal(await page.inputValue("#scene"),String(labels.length-1));
    await page.click('[data-focus="-1"]');
    await page.click('[data-mode="forecast"]');
    const scrub=page.locator("#scrub");
    await scrub.fill("0");await page.click("#step");
    assert.equal(await scrub.inputValue(),"1");
    await page.click("#back");
    await page.selectOption("#speed","1");
    await page.click("#play");
    await page.waitForFunction(()=>+document.getElementById("scrub").value>=2);
    await page.click("#play");
    await page.uncheck("#trails");
    await page.check("#trails");
    for(const id of ["#posChart","#rotChart"]){
      await scrub.fill(await scrub.getAttribute("max"));
      await page.click(id,{position:{x:5,y:25}});
      assert.ok(+await scrub.inputValue()<+await scrub.getAttribute("max"));
    }
    await scrub.fill("10");
    const capture=()=>page.evaluate(()=>Array.from(document.querySelectorAll("canvas"),c=>c.toDataURL()));
    const before=await capture();
    const b=await page.locator("#truth").boundingBox();
    await page.mouse.move(b.x+50,b.y+100);await page.mouse.down();
    await page.mouse.move(b.x+155,b.y+125,{steps:3});await page.mouse.up();
    const after=await capture();
    for(let i=0;i<2;i++)assert.notEqual(before[i],after[i],"Orbit failed for canvas "+i);
    await page.click("#top");await page.click("#home");
    assert.deepEqual(await capture(),before);
    await page.selectOption("#scene","0");
    await page.click('[data-mode="optical"]');
    await scrub.fill("12");
    for(const width of [1380,1100,990,780,650,600,411,375,320]){
      await page.setViewportSize({width,height:1000});
      assert.ok(await page.evaluate(()=>document.body.scrollWidth<=innerWidth),"Overflow at "+width);
      assert.ok(await page.evaluate(()=>[...document.querySelectorAll("button")].every(
        b=>!b.offsetWidth || (b.scrollWidth<=b.clientWidth+1 && b.offsetHeight<=38)
      )),"Wrapped button at "+width);
      assert.doesNotMatch(await page.innerText("body"),/NaN|undefined|Infinity/);
      if(process.argv[2] && [1380,375].includes(width)){
        await page.screenshot({path:process.argv[2]+"unified"+width+".png",fullPage:true,timeout:10000});
      }
    }
    assert.deepEqual(errors,[]);
    console.log("Verified",labels.length,"markerless RGB-D replays, scan geometry, 5 Hz updates, orbit, metrics and mobile layout.");
  } finally {
    await browser.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1});
