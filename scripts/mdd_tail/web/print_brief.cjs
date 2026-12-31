// Local files only. No preexisting browser profile or web navigation.
const {chromium}=require("playwright");
const {readFileSync,writeFileSync,mkdirSync}=require("node:fs");
const path=require("node:path"),{pathToFileURL}=require("node:url");
const assert=require("node:assert/strict");
const root=path.resolve(process.argv[2]||"results/mdd_tail_origin_20261227");
const draft=process.argv.includes("--preview");
const tmp=path.resolve("tmp/pdfs/mdd_tail_origin_20261227");
const final=draft?tmp:path.resolve("output/pdf");
for (const d of [tmp,final]) mkdirSync(d,{recursive:true});
const pdf=path.join(final,"MDD_EC_EO_ECMAD_brief.pdf");
const html=path.join(draft?tmp:root,"brief.html");
const read=k=>readFileSync(path.join(__dirname,k),"utf8");
const part=read("brief_pages.html").replace("{{legacy}}",read("brief_legacy.html"));
const pages=[...part.matchAll(/<article data-title="([^"]+)" data-foot="([^"]+)">([\s\S]*?)<\/article>/gu)];
assert.equal(pages.length,8);
const result=pages.map(([,label,note,body],i)=>{
 const n=String(i+1).padStart(2,"0");
 assert.equal(n,label.slice(0,2));
 const embed=body.replace(/<figure([^>]*?)data-chart="([a-z0-9_]+)"><\/figure>/gu,
   (_,style,stem)=>{
     const data=readFileSync(path.join(root,"figures",stem+".png"));
     assert.equal(data.toString("hex",0,4),"89504e47");
     return '<figure'+style+'><img alt="随文统计图" src="data:image/png;base64,'+data.toString("base64")+'"></figure>';
   });
 return '<section><header><b><i></i>ECMAD</b><div>记录末端质量复核　　/　　MDD_EC　+　MDD_EO</div><span>'+label+'</span></header>'+
        '<article>'+embed+'</article><footer><span>'+note+'</span><strong>'+n+'　/　'+String(pages.length).padStart(2,"0")+'</strong></footer></section>';
}).join("\n");
const doc=read("brief.html").replace("{{pages}}",result);
assert(!doc.includes("{{")&&!doc.includes("data-chart=")&&!/sub-\d{4,}|\/Users\/|\/home\//i.test(doc));
writeFileSync(html,doc,{mode:0o600});
(async()=>{
 const browser=await chromium.launch({executablePath:process.env.ECMAD_CHROME||"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
   headless:true,args:["--disable-background-networking","--disable-component-update","--no-first-run"]});
 try {
  const context=await browser.newContext({locale:"zh-CN",offline:true,viewport:{width:850,height:1150}});
  const page=await context.newPage();
  const url=pathToFileURL(html).href;
  const failed=[];
  await context.route("**/*",r=>r.request().url()===url?r.continue():r.abort());
  page.on("pageerror",e=>failed.push(e.message));
  await page.emulateMedia({media:"print"});
  await page.goto(url);
  await page.evaluate(()=>document.fonts.ready);
  await page.evaluate(()=>Promise.all(Array.from(document.images,img=>img.decode())));
  const check=await page.locator("section").evaluateAll(arr=>arr.map(s=>{
    const head=s.querySelector("header").getBoundingClientRect();
    const footer=s.querySelector("footer").getBoundingClientRect();
    const body=[...s.querySelector("article").children].map(el=>el.getBoundingClientRect());
    const area=s.getBoundingClientRect();
    return {page:s.querySelector("footer strong")?.textContent.substring(0,2),
      room:+(area.bottom-footer.bottom).toFixed(2),top:+(body[0].top-head.bottom).toFixed(2),
      bottom:+(footer.top-body.at(-1).bottom).toFixed(2),minGap:Math.round(Math.min(...body.slice(1).map((r,i)=>r.top-body[i].bottom))),
      tooWide:[...s.querySelectorAll("p,th,td,li,aside,h2,footer")].filter(e=>e.scrollWidth>e.clientWidth+1).length};
  }));
  console.log(JSON.stringify(check));
  assert(!failed.length && check.every(c=>c.room>=25 && c.minGap>=8 && c.bottom>=10 && c.top>=10 && !c.tooWide));
  await page.pdf({path:pdf,printBackground:true,preferCSSPageSize:true,tagged:true,outline:true});
 } finally{await browser.close();}
})().catch(e=>{console.error(e.message);process.exitCode=1});
