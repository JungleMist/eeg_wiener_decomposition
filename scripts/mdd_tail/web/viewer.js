"use strict";
(() => {
const $ = id => document.getElementById(id);
const all = id => document.querySelectorAll(id);
const status = label => { $("feedback").textContent=label; $("feedback").hidden=!label; };
if(!window.catalog){ status("未能读取 catalog.js，请保留离线目录中的全部文件。");return; }
const {rows,channels,start}=window.catalog;
const lines=window.eventLines,markers=window.peakMarkers;
if(!Array.isArray(lines)||!Array.isArray(markers)||markers.length!==rows.length||
    new Set(lines).size!==rows.length||lines.length!==rows.length){
 status("未能核对事件表，请检查 event_index.js 和 markers.js。");return;
}
const perPage=11,fs=250,cut=2000,begin=1000;
const time = n => (112+n/fs).toFixed(3);
const number = n=>new Intl.NumberFormat("zh-CN",{maximumFractionDigits:1}).format(n);
const desc=y=>y?"MDD":"对照";
const state={pending:null,selected:start,lookup:[],page:0,record:null,lead:0,index:0};
const canvasStyle={ink:"#152f42",blue:"#14549e",teal:"#006c70",ochre:"#954500",rule:"#cbd9e1",muted:"#4a6374"};
function peak(arr,l,r){
 let m=l;
 for(let i=l+1;i<r;i++) if(Math.abs(arr[i])>Math.abs(arr[m]))m=i;
 return m;
}
function stats(arr){
 const end=arr.length;
 const p=peak(arr,begin,cut),q=peak(arr,end-1000,end);
 let first=-1;
 for(let i=begin;i<cut;i++)if(Math.abs(arr[i])>200){first=i;break;}
 return {p,q,first};
}
function pairIndex(i){
 const [a,b,c]=rows[i]||[];
 return rows.findIndex(r=>r[0]===a&&r[1]===b&&r[2]!==c);
}
function results(){
 const s=$("search").value.toLowerCase().trim(),task=$("condition").value,g=$("class").value;
 const crit=$("criterion").value;
 const out=[];
 rows.forEach((r,i)=>{
   if(task&&task!==r[2]||g!==""&&Number(g)!==r[3])return;
   const stem=r[0]+"_"+r[1]+"_task-rest"+r[2]+"_eeg.edf";
   if(s.startsWith("#")?s!=="#"+lines[i]:s&&!stem.toLowerCase().includes(s)&&!(r[0]+"_"+r[1]+"_"+r[2]).includes(s))return;
   const [early,residual]=markers[lines[i]-2];
   const keep={all:true,strong:r[7],weak:!r[7],pos:r[6]>200,neg:r[6]<=200,120:r[4]===120,121:r[4]===121,
               early:Math.abs(early[2])>1000,resid:residual&&Math.abs(residual[2])>200};
   if(keep[crit])out.push(i);
 });
 if($("sort").value==="peak")out.sort((a,b)=>rows[b][6]-rows[a][6]);
 if($("sort").value==="time")out.sort((a,b)=>rows[a][10]-rows[b][10]);
 return out;
}
function list(){
 const box=$("records"),{lookup,page,selected}=state;
 box.replaceChildren();$("count").textContent=lookup.length+" / "+rows.length;
 $("prev").disabled=page<=0;$("next").disabled=(page+1)*perPage>=lookup.length;
 $("page").textContent=lookup.length?(page+1)+" / "+Math.ceil(lookup.length/perPage):"无结果";
 for(const i of lookup.slice(page*perPage,(page+1)*perPage)){
   const r=rows[i],b=document.createElement("button");
   b.type="button"; b.className="record"; b.dataset.id=i;
   const name=document.createElement("span"),sub=document.createElement("small");
   name.textContent=r[0]+" · "+r[1]+" · "+r[2].toUpperCase();
   sub.textContent=desc(r[3])+"  /  "+r[5]+"  ·  "+number(r[6])+" µV";
   b.append(name,sub); b.setAttribute("aria-current",String(i===selected));
   b.addEventListener("click",()=>load(i));
   box.append(b);
 }
 if(!lookup.length)box.textContent="无匹配记录，请修改筛选条件。";
 const current=box.querySelector('[aria-current="true"]');
 if(current&&box.scrollWidth>box.clientWidth)box.scrollLeft=current.offsetLeft-box.offsetLeft-5;
}
function filter(target){
 state.lookup=results();
 if(!state.lookup.includes(target))target=state.lookup[0];
 state.page=Math.max(0,Math.floor(state.lookup.indexOf(target)/perPage));
 list();
 if(target===undefined){
   state.selected=-1;state.record=null;state.pending=null;
   $("label").textContent="无匹配记录";$("context").textContent="";
   $("pair").disabled=true;$("workspace").hidden=true;
   status("清除筛选可恢复完整清单。");
 }else load(target);
}
function load(i){
 const row=rows[i];if(!row)return;
 state.selected=i;state.pending=i;state.record=null;
 document.querySelectorAll(".record").forEach(b=>b.setAttribute("aria-current",String(Number(b.dataset.id)===i)));
 $("context").textContent=desc(row[3])+"  ·  "+(row[2]==="ec"?"闭眼 EC":"睁眼 EO")+"  ·  "+row[4]+" 秒　"+(row[9]?"开发折 "+row[9]:"留出集");
 $("context").textContent+="  ·  事件表 #"+lines[i];
 $("label").textContent=row[0]+" / "+row[1];
 $("pair").disabled=pairIndex(i)<0;
 $("pair").textContent=$("pair").disabled?"无配对记录":"切换至"+(row[2]==="ec"?"睁眼 EO":"闭眼 EC");
 $("workspace").hidden=true;status("正在读取本地信号");
 const s=document.createElement("script");s.src="signals/"+String(i).padStart(4,"0")+".js";
 s.onload=()=>s.remove();
 s.onerror=()=>{s.remove();if(state.pending===i)status("文件无法载入，请检查 signals 子目录，点击记录可重试。");};
 document.head.append(s);
}
function bytes(s){
 const bin=atob(s),x=new Uint8Array(bin.length);
 for(let j=0;j<x.length;j++)x[j]=bin.charCodeAt(j);
 return x.buffer;
}
window.showTrace=d=>{
 if(d.index!==state.pending)return;
 try{
 const row=rows[d.index],n=(d.seconds-112)*fs,arr=new Int16Array(bytes(d.code));
 if(arr.length!==channels.length*n||n<cut||d.seconds!==row[4])throw Error("记录长度不匹配");
 const signal=channels.map((c,j)=>Float64Array.from(arr.subarray(j*n,(j+1)*n),v=>v*d.gain[j]+d.offset[j]));
 const picks=signal.map(stats),first=Math.min(...picks.map(v=>v.first<0?Infinity:v.first));
 const unit=d.template?new Float32Array(bytes(d.template)):null;
 const expected=unit?channels.map((c,j)=>Float64Array.from({length:n},(_,i)=>i>=n-unit.length?unit[i-n+unit.length]*d.coef[j]:0)):null;
 const m=picks[d.peak].p;
 state.record={...d,n,signal,picks,expected};state.pending=null;
 state.lead=d.peak;state.index=m;
 $("lead").value=String(state.lead);$("sample").max=n-1;
 $("onset").textContent=Number.isFinite(first)?time(first)+" s":"未超阈";
 $("peak").textContent=number(Math.abs(signal[d.peak][m]))+" µV";
 $("jump").textContent=time(d.jump)+" s";
 $("step").textContent=unit?(d.seconds-d.lag/500).toFixed(3)+" s":"未达标准";
 $("infile").textContent=d.seconds===121?"灰区为截点后的 1 秒":"文件止于 120 秒";
 const [early,residual]=markers[lines[d.index]-2];
 if(Boolean(residual)!==Boolean(expected))throw Error("拟合条件不符");
 if(residual){
   const [j,k,v]=residual,i=k-112*fs;
   if(Math.abs(signal[j][i]-expected[j][i]-v)>.01)throw Error("残差与事件表不符");
 }
 $("atResidual").disabled=!residual;
 $("overlay").disabled=!expected;
 $("overlay").value=expected?"fit":"raw";
 $("evidence").textContent="实验末窗 [116,120) 秒，全局峰位于 "+channels[d.peak]+"，时刻 "+time(m)+" 秒。"+
  (unit?"按最大斜率附近的局部波形拟合，阶跃前验证段的能量解释率为 "+(100*row[8]).toFixed(2)+"%。":
    "该记录未达到严格的阶跃匹配标准，仅显示实测信号。")+" 时间轴从 0 开始，单个采样间隔 4 毫秒。";
 const info=v=>channels[v[0]]+"，"+(v[1]/fs).toFixed(3)+" 秒，"+number(v[2])+" µV";
 $("evidence").textContent+=" 前 100 秒峰值在 "+info(early)+"。"+(residual?" 扣模板后的实验末窗峰值在 "+info(residual)+"。":"");
 status("");$("workspace").hidden=false;
 table();render();
 }catch(e){status("信号内容校验失败，请重新生成该记录。");state.record=null;$("workspace").hidden=true;}
};
function table(){
 const {signal,picks}=state.record;
 const tbody=$("body");tbody.replaceChildren();
 for(let j=0;j<channels.length;j++){
   const w=picks[j],tr=document.createElement("tr");
   for(const v of [channels[j],w.first<0?"—":time(w.first),time(w.p),signal[j][w.p].toFixed(2),time(w.q),signal[j][w.q].toFixed(2)]){
     const td=document.createElement("td");td.textContent=v;tr.append(td);
   }
   tbody.append(tr);
 }
}
function prepare(id,left,top,bottom){
 const el=$(id),dpr=window.devicePixelRatio||1;
 const w=el.clientWidth,h=el.clientHeight;
 el.width=Math.round(w*dpr);el.height=Math.round(h*dpr);
 const ctx=el.getContext("2d");ctx.scale(dpr,dpr);
 ctx.font="12px Menlo, Consolas, monospace";ctx.textBaseline="middle";
 return {ctx,w,h,x:left,y:top,W:Math.max(1,w-left-13),H:h-top-bottom};
}
function line(ctx,x,y,x2,y2,color,width=1,dash=[]){
 ctx.save();ctx.strokeStyle=color;ctx.lineWidth=width;ctx.setLineDash(dash);
 ctx.beginPath();ctx.moveTo(x,y);ctx.lineTo(x2,y2);ctx.stroke();ctx.restore();
}
function text(ctx,s,x,y,color=canvasStyle.ink,align="right"){
 ctx.fillStyle=color;ctx.textAlign=align;ctx.fillText(s,x,y);
}
function axis(box,lo,hi,heat){
 const {ctx,x,y,W,H}=box,frac=i=>x+(i-lo)*W/(hi-lo);
 const step=hi-lo<200?(W<410?50:20):hi-lo>1800?(W<380?750:W<680?500:250):(W<380?500:250);
 for(let t=Math.ceil(lo/step)*step;t<=hi;t+=step){
   if(t>=hi-1&&hi!==cut&&hi!==2250)continue;
   const xi=frac(t);
   if(!heat)line(ctx,xi,y,xi,y+H,canvasStyle.rule);
   const fmt=step>=250?String(112+t/fs):time(t).slice(0,-1);
   text(ctx,fmt,Math.max(26,Math.min(box.w-22,xi)),y+H+14,canvasStyle.muted,"center");
 }
 if(hi>=cut&&cut>=lo){
   line(ctx,frac(cut)-1,y,frac(cut)-1,y+H,canvasStyle.ink,2);
 }
 const j=state.record.jump;
 if(j>=lo&&j<hi)line(ctx,frac(j),y,frac(j),y+H,canvasStyle.ochre,2,[5,4]);
 if(state.index>=lo&&state.index<hi)line(ctx,frac(state.index),y,frac(state.index),y+H,canvasStyle.blue,1.5);
 text(ctx,"秒",x-17,y+H+14,canvasStyle.muted);
}
function heat(){
 const b=prepare("heat",52,2,24),{ctx,x,y,W,H}=b;
 const d=state.record,row=H/22;
 const colors=["#edf4f7","#c7e0e6","#7bbac7","#f3bf70","#d4683d","#792545"];
 for(let j=0;j<22;j++){
   const top=y+row*j,sig=d.signal[j];
   if(j===state.lead){ctx.fillStyle="#155377";ctx.fillRect(0,top,x-3,row);}
   text(ctx,channels[j],x-9,top+row/2,j===state.lead?"white":canvasStyle.ink);
   for(let k=0;k<W;k++){
     const l=Math.floor(k*d.n/W),h=Math.min(d.n,Math.max(l+1,Math.floor((k+1)*d.n/W)));
     let m=0;for(let i=l;i<h;i++)m=Math.max(m,Math.abs(sig[i]));
     const idx=m>=5000?5:m>=1000?4:m>200?3:m>=50?2:m>=20?1:0;
     ctx.fillStyle=colors[idx];ctx.fillRect(x+k,top,1.1,row-.85);
   }
 }
 const y0=y+state.lead*row;
 ctx.strokeStyle="#155377";ctx.lineWidth=1.3;ctx.strokeRect(x,y0,W-1,row-1);
 if(d.n>cut){ctx.fillStyle="rgba(18,44,50,.11)";ctx.fillRect(x+W*cut/d.n,y,W*(1-cut/d.n),H);}
 axis(b,0,d.n,true);return {...b,lo:0,hi:d.n};
}
const clamp=(n,low,high)=>Math.min(high,Math.max(low,n));
function wave(){
 const b=prepare("wave",68,10,27),{ctx,x,y,W,H}=b,d=state.record,j=state.lead;
 let lo=0,hi=d.n;const choice=$("zoom").value;
 if(choice==="crop"){lo=begin;hi=cut;}
 if(choice==="eof")lo=d.n-1000;
 if(choice==="tight"){lo=clamp(state.index-50,0,d.n-100);hi=lo+100;}
 const obs=d.signal[j],show=$("overlay").value,fit=d.expected&&d.expected[j];
 const a=show==="res"?obs.map((v,i)=>v-fit[i]):obs;
 const scale=Math.max(1,Math.abs(a[peak(a,lo,hi)]),show==="fit"?Math.abs(fit[peak(fit,lo,hi)]):0)*1.07;
 const X=i=>x+W*(i-lo)/(hi-lo),Y=v=>y+H*(1-v/scale)/2;
 if(hi>cut){ctx.fillStyle="#edf0f3";ctx.fillRect(X(Math.max(cut,lo)),y,X(hi)-X(Math.max(cut,lo)),H);}
 for(const l of [-1,-.5,0,.5,1]){
   const v=l*scale;line(ctx,x,Y(v),x+W,Y(v),l?"#dde6ec":"#9aafb8");
   text(ctx,scale<10?v.toFixed(1):String(Math.round(v)),x-8,Y(v),canvasStyle.muted);
 }
 if(scale>250&&scale<4000)for(const t of [-200,200])line(ctx,x,Y(t),x+W,Y(t),"#b35718",1,[3,5]);
 axis(b,lo,hi,false);
 function draw(signal,col,width,dash){
   ctx.beginPath();ctx.strokeStyle=col;ctx.lineWidth=width;ctx.setLineDash(dash);
   for(let i=lo;i<hi;i++){if(i===lo)ctx.moveTo(X(i),Y(signal[i]));else ctx.lineTo(X(i),Y(signal[i]));}
   ctx.stroke();ctx.setLineDash([]);
 }
 draw(a,canvasStyle.teal,1.8,[]);if(show==="fit")draw(fit,canvasStyle.ochre,1.4,[5,4]);
 if(state.index>=lo&&state.index<hi){
   ctx.beginPath();ctx.arc(X(state.index),Y(a[state.index]),3.8,0,2*Math.PI);
   ctx.fillStyle=canvasStyle.blue;ctx.fill();
 }
 $("traceTitle").textContent=channels[j]+" · "+(show==="res"?"拟合残差":show==="fit"?"源 EDF 与拟合响应":"源 EDF")+" (µV)";
 $("reading").textContent=time(state.index)+" s　"+a[state.index].toFixed(2)+" µV"+(show==="fit"?"　拟合 "+(state.index<d.n-2000?"未覆盖":fit[state.index].toFixed(2)):"");
 $("reading").textContent+="　样本 "+(112*fs+state.index);
 return {...b,lo,hi};
}
let hb,wb;
function render(){
 if(!state.record)return;
 const d=state.record;
 $("lead").value=String(state.lead);$("sample").value=state.index;
 $("sample").setAttribute("aria-valuetext",time(state.index)+" 秒，第 "+(112*fs+state.index)+" 点");
 $("sample").title="从 0 起算，第 "+(112*fs+state.index)+" 点";
 $("atFirst").disabled=d.picks[state.lead].first<0;
 all("#body tr").forEach((t,i)=>t.classList.toggle("active",i===state.lead));
 hb=heat();wb=wave();
}
function move(i){
 if(!state.record)return;
 state.index=clamp(i,0,state.record.n-1);
 const mode=$("zoom").value;
 if((mode==="crop"&&(i<begin||i>=cut))||(mode==="eof"&&i<state.record.n-1000))$("zoom").value="all";
 render();
}
function point(e,box,changeLead){
 if(!state.record||!box)return;
 const {x,y,W,H,lo,hi}=box,rect=e.target.getBoundingClientRect();
 const u=e.clientX-rect.left,v=e.clientY-rect.top;
 if(changeLead)state.lead=clamp(Math.floor((v-y)*22/H),0,21);
 if(u>=x)move(clamp(Math.round(lo+(u-x)*(hi-lo)/W),lo,hi-1));else render();
}
channels.forEach((name,i)=>$("lead").add(new Option(name,i)));
$("lead").onchange=e=>{state.lead=Number(e.target.value);render();};
$("sample").oninput=e=>move(Number(e.target.value));
$("overlay").onchange=render;
$("zoom").onchange=()=>{
 const d=state.record;if(!d)return;
 if($("zoom").value==="crop")state.index=clamp(state.index,begin,cut-1);
 if($("zoom").value==="eof")state.index=clamp(state.index,d.n-1000,d.n-1);
 render();
};
$("atFirst").onclick=()=>move(state.record.picks[state.lead].first);
$("atPeak").onclick=()=>move(state.record.picks[state.lead].p);
$("atEof").onclick=()=>move(state.record.picks[state.lead].q);
$("atJump").onclick=()=>move(state.record.jump);
$("atResidual").onclick=()=>{
 const r=markers[lines[state.selected]-2][1];
 if(!r)return;
 state.lead=r[0];$("overlay").value="res";move(r[1]-112*fs);
};
$("heat").onclick=e=>point(e,hb,true);$("wave").onclick=e=>point(e,wb,false);
$("prev").onclick=()=>{state.page--;list();};
$("next").onclick=()=>{state.page++;list();};
$("reset").onclick=()=>{
 ["search","class","condition"].forEach(k=>$(k).value="");
 $("sort").value="id";$("criterion").value="all";filter(start);
};
$("pair").onclick=()=>{
 const k=pairIndex(state.selected);if(k<0)return;
 $("condition").value="";$("criterion").value="all";$("search").value="";filter(k);
};
$("search").oninput=()=>filter(state.selected);
for(const id of ["condition","class","sort","criterion"])$(id).onchange=()=>filter(state.selected);
const resize=new ResizeObserver(()=>{if(state.record)render();});resize.observe($("bandbox"));resize.observe($("tracebox"));
function byLine(){
 const term=location.hash;
 if(/^#\d+$/.test(term)){
  $("search").value=term;$("condition").value="";$("class").value="";$("criterion").value="all";
  filter(lines.indexOf(Number(term.slice(1))));
 }else $("reset").click();
}
window.addEventListener("hashchange",byLine);
byLine();
})();
