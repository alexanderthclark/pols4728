import {loadExperiment, truth, lossSummary, weightedFit, neighborhood, splitsAtRoot} from "./model.mjs";

const blue="#234e70", rust="#a54f32", ink="#263f4c", muted="#51636b", light="#dce4e6";
const NS="http://www.w3.org/2000/svg";
const $=(s,parent=document)=>parent.querySelector(s);
const steps=[...document.querySelectorAll(".step")];
const mobile=matchMedia("(max-width:740px), (max-height:570px)");
const panels=[], renders=[];
const named=["The experiment","R-learner loss","Root split","Forest weights","Local CATE"];
const titles=["Turnout in 480 precincts","Loss for a candidate effect","Two possible first splits","A neighborhood learned from data","The mailer’s estimated effect"];
const f=(x,d=1)=>Number(x).toFixed(d);
const signed=(x,d=1)=>(x>=0?"+":"−")+f(Math.abs(x),d);
const pct=v=>f(v,0)+"%";
const el=(tag,cls="",text="")=>{const e=document.createElement(tag);if(cls)e.className=cls;e.textContent=text;return e;};
function svg(tag,attrs={},label) {
  const e=document.createElementNS(NS,tag);
  for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);
  if(label!==undefined)e.textContent=label;
  return e;
}
function add(g,tag,attrs,txt){const e=svg(tag,attrs,txt);g.append(e);return e;}
function line(g,x1,y1,x2,y2,color=light,width=1,dash) {
  return add(g,"line",{x1,y1,x2,y2,stroke:color,"stroke-width":width,...(dash?{"stroke-dasharray":dash}:{})});
}
function label(g,x,y,str,options={}) {return add(g,"text",{x,y,...options},str);}
function dot(g,x,y,r,fill,attrs={}){return add(g,"circle",{cx:x,cy:y,r,fill,...attrs});}
function diamond(g,x,y,r=6){return add(g,"path",{d:"M "+x+" "+(y-r)+" l "+r+" "+r+" -"+r+" "+r+" -"+r+" -"+r+" Z",fill:rust,stroke:"white","stroke-width":1.5});}
function pointPath(points) {return points.map(([x,y],i)=>(i?"L":"M")+x.toFixed(2)+","+y.toFixed(2)).join(" ");}
const scale=(a,b,c,d)=>v=>c+(v-a)*(d-c)/(b-a);
function dimensions(p,H=300) {
  const W=Math.round(Math.min(760,Math.max(305,p.node.getBoundingClientRect().width||600)));
  p.plot.setAttribute("viewBox","0 0 "+W+" "+H);
  return {W,H,left:41,right:W-17,top:34,bottom:H-50};
}
function axes(g,d,xt,yt,x,y,xTitle,yTitle,formatX=String,formatY=String) {
  const {left,right,top,bottom,W,H}=d;
  for(const t of yt) {
    line(g,left,y(t),right,y(t),t===0?"#aab8be":light,1,t===0?null:"2 4");
    label(g,left-8,y(t)+4,formatY(t),{"text-anchor":"end"});
  }
  line(g,left,bottom,right,bottom,"#99aab2");
  for(const t of xt) {
    line(g,x(t),bottom,x(t),bottom+4,"#99aab2");
    label(g,x(t),bottom+20,formatX(t),{"text-anchor":"middle"});
  }
  label(g,left,top-15,yTitle);label(g,(left+right)/2,H-4,xTitle,{"text-anchor":"middle"});
}
function choices(container,labels,initial,fn) {
  const bar=el("div","toolbar");bar.setAttribute("role","group");bar.setAttribute("aria-label",labels.join(" or "));
  const items=labels.map((name,i)=>{const b=el("button","",name);b.type="button";b.setAttribute("aria-pressed",String(i===initial));bar.append(b);return b;});
  items.forEach((button,i)=>button.addEventListener("click",()=>{items.forEach((b,j)=>b.setAttribute("aria-pressed",String(j===i)));fn(i);}));
  container.append(bar);
  return items;
}
function legend(container,entries) {
  const l=el("div","legend");
  entries.forEach(([kind,str])=>{const item=el("span");const mark=el("i","mark "+kind);mark.setAttribute("aria-hidden","true");item.append(mark,document.createTextNode(str));l.append(item);});
  container.append(l);return l;
}
function slider(container,id,text,min,max,step,value,cb) {
  const wrap=el("div","slider-line"), lab=el("label","",text),input=el("input"),out=el("output");
  input.type="range";input.min=min;input.max=max;input.step=step;input.value=value;input.id=id;
  lab.htmlFor=id;out.htmlFor=id;input.addEventListener("input",()=>cb(Number(input.value)));
  wrap.append(lab,input,out);container.append(wrap);
  return {input,out,wrap};
}
function makePanel(i) {
  const node=el("figure","panel"),top=el("div","panel-top");node.id="figure-"+steps[i].id;
  top.append(el("span","panel-kicker",named[i]),el("span","panel-count","0"+(i+1)+" / 05"));
  const h=el("h3","",titles[i]);h.id=node.id+"-title";
  const controls=el("div"),plot=svg("svg",{class:"plot",role:"img","aria-labelledby":node.id+"-title "+node.id+"-desc"}),under=el("div"),caption=el("figcaption");
  caption.id=node.id+"-desc";node.append(top,h,controls,plot,under,caption);
  $(".inline-figure",steps[i]).append(node);
  return {node,controls,plot,under,caption};
}
function setupResiduals(exp,p) {
  let residual=false, marks, structure, overlay, oldWidth=-1;
  choices(p.controls,["Observed turnout","Residual turnout"],0,i=>{residual=!!i;draw();});
  const key=legend(p.controls,[["","Control"],["mail","Mailer"]]);
  const draw=()=>{
    const d=dimensions(p),x=scale(30,80,d.left,d.right),y=residual?scale(-10,10,d.bottom,d.top):scale(35,85,d.bottom,d.top);
    if(oldWidth!==d.W){
      p.plot.replaceChildren();structure=add(p.plot,"g");marks=add(p.plot,"g");overlay=add(p.plot,"g");oldWidth=d.W;
      for(const a of exp.rows) {
        const e=a.w?add(marks,"path",{d:"M 0 -3 l 3.1 5.4 h -6.2 Z",fill:rust,opacity:.65}):dot(marks,0,0,2.6,blue,{opacity:.56});
        e.setAttribute("class","data-mark");
      }
    }
    structure.replaceChildren();overlay.replaceChildren();
    axes(structure,d,[30,40,50,60,70,80],residual?[-10,-5,0,5,10]:[40,50,60,70,80],x,y,"Past turnout (%)",residual?"Residual turnout (pp)":"Election turnout (%)");
    exp.rows.forEach((a,i)=>{marks.children[i].style.transform="translate("+x(a.prior)+"px,"+y(residual?a.u:a.y)+"px)";});
    const a=exp.rows[1],cx=x(a.prior),cy=y(residual?a.u:a.y);
    dot(overlay,cx,cy,7.5,"none",{stroke:ink,"stroke-width":1.6});
    line(overlay,cx+5,cy-6,cx+21,cy-21,ink);
    add(overlay,"rect",{x:cx+17,y:cy-39,width:75,height:20,fill:"white",opacity:.96});
    label(overlay,cx+20,cy-24,"Precinct 2",{class:"tag"});
    key.children[0].lastChild.textContent=residual?"Control (−0.5)":"Control";
    key.children[1].lastChild.textContent=residual?"Mailer (+0.5)":"Mailer";
    p.caption.textContent=residual?"Precinct 2 turned out "+f(a.y,1)+"% against an out-of-bag prediction of "+f(a.m,1)+"%. Its outcome residual is "+signed(a.u)+" pp and its treatment residual is +0.5.":"Each mark is one precinct. Precinct 2 received the mailer and recorded "+f(a.y)+"% turnout. The upward trend shows how much past turnout already predicts.";
  };return draw;
}
function setupLoss(exp,p) {
  let group=0, t=6;
  const groups=[exp.rows,exp.rows.filter(d=>d.movers<=30),exp.rows.filter(d=>d.movers>=55)];
  const fits=groups.map(lossSummary);
  choices(p.controls,["All precincts","Movers ≤ 30%","Movers ≥ 55%"],0,i=>{group=i;draw();});
  const handle=slider(p.under,"candidate","Candidate effect",-2,12,.01,t,v=>{t=v;draw();});
  const fit=el("button","plain-button","Find minimum");fit.type="button";handle.wrap.append(fit);
  fit.addEventListener("click",()=>{t=fits[group].optimum;draw();});
  const draw=()=>{
    handle.input.value=t;handle.out.value=signed(t,2)+" pp";
    p.plot.replaceChildren();const d=dimensions(p),x=scale(-2,12,d.left,d.right),y=scale(0,36,d.bottom,d.top);
    axes(p.plot,d,[-2,0,2,4,6,8,10,12],[0,10,20,30],x,y,"Candidate effect (pp)","Mean squared residual (pp²)");
    const fn=fits[group].loss, points=Array.from({length:141},(_,i)=>{const s=-2+i/10;return [x(s),y(fn(s))];});
    add(p.plot,"path",{d:pointPath(points),fill:"none",stroke:blue,"stroke-width":3});
    const best=fits[group].optimum;
    line(p.plot,x(best),y(fn(best)),x(best),d.bottom,"#788c97",1.3,"3 4");
    dot(p.plot,x(best),y(fn(best)),5,"white",{stroke:blue,"stroke-width":2});
    dot(p.plot,x(t),y(fn(t)),6,rust,{stroke:"white","stroke-width":1.5});
    const pos=x(t)>d.right-82?-9:9;
    label(p.plot,x(t)+pos,y(fn(t))-10,f(fn(t),2),{"text-anchor":pos<0?"end":"start",class:"accent",stroke:"white","paint-order":"stroke","stroke-width":4});
    p.caption.textContent=groups[group].length+" precincts. The orange point gives the loss at "+signed(t,2)+" pp. The open circle marks the minimum at "+signed(best,2)+" pp.";
  };return draw;
}
function setupSplits(exp,p) {
  const splits=splitsAtRoot(exp);
  let mode=0;
  choices(p.controls,["Chosen split","Split on past turnout"],0,i=>{mode=i;draw();});
  const draw=()=>{
    const s=splits[mode],name=mode?"Past turnout":"Recent movers",cut=f(s.cut,mode?0:3);
    p.plot.replaceChildren();const d=dimensions(p,288),w=d.W,mid=w*.5,l=w*.25,r=w*.75;
    label(p.plot,mid,26,"Parent slope  "+signed(s.parent)+" pp",{"text-anchor":"middle",class:"tag"});
    label(p.plot,mid,52,name+" ≤ "+cut+"%?",{"text-anchor":"middle"});
    line(p.plot,mid,64,mid,77,blue,1.6);line(p.plot,l,77,r,77,blue,1.6);
    for(const [i,c] of [l,r].entries()){
      const left=i===0,groupSize=left?s.nLeft:s.nRight,val=left?s.left:s.right;
      line(p.plot,c,77,c,97,blue,1.6);dot(p.plot,c,99,3.2,blue);
      label(p.plot,c,123,left?"Yes":"No",{"text-anchor":"middle",class:"tag"});
      label(p.plot,c,156,signed(val,2)+" pp",{"text-anchor":"middle",class:"num"});
      label(p.plot,c,179,groupSize+" precincts",{"text-anchor":"middle"});
    }
    const x=scale(0,10,33,w-29),yy=239;
    line(p.plot,x(0),yy,x(10),yy,light,2);
    for(const t of [0,2,4,6,8,10]){line(p.plot,x(t),yy-3,x(t),yy+4,"#99aab2");label(p.plot,x(t),yy+21,t,{"text-anchor":"middle"});}
    line(p.plot,x(s.left),yy,x(s.right),yy,rust,3);
    dot(p.plot,x(s.left),yy,5,"white",{stroke:blue,"stroke-width":2});diamond(p.plot,x(s.right),yy,6);
    label(p.plot,mid,284,"Child slopes on a common scale (pp)",{"text-anchor":"middle"});
    p.caption.textContent="Normalized split gain is "+(s.gain<0.001?s.gain.toPrecision(2):f(s.gain,3))+". "+(mode?"Past turnout predicts turnout well, but this cut produces relatively similar estimated effects.":"This tree chose mover share. The two groups have different estimated responses to the mailer.");
  };return draw;
}
function setupWeights(exp,p,shared) {
  let count=1,cache,cacheKey="",plotWidth=-1,points,bands,guide;
  choices(p.controls,["1 tree","20 trees","400 trees"],0,i=>{count=[1,20,400][i];draw();});
  legend(p.controls,[["target","Target precinct"],["","Circle area = forest weight"]]);
  const control=slider(p.under,"target-weights","Recent movers",10,70,1,shared.value,v=>shared.set(v));
  const draw=()=>{
    const share=shared.value;control.input.value=share;control.out.value=pct(share);
    const key=count+"/"+share;if(key!==cacheKey){cache=neighborhood(exp,share,count);cacheKey=key;}
    const {weights,first,support}=cache,d=dimensions(p),x=scale(5,75,d.left,d.right),y=scale(30,80,d.bottom,d.top);
    if(d.W!==plotWidth){
      p.plot.replaceChildren();bands=add(p.plot,"g");const axis=add(p.plot,"g");points=add(p.plot,"g");guide=add(p.plot,"g");
      axes(axis,d,[10,20,30,40,50,60,70],[30,40,50,60,70,80],x,y,"Recent movers (%)","Past turnout (%)");
      for(const a of exp.rows)dot(points,x(a.movers),y(a.prior),2,light);
      plotWidth=d.W;
    }
    bands.replaceChildren();guide.replaceChildren();
    if(count===1){
      const [py,mx]=first.bounds;
      add(bands,"rect",{x:x(mx[0]),y:y(py[1]),width:x(mx[1])-x(mx[0]),height:y(py[0])-y(py[1]),fill:"#e7f0f3",stroke:blue,"stroke-dasharray":"5 4"});
    }
    const max=Math.max(...weights);
    for(const a of exp.rows){
      const w=weights[a.i],e=points.children[a.i];
      e.setAttribute("r",w?7.2*Math.sqrt(w/max):1.65);e.setAttribute("fill",w?blue:"#cdd7db");e.setAttribute("opacity",w?.79:.63);
      e.style.transition="r .26s ease,fill .26s ease";
    }
    diamond(guide,x(share),y(55),7.7);
    p.caption.textContent=count===1?"The outlined leaf contains "+support+" estimation precincts. Each gets weight 1/"+support+". Pale dots show the other precincts.":"Across "+count+" trees, "+support+" precincts receive weight. Within this view, blue circle area is proportional to weight. The target has "+share+"% recent movers and 55% past turnout.";
  };return draw;
}
function setupCate(exp,p,shared) {
  let show=false;
  choices(p.controls,["Forest estimate","Reveal true effect"],0,i=>{show=!!i;draw();});
  const key=legend(p.controls,[["line","Forest estimate"],["dash","True effect"]]);
  const control=slider(p.under,"target-cate","Recent movers",10,70,1,shared.value,v=>shared.set(v));
  const draw=()=>{
    const share=shared.value;control.input.value=share;control.out.value=pct(share);key.lastChild.hidden=!show;key.lastChild.style.display=show?"inline-flex":"none";
    p.plot.replaceChildren();const d=dimensions(p),x=scale(10,70,d.left,d.right),y=scale(0,10,d.bottom,d.top);
    axes(p.plot,d,[10,20,30,40,50,60,70],[0,2,4,6,8,10],x,y,"Recent movers (%)","Turnout effect (pp)");
    if(show){
      const pts=Array.from({length:121},(_,j)=>[x(10+j/2),y(truth(10+j/2))]);
      add(p.plot,"path",{d:pointPath(pts),fill:"none",stroke:rust,"stroke-width":2.4,"stroke-dasharray":"7 5"});
    }
    const pts=exp.predictions.map((v,i)=>[x(i+10),y(v)]);
    add(p.plot,"path",{d:pointPath(pts),fill:"none",stroke:blue,"stroke-width":3,"stroke-linejoin":"round"});
    const est=exp.predictions[share-10];line(p.plot,x(share),y(est),x(share),d.bottom,"#97a9b4",1.3,"3 4");
    dot(p.plot,x(share),y(est),5,blue,{stroke:"white","stroke-width":1.5});
    const pos=share>56?-9:9;
    label(p.plot,x(share)+pos,y(est)-12,signed(est,2)+" pp",{"text-anchor":pos<0?"end":"start",class:"tag",stroke:"white","paint-order":"stroke","stroke-width":4});
    const alpha=neighborhood(exp,share,400).weights,fit=weightedFit(exp.rows,alpha);
    p.caption.textContent="At "+share+"% recent movers, the weighted covariance ("+f(fit.cov,3)+") divided by the weighted treatment variance ("+f(fit.variance,3)+") gives "+signed(est,2)+" pp."+(show?" The simulated CATE here is "+signed(truth(share),2)+" pp.":"");
  };return draw;
}
const menu=$(".contents");
document.addEventListener("click",e=>{if(!menu.contains(e.target)||e.target.closest(".contents a"))menu.open=false;});
document.addEventListener("keydown",e=>{if(e.key==="Escape"&&menu.open){menu.open=false;$("summary",menu).focus();}});
$("#copy").addEventListener("click",async e=>{
  const b=e.currentTarget;
  try{await navigator.clipboard.writeText($("#sample-code").textContent);b.textContent="Copied";}
  catch{const range=document.createRange();range.selectNodeContents($("#sample-code"));const selection=getSelection();selection.removeAllRanges();selection.addRange(range);b.textContent="Code selected";}
  setTimeout(()=>b.textContent="Copy example",1600);
});
async function start(){
  for(const span of document.querySelectorAll(".math")) {
    if(window.katex)window.katex.render(span.textContent,span,{throwOnError:true,displayMode:span.parentElement.classList.contains("formula"),output:"htmlAndMathml"});
  }
  const response=await fetch("fit.json");if(!response.ok)throw Error("Forest data unavailable");
  const exp=loadExperiment(await response.json()),dock=$("#dock");
  const shared={value:40,set(v){this.value=v;renders[3]();renders[4]();}};
  for(let i=0;i<5;i++)panels.push(makePanel(i));
  const setups=[setupResiduals,setupLoss,setupSplits,setupWeights,setupCate];
  setups.forEach((setup,i)=>renders.push(setup(exp,panels[i],shared)));
  let active=-1, frame=0, lastWidth=-1;
  function sync(force=false){
    const threshold=window.innerHeight*.47+30;
    let idx=0;for(let i=1;i<steps.length;i++)if(steps[i].getBoundingClientRect().top<=threshold)idx=i;
    const changed=idx!==active;
    if(mobile.matches){
      if(force||lastWidth!==innerWidth)panels.forEach((p,i)=>{$(".inline-figure",steps[i]).append(p.node);renders[i]();});
    }else if(changed||force||lastWidth!==innerWidth){
      const p=panels[idx];dock.replaceChildren(p.node);renders[idx]();
      if(changed){p.node.classList.remove("arrive");void p.node.offsetWidth;p.node.classList.add("arrive");}
    }
    active=idx;lastWidth=innerWidth;
    const range=document.documentElement.scrollHeight-innerHeight;
    $(".progress").style.width=(range?100*scrollY/range:0)+"%";
    for(const a of menu.querySelectorAll("a")) {
      if(a.hash==="#"+steps[active].id&&scrollY>steps[0].offsetTop-innerHeight/2&&$("#code").getBoundingClientRect().top>threshold)a.setAttribute("aria-current","step");
      else a.removeAttribute("aria-current");
    }
    frame=0;
  }
  sync(true);window.addEventListener("scroll",()=>{if(!frame)frame=requestAnimationFrame(()=>sync());},{passive:true});
  window.addEventListener("resize",()=>sync(true));mobile.addEventListener("change",()=>sync(true));
  if(location.hash){const target=document.getElementById(location.hash.slice(1));if(target){await document.fonts.ready;target.scrollIntoView({behavior:"instant"});sync(true);}}
}
start().catch(err=>{console.error(err);const n=el("p","fallback","The interactive figures could not load. Reload the page or use the R script and data below.");$(".story").before(n);});
