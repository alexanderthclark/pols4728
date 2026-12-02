const $ = s => document.querySelector(s);
const ns = "http://www.w3.org/2000/svg";
const navy="#234e70", rust="#a54f32", gray="#d7d7d7";
const pretty = n => n.toLocaleString("en-US");
const pp = (v,d=1) => (v>=0?"+":"−")+Math.abs(100*v).toFixed(d)+" pp";
const percent = v => (100*v).toFixed(1)+"%";
const clamp = (x,lo=0,hi=1) => Math.max(lo,Math.min(hi,x));
const ease = t => { const p=clamp(t); return p*p*(3-2*p); };
const mix=(a,b,t)=>a+(b-a)*t;
const path=points=>points.map(([x,y],i)=>(i?"L":"M")+x.toFixed(2)+","+y.toFixed(2)).join(" ");
function append(g,type,attrs={},text) {
  const node=document.createElementNS(ns,type);
  for(const [key,value] of Object.entries(attrs))node.setAttribute(key,value);
  if(text!==undefined)node.textContent=text;
  g.append(node);return node;
}
function label(g,x,y,text,anchor="start",cls=""){return append(g,"text",{x,y,"text-anchor":anchor,class:cls},text);}
function line(g,x1,y1,x2,y2,stroke=gray,width=1,dash){return append(g,"line",{x1,y1,x2,y2,stroke,"stroke-width":width,...(dash?{"stroke-dasharray":dash}:{})});}
function rect(g,x,y,w,h,fill){return append(g,"rect",{x,y,width:Math.max(0,w),height:Math.max(0,h),fill});}
function dot(g,x,y,r,fill){return append(g,"circle",{cx:x,cy:y,r,fill,stroke:"white","stroke-width":1.25});}
const affine=(a,b,c,d)=>x=>c+(x-a)/(b-a)*(d-c);
const opt=fit=>fit.uv/fit.vv;
const L=(fit,t)=>fit.uu-2*t*fit.uv+t*t*fit.vv;
const beats=[
["experiment","The experiment","","The GSS randomly assigned “welfare” or “assistance to the poor”; the outcome records whether respondents said spending was too high.","Who said spending was “too much”?",String.raw`W_i=1:\ \text{welfare},\quad Y_i=1:\ \text{too much}`],
["contrast","The experiment","From an average effect to a CATE.","A conditional average treatment effect (CATE) asks how the wording effect varies with respondents’ characteristics.","The observed wording contrast",String.raw`\tau(x)=E[Y(1)-Y(0)\mid X=x]`],
["residuals","Residualize","Subtract what was predictable.","Predict each answer using trees grown without that respondent, then subtract the prediction and the known treatment probability.","One respondent, before and after centering",String.raw`\widetilde Y_i=Y_i-\hat m_i,\quad\widetilde W_i=W_i-0.5`],
["loss","Measure loss","Score a candidate effect.","The R-loss measures how well a candidate effect predicts the outcome residual from the treatment residual.","The R-loss over all respondents",String.raw`\widehat L_R(\tau)=n^{-1}\sum_i [\widetilde Y_i-\widetilde W_i\tau(X_i)]^2`],
["groups","Measure loss","Different groups, different slopes.","Liberal and conservative respondents minimize their R-loss at different slopes.","Two groups, two R-loss minima",String.raw`\hat t_G=\frac{\sum_{i\in G}\widetilde W_i\widetilde Y_i}{\sum_{i\in G}\widetilde W_i^2}`],
["split","Choose a split","Find a useful split.","The tree scores candidate cuts by how strongly they separate the parent’s gradient labels.","One root, two candidate cuts",""],
["honesty","Choose a split","Separate splitting from estimation.","Within each tree, one group chooses the splits; a disjoint group supplies the observations in the finished leaves.","Inside tree 2’s subsample",""],
["weights","Find neighbors","A leaf defines the neighbors.","Estimation respondents sharing the target’s leaf receive equal weight.","Where tree 2 puts its weight",String.raw`\alpha_{ib}(x)=\frac{\mathbf1\{i\in L_b(x)\}}{|L_b(x)|}`],
["forest","Find neighbors","Average across trees.","Average each respondent’s weight across trees to form the target’s neighborhood.","From one tree to a forest",String.raw`\alpha_i(x)=\frac1B\sum_{b=1}^B\alpha_{ib}(x)`],
["local","Estimate the CATE","Estimate a local slope.","Regress outcome residuals on treatment residuals using forest weights and a local intercept; the slope estimates the CATE.","The local residual regression",String.raw`\hat\tau(x)=\frac{\operatorname{Cov}_{\alpha}(\widetilde W,\widetilde Y)}{\operatorname{Var}_{\alpha}(\widetilde W)}`],
["cate","Estimate the CATE","Move the target.","Hold the year at 2000 and estimate a new neighborhood and slope at each ideology value.","Estimated wording effects in 2000",""],
["uncertainty","Estimate the CATE","Add uncertainty.","Each interval describes uncertainty for one profile’s effect; comparing profiles requires inference for their difference.","Pointwise 95% intervals",""]
];
const sceneNotes=[
  "The GSS randomly assigned respondents to hear “welfare” or “assistance to the poor.” The outcome is one if they said the government spends too much, and zero otherwise.",
  "The difference in response rates estimates the average effect of the wording in this sample. A conditional average treatment effect (CATE) asks how large that difference is for respondents with particular characteristics.",
  "A regression forest predicts an answer from survey year and ideology, pooling both arms. Each respondent’s prediction uses only trees grown without that respondent. The known assignment probability is one half.",
  "A 20-point effect predicts response residuals of +0.10 under “welfare” and −0.10 under “assistance.” The R-loss scores a candidate by its mean squared error over the observed respondents.",
  "Pool years and fit a constant separately to respondents on the liberal and conservative sides of the scale. Their loss minima fall at different slopes. This gives the forest something to look for.",
  "Tree 2 compares candidate cuts. The displayed child slopes explain what each cut separates. The actual search scores a cut by how well it separates the parent’s gradient labels.",
  "Within each tree’s random subsample, one group chooses the splits. A disjoint group fills the leaves after the tree structure is fixed. The roles are redrawn for other trees.",
  "Send a hypothetical moderate respondent from the 2000 survey down tree 2. Every estimation respondent sharing its terminal leaf receives the same weight. The grid adds those weights within each year and ideology.",
  "Across trees, the same target shares leaves with different respondents. The forest averages each respondent’s weights. Smaller leaves give their individual members more weight.",
  "Using all 400 trees, regress residualized response on residualized treatment with a local intercept. The slope estimates how much the wording changes the probability of saying “too much” for this profile.",
  "Keep the year fixed at 2000 and change political views. At each of the seven actual scale values, the forest finds a new neighborhood and fits a new slope.",
  "The intervals quantify uncertainty around each profile’s estimated effect. Comparing two profiles requires inference for their difference. The accompanying simulation lets you compare estimates with a known effect curve."
];
const plot=$("#plot"),walk=$("#walk"),motion=matchMedia("(prefers-reduced-motion: reduce)");
let data;
function armPanel(g,w,h,t,contrast) {
  const x=affine(0,.60,16,w-20),ys=[64,141];
  label(g,16,18,"Share answering “too much”");
  for(let a=0;a<2;a++){
    const v=data.arms[a].rate,cy=ys[a];label(g,16,cy-14,a?"“Welfare”":"“Assistance to the poor”","start",a?"rust":"blue");
    rect(g,x(0),cy,x(.60)-x(0),17,"#f0f3f4");rect(g,x(0),cy,(x(v)-x(0))*(contrast?1:mix(.18,1,ease(t*2.5))),17,a?rust:navy);
    label(g,x(v)+5,cy+15,percent(v),"start",a?"rust":"blue");
  }
  if(contrast){const yy=209;line(g,x(data.arms[0].rate),yy,x(data.arms[1].rate),yy,navy,2);
    for(const a of data.arms)line(g,x(a.rate),yy-6,x(a.rate),yy+6,navy,2);
    label(g,(x(data.arms[0].rate)+x(data.arms[1].rate))/2,yy+27,pp(data.arms[1].rate-data.arms[0].rate),"middle","large");}
  return "Assistance: "+pretty(data.arms[0].n)+" respondents. Welfare: "+pretty(data.arms[1].n)+". Positive effects mean more respondents say spending is too high.";
}
function residualPanel(g,w,h,t){
  const a=data.respondent,p=ease(t*1.7),x=affine(0,1,22,w-30);
  for(const [i,entry] of [[0,["Answer",a.m,a.y]],[1,["Treatment",.5,1]]]){
    const [name,expected,obs]=entry,cy=i?173:71,value=obs-p*expected;
    label(g,22,cy-27,name+" minus "+expected.toFixed(2),"start",i?"rust":"blue");
    line(g,x(0),cy,x(1),cy,gray,4);line(g,x(value),cy,x(1),cy,i?rust:navy,4,"4 4");dot(g,x(value),cy,7,i?rust:navy);
    label(g,x(0),cy+23,"0");label(g,x(1),cy+23,"1","end");
    label(g,clamp(x(value),65,w-65),cy-10,value.toFixed(2),"middle",i?"rust":"blue");
  }
  return "A moderate respondent in 2000 heard “welfare” and answered “too much.” The out-of-bag outcome prediction was "+a.m.toFixed(2)+". The residuals are "+(1-a.m).toFixed(2)+" and 0.50.";
}
function lossPanel(g,w,h,t,groups){
  const x=affine(0,.70,49,w-22), y=groups?affine(0,.045,h-48,39):affine(.155,.205,h-48,39);
  const ticks=groups?[0,.015,.030,.045]:[.16,.17,.18,.19,.20];
  ticks.forEach(a=>{line(g,49,y(a),w-22,y(a),gray,1,"2 4");label(g,43,y(a)+4,a.toFixed(groups?3:2),"end");});
  for(const k of [0,10,20,30,40,50,60,70])label(g,x(k/100),h-25,k,"middle");
  label(g,w/2,h-3,"Candidate wording effect (percentage points)","middle");label(g,49,18,groups?"R-loss above the group minimum":"Mean squared residual");
  const series=groups?[1,2]:[0];
  for(const i of series){
    const s=data.loss[i],best=opt(s),fn=v=>groups?L(s,v)-L(s,best):L(s,v),color=i===2?rust:navy;
    const pts=Array.from({length:71},(_,j)=>[x(j/100),y(fn(j/100))]);
    append(g,"path",{d:path(pts),fill:"none",stroke:color,"stroke-width":2.8,...(i===2?{"stroke-dasharray":"6 4"}:{})});
    const a=groups?best:mix(.20,best,ease(t*1.65));
    dot(g,x(a),y(fn(a)),5.5,color);
    if(groups){label(g,x(a)+(i===1?-8:8),y(fn(a))-55,i===1?"Liberal":"Conservative",i===1?"end":"start",i===1?"blue":"rust");label(g,x(a)+(i===1?-8:8),y(fn(a))-35,percent(best).replace("%"," pp"),i===1?"end":"start",i===1?"blue":"rust");}
    else label(g,x(a)+8,y(fn(a))-12,pp(a),"start","blue");
  }
  return groups?"Solid blue: liberal, scores 1–3. Dashed rust: conservative, scores 5–7. Subtracting each minimum makes the slopes easier to compare. Moderates are omitted from this comparison.":"The dot moves from a 20-point candidate to the sample minimum of "+pp(opt(data.loss[0]))+". The outcome and treatment residuals are measured on the 0–1 scale.";
}
function splitPanel(g,w,h,t){
  const b=data.tree, rows=[["Year ≤ 1998",b.alternative],["Ideology ≤ 3",b.chosen]],x=affine(.20,.45,23,w-25);
  rows.forEach(([name,s],i)=>{
    const yy=74+i*96,k=ease(t*2),color=i?rust:navy;
    label(g,18,yy-32,name+(i?" · chosen":""));label(g,w-16,yy-32,"Gain "+(s.gain*10000).toFixed(2),"end",i?"rust":"blue");line(g,x(.2),yy,x(.45),yy,gray);
    const a=mix(b.parent,s.left,k),z=mix(b.parent,s.right,k);line(g,x(a),yy,x(z),yy,color,3);
    dot(g,x(a),yy,5,color);append(g,"rect",{x:x(z)-4,y:yy-4,width:8,height:8,fill:"white",stroke:color,"stroke-width":2});
    label(g,x(a),yy+24,pp(s.left),"middle");label(g,x(z),yy-12,pp(s.right),"middle");
  });
  label(g,w/2,h-19,"● Left child     □ Right child","middle");
  return "Candidate gain × 10,000: year "+(b.alternative.gain*10000).toFixed(2)+", ideology "+(b.chosen.gain*10000).toFixed(2)+". The higher gradient-label gain favors the ideology split.";
}
function honestyPanel(g,w,h,t){
  const a=data.tree,p=ease(t*1.8),margin=16,span=w-2*margin,mid=margin+span*a.split/(a.est+a.split);
  label(g,margin,47,pretty(a.split+a.est)+" respondents sampled for tree 2","start","blue");
  rect(g,margin,75,span,33,"#e4e9ec");rect(g,margin,75,(mid-margin)*p,33,navy);rect(g,mid,75,(margin+span-mid)*p,33,rust);
  line(g,mid,70,mid,115,"white",3);
  label(g,margin,153,pretty(a.split),"start","large");label(g,margin,181,"Choose splits");
  label(g,mid+8,153,pretty(a.est),"start","large");label(g,mid+8,181,"Fill leaves");
  return "The two groups are disjoint within this tree. Nuisance prediction is a separate step: each respondent’s residual uses an out-of-bag prediction.";
}
function weightPanel(g,w,h,t,many){
  const target=4,neigh=data.neighbors[target-1],indices=many?(t<.45?[1,20]:[20,400]):[1,1],ratio=many?ease(t<.45?t/.45:(t-.45)/.4):0;
  const left=55,top=23,bottom=h-49,right=w-16,dx=(right-left)/7,dy=(bottom-top)/data.years.length;
  for(let j=0;j<data.years.length;j++){
    for(let k=0;k<7;k++){const n=j*7+k,weight=mix(neigh[indices[0]].mass[n],neigh[indices[1]].mass[n],ratio);
      const opacity=weight?Math.min(1,.18+.82*Math.sqrt(weight/.38)):0;
      rect(g,left+k*dx,top+j*dy,dx-1,dy-1,opacity?"rgb("+[35,78,112].map(v=>Math.round(248+(v-248)*opacity)).join(",")+")":"#f1f4f5");}
    if([1986,1990,1996,2000,2006,2010].includes(data.years[j]))label(g,left-5,top+(j+.64)*dy+3,data.years[j],"end");
  }
  const cx=left+(target-.5)*dx,cy=top+(data.years.indexOf(2000)+.5)*dy;
  append(g,"path",{d:"M "+cx+" "+(cy-5)+" l 5 5 -5 5 -5 -5 Z",fill:rust,stroke:"white","stroke-width":1});
  for(let k=1;k<=7;k++)label(g,left+(k-.5)*dx,bottom+18,k,"middle");label(g,(left+right)/2,h-5,"Political views · liberal to conservative","middle");label(g,left,15,"Survey wave");
  return "Rust diamond: target. Darker cells carry more combined weight. "+(many?"The snapshots contain "+pretty(neigh[1].support)+", "+pretty(neigh[20].support)+", and "+pretty(neigh[400].support)+" distinct neighbors in 1, 20, and 400 trees.":"The target leaf has "+pretty(neigh[1].support)+" estimation respondents. Each receives 1/"+neigh[1].support+" of this tree’s weight.");
}
function localPanel(g,w,h,t){
  const n=data.neighbors[3][400],terms=[["Weighted covariance",n.cov.toFixed(4)],["Weighted treatment variance",n.var.toFixed(4)],["Local slope",pp(n.cov/n.var)]];
  terms.forEach(([name,value],i)=>{const narrow=w<400,yy=(narrow?26:45)+i*(narrow?83:76);label(g,16,yy,name);label(g,w-16,yy+(narrow?35:7),value,"end","large");line(g,16,yy+(narrow?54:24),w-16,yy+(narrow?54:24),i===2?navy:gray,i===2?1.5:1);});
  return "Moderate respondent in 2000. The local regression has an intercept, so the covariance and variance center both residuals by their forest-weighted means.";
}
function catePanel(g,w,h,t,ci){
  const x=affine(1,7,49,w-20),y=affine(0,.55,h-51,25);
  for(const tick of [0,.1,.2,.3,.4,.5]){line(g,49,y(tick),w-20,y(tick),gray,1,"2 4");label(g,42,y(tick)+4,Math.round(100*tick),"end");}
  label(g,49,15,"Wording effect (pp)");
  const num=ci?7:Math.max(1,Math.min(7,1+Math.floor(7*t*1.45)));
  for(let j=0;j<7;j++){
    label(g,x(j+1),h-31,j+1,"middle");
    if(j>=num)continue;
    const est=data.predictions[j],v=1.96*data.se[j]*ease(t*2.5);
    if(ci){line(g,x(j+1),y(est-v),x(j+1),y(est+v),navy,1.7);for(const k of [-1,1])line(g,x(j+1)-4,y(est+k*v),x(j+1)+4,y(est+k*v),navy,1.7);}
    dot(g,x(j+1),y(est),5,j===3?rust:navy);
  }
  label(g,(x(1)+x(7))/2,h-6,"Political views · liberal to conservative","middle");
  return ci?"Dots are forest estimates. Whiskers show pointwise 95% intervals from the grf variance estimator. The true effects are unobserved.":"Estimates use all 400 trees. The highlighted moderate profile has an estimated effect of "+pp(data.predictions[3])+".";
}
const draws=[(g,w,h,t)=>armPanel(g,w,h,t,false),(g,w,h,t)=>armPanel(g,w,h,t,true),residualPanel,(g,w,h,t)=>lossPanel(g,w,h,t,false),(g,w,h,t)=>lossPanel(g,w,h,t,true),splitPanel,honestyPanel,(g,w,h,t)=>weightPanel(g,w,h,t,false),(g,w,h,t)=>weightPanel(g,w,h,t,true),localPanel,(g,w,h,t)=>catePanel(g,w,h,t,false),(g,w,h,t)=>catePanel(g,w,h,t,true)];
function caption(i,t){
  const group=data.neighbors[3];
  return [
    "Random assignment · "+pretty(data.arms[0].n+data.arms[1].n)+" respondents.",
    "Welfare minus assistance, averaged over this sample.",
    "Year 2000 · moderate · heard “welfare” · answered “too much”.",
    "Sample minimum: "+pp(opt(data.loss[0]))+".",
    "Liberal: 1–3; conservative: 5–7. Moderates omitted; each minimum set to zero.",
    "Child slopes shown; gradient-label gains multiplied by 10,000.",
    "Disjoint groups within each tree; roles redrawn across trees.",
    "Diamond: moderate, 2000. Darker cells carry more weight.",
    (t<.01?"1 tree":t<.45?"1 to 20 trees":t<.85?"20 to 400 trees":"400 trees")+" · darker cells carry more weight.",
    "Moderate, 2000 · "+pretty(group[400].support)+" weighted neighbors · 400 trees.",
    "Year 2000 · 400 trees · highlighted point: moderate.",
    "Pointwise 95% intervals; true effects are unobserved."
  ][i];
}
function profile(){
  const k=Number($("#profile").value)-1,p=data.predictions[k],se=data.se[k],n=data.neighbors[k][400];
  $("#profile-cate").textContent=pp(p);$("#profile-ci").textContent="Pointwise 95% interval: "+pp(p-1.96*se)+" to "+pp(p+1.96*se)+".";
  $("#profile-audit").textContent=pretty(n.support)+" respondents receive positive weight. Weighted covariance "+n.cov.toFixed(4)+" divided by weighted treatment variance "+n.var.toFixed(4)+" gives a slope of "+p.toFixed(3)+".";
}
const menu=$(".contents");
document.addEventListener("click",e=>{if(!menu.contains(e.target)||e.target.closest(".contents a"))menu.open=false;});
document.addEventListener("keydown",e=>{if(e.key==="Escape"&&menu.open){menu.open=false;menu.querySelector("summary").focus();}});
async function init(){
  const res=await fetch("../gss-fit.json");if(!res.ok)throw Error("Could not load the fitted forest");data=await res.json();
  // Preserve the fuller explanations and numeric audits outside the slide sequence.
  beats.forEach((beat,i)=>{
    const section=document.createElement("section"),title=document.createElement("h3"),text=document.createElement("p"),audit=document.createElement("p");
    title.textContent=beat[2]||beat[1];text.textContent=sceneNotes[i];
    audit.textContent=draws[i](document.createElementNS(ns,"svg"),600,265,1);
    section.append(title,text,audit);$("#scene-notes").append(section);
  });
  let last=-1,raf=0,lastDraw="",height=265;
  const anchors=beats.map((b,i)=>{const a=document.createElement("span");a.id=b[0];a.className="anchor";a.style.top="calc("+i+" * var(--travel))";walk.prepend(a);
    const link=document.createElement("a");link.href="#"+b[0];link.title=b[2]||b[1];link.setAttribute("aria-label",b[2]||b[1]);$("#beat-links").append(link);return a;});
  function paint(){
    raf=0;const head=$(".mast").getBoundingClientRect().height,span=anchors[1].offsetTop-anchors[0].offsetTop;
    const progress=clamp((head-walk.getBoundingClientRect().top+2)/span,0,beats.length-.00001);
    const i=Math.floor(progress),b=beats[i],p=motion.matches?1:clamp((progress-i)*1.6+.04),w=Math.round(clamp(plot.getBoundingClientRect().width,280,640));
    const stamp=Math.round(progress*120)+"/"+p+"/"+w;if(stamp===lastDraw)return;lastDraw=stamp;
    if(i!==last){
      $("#chapter").textContent=b[1];$("#position").textContent=(i+1)+" of "+beats.length;$("#beat-title").textContent=b[2];$("#beat-title").hidden=!b[2];$("#explain").textContent=b[3];$("#fig-title").textContent=b[4];
      const eq=$("#equation");eq.replaceChildren();eq.hidden=!b[5];
      if(b[5]){if(window.katex)window.katex.render(b[5],eq,{displayMode:true,throwOnError:true});else eq.textContent=b[5];}
      Array.from($("#beat-links").children).forEach((a,j)=>j===i?a.setAttribute("aria-current","step"):a.removeAttribute("aria-current"));last=i;
    }
    plot.setAttribute("viewBox","0 0 "+w+" "+height);plot.replaceChildren();
    draws[i](plot,w,height,p);$("#chart-note").textContent=caption(i,p);
    // Float the brief explanation between beats; the quantitative stage stays pinned.
    const beatProgress=progress-i,enter=clamp(beatProgress/.10),leave=clamp((1-beatProgress)/.12);
    const opacity=motion.matches?1:Math.min(i===0?1:.35+.65*enter,i===beats.length-1?1:.35+.65*leave);
    const text=$(".story-text");text.style.opacity=opacity;
    text.style.transform=motion.matches?"none":"translateY("+((1-enter)*10-(1-leave)*10).toFixed(1)+"px)";
    $(".progress").style.width=100*clamp((progress+1)/beats.length)+"%";
  }
  const update=()=>{if(!raf)raf=requestAnimationFrame(paint);};
  $("#profile").addEventListener("change",profile);profile();paint();
  addEventListener("scroll",update,{passive:true});addEventListener("resize",()=>{lastDraw="";update();});motion.addEventListener("change",()=>{lastDraw="";update();});
  const existing=document.getElementById(location.hash.slice(1));if(existing){await document.fonts.ready;existing.scrollIntoView({behavior:"instant"});paint();}
}
init().catch(e=>{$("#chart-note").textContent="The figure could not load. Use the downloadable R script below.";console.error(e);});

