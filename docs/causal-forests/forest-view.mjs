// Forest prediction is built from observation weights, not averaged tree CATEs.
const NS="http://www.w3.org/2000/svg";
const BLUE="#234e70", RUST="#a54f32", INK="#242424", MUTED="#606060", RULE="#d6d6d6";
const clamp=(x,a=0,b=1)=>Math.max(a,Math.min(b,x));
const ease=x=>{x=clamp(x);return x*x*(3-2*x);};
const mix=(a,b,t)=>a+(b-a)*t;
const num=(x,d=3)=>Number(x).toFixed(d);
function el(g,tag,attrs={},text){const n=document.createElementNS(NS,tag);for(const[k,v]of Object.entries(attrs))n.setAttribute(k,v);if(text!==undefined)n.textContent=text;g.append(n);return n;}
function label(g,x,y,text,anchor="start",color=INK,size=14){return el(g,"text",{x,y,"text-anchor":anchor,style:`fill:${color};font-size:${size}px`},text);}
function line(g,x1,y1,x2,y2,color=RULE,width=1,dash){return el(g,"line",{x1,y1,x2,y2,stroke:color,"stroke-width":width,...(dash?{"stroke-dasharray":dash}:{})});}
function box(g,x,y,w,h,fill="none",stroke="none",opacity=1){return el(g,"rect",{x,y,width:Math.max(0,w),height:Math.max(0,h),fill,stroke,opacity});}
function diamond(g,x,y,r=5){return el(g,"path",{d:`M${x},${y-r}l${r},${r} -${r},${r} -${r},-${r}Z`,fill:RUST,stroke:"white","stroke-width":1.5});}
function mapsize(w,h){return Math.max(100,Math.min(w-65,h-80));}
function axes(g,x,y,s,{labels=true,ticks=true}={}){
  box(g,x,y,s,s,"none",MUTED);
  if(ticks){for(const v of[0,.5,1]){label(g,x+s*v,y+s+19,v,"middle",MUTED,13);label(g,x-7,y+s*(1-v)+4,v,"end",MUTED,13);}}
  if(labels){label(g,x+s/2,y+s+42,"Voter ideology","middle",MUTED);label(g,x,y-12,"Canvasser ideology","start",MUTED);}
}
function nodesOf(tree){return Array.isArray(tree.nodes)?tree.nodes:Object.values(tree.nodes);}
function targetLeaf(tree){const path=tree.path||[];const id=path[path.length-1];return nodesOf(tree).find(n=>n.id===id)||nodesOf(tree).find(n=>(tree.leafIds||[]).includes(n.id));}
function rectPixel(r,x,y,s){return[x+s*r[0],y+s*(1-r[3]),s*(r[1]-r[0]),s*(r[3]-r[2])];}
function weightCount(weights){return weights.reduce((n,v)=>n+(v>0),0);}
function observationMark(g,x,y,treated,color,r,opacity){
  const attrs={stroke:color,"stroke-width":1.35,opacity,fill:"none"};
  if(treated)return el(g,"path",{d:`M${x-r},${y-r}L${x+r},${y+r}M${x-r},${y+r}L${x+r},${y-r}`,...attrs});
  return el(g,"circle",{cx:x,cy:y,r,...attrs});
}
function mapTree(g,x,y,s,tree,data,reveal=1){
  const nodes=nodesOf(tree),leaf=targetLeaf(tree),root=nodes.find(n=>n.id===(tree.root??nodes[0]?.id));
  // Sample roles belong to a tree, whereas treatment assignment belongs to an
  // observation. The first tree's point.role cannot describe later trees.
  const splitIds=new Set(root?.splitIds||[]),estimationIds=new Set(root?.estimationIds||[]);
  box(g,x,y,s,s,"#fafafa");
  for(const n of nodesOf(tree)){
    if(!n.rect)continue;
    const isLeaf=n.left===null||n.left===undefined||n.left<0;
    if(isLeaf)box(g,...rectPixel(n.rect,x,y,s),"none",RULE);
  }
  if(leaf?.rect)box(g,...rectPixel(leaf.rect,x,y,s),BLUE,"none",.08+.12*reveal);
  for(const p of data.points){const wt=tree.weights[p.id]||0;const selected=wt>0;
    const color=estimationIds.has(p.id)?RUST:splitIds.has(p.id)?BLUE:"#a9afb1";
    observationMark(g,x+s*p.x1,y+s*(1-p.x2),p.w===1,color,selected?2.7:2,selected?.25+.75*reveal:.35);
  }
  if(leaf?.rect)box(g,...rectPixel(leaf.rect,x,y,s),"none",BLUE,reveal);
}
function treeScene(svg,w,h,p,data){
  const trees=data.trees.slice(0,3),narrow=w<700;
  if(narrow){
    const index=Math.min(2,Math.floor(p*3)),tree=trees[index],s=mapsize(w,h-20),x=(w-s)/2+12,y=37;
    label(svg,w/2,17,`Tree ${tree.index+1} · ${index+1} of 3`,"middle",BLUE);
    mapTree(svg,x,y,s,tree,data,ease(clamp(p*3-index)*2));axes(svg,x,y,s);
    label(svg,w/2,Math.min(h-3,y+s+66),`${weightCount(tree.weights)} neighbors · equal leaf weights`,"middle",MUTED,13);
  }else{
    const gap=50,slot=(w-40-2*gap)/3,s=Math.min(slot-25,h-100),start=(w-(3*s+2*gap))/2,y=48;
    trees.forEach((tree,i)=>{const x=start+i*(s+gap),reveal=ease(p*3-i);label(svg,x+s/2,21,`Tree ${tree.index+1}`,"middle",BLUE,16);mapTree(svg,x,y,s,tree,data,reveal);axes(svg,x,y,s,{labels:false});label(svg,x+s/2,y+s+46,`${weightCount(tree.weights)} neighbors`,"middle",MUTED);});
  }
  return `Each tree uses ${Math.round(data.meta.n*data.meta.sampleFraction).toLocaleString("en-US")} of ${data.meta.n.toLocaleString("en-US")} observations; sample roles change by tree. Unlike ordinary bootstrap bagging, its subsample contains no duplicate rows.`;
}
function heatmap(g,x,y,s,grid,size,max){
  const cell=s/size;
  for(let iy=0;iy<size;iy++)for(let ix=0;ix<size;ix++){
    const v=grid[ix+size*iy]||0,alpha=v>0?.08+.82*Math.sqrt(clamp(v/max)):0;
    box(g,x+ix*cell,y+(size-1-iy)*cell,cell+.15,cell+.15,"#f5f5f5");
    if(v>0)box(g,x+ix*cell,y+(size-1-iy)*cell,cell+.15,cell+.15,BLUE,"none",alpha);
  }
  axes(g,x,y,s);
}
function exampleRows(data){
  const trees=data.trees.slice(0,3),seen=new Set(),selected=[];
  const pool=data.points.slice().sort((a,b)=>a.id-b.id);
  for(const p of pool){const pattern=trees.map(t=>t.weights[p.id]>0?1:0).join("");if(!seen.has(pattern)){seen.add(pattern);selected.push(p);}}
  for(const p of pool){if(selected.length>=5)break;if(!selected.some(a=>a.id===p.id)&&trees.some(t=>t.weights[p.id]>0))selected.push(p);}
  return selected.sort((a,b)=>a.id-b.id).slice(0,5);
}
function weightTable(g,x,y,width,height,data,p){
  const narrow=width<500,rows=exampleRows(data),labels=narrow?["Obs.","T1","T2","T3","Mean"]:["Observation","Tree 1","Tree 2","Tree 3","Mean"];
  const left=narrow?33:74,cell=(width-left)/4;
  const centers=[x+left/2,...[0,1,2,3].map(k=>x+left+(k+.5)*cell)];
  label(g,x,y-13,"First three displayed trees","start",MUTED,14);
  labels.forEach((t,k)=>label(g,centers[k],y+12,t,"middle",k===4?RUST:MUTED,narrow?13:14));
  line(g,x,y+24,x+width,y+24,MUTED);
  const rowHeight=Math.min(43,(height-65)/rows.length);
  rows.forEach((point,i)=>{
    const yy=y+49+i*rowHeight,values=data.trees.slice(0,3).map(t=>t.weights[point.id]||0),mean=values.reduce((a,b)=>a+b,0)/3;
    label(g,centers[0],yy,String(point.id+1),"middle",MUTED,13);
    values.forEach((v,j)=>label(g,centers[j+1],yy,v===0?"0":num(v,4),"middle",v>0?BLUE:MUTED,14));
    // The correct three-tree average is revealed; no intermediate number is presented as an estimate.
    const a=ease(p*2-i*.08);
    const out=label(g,centers[4],yy,mean===0?"0":num(mean,4),"middle",RUST,14);out.setAttribute("opacity",.15+.85*a);
    if(i<rows.length-1)line(g,x,yy+12,x+width,yy+12,"#e9e9e9");
  });
  label(g,x,y+44+rows.length*rowHeight,"Mean = (T1 + T2 + T3) / 3","start",MUTED,narrow?13:14);
}
function combinedStage(data,p){
  const stages=data.weightStages,scaled=clamp(p)*3,k=Math.min(2,Math.floor(scaled)),t=ease(scaled-k),a=stages[k],b=stages[k+1];
  return {grid:a.grid.map((v,i)=>mix(v,b.grid[i],t)),size:a.gridSize||20,label:p>=1?`${b.trees} trees`:`${a.trees} to ${b.trees} trees`};
}
function combineScene(svg,w,h,p,data){
  const narrow=w<700;
  if(narrow&&p<.45){weightTable(svg,7,30,w-14,h-40,data,p/.45);return "For each observation, average its weights across trees. Five observations are shown; all weights enter the fit.";}
  const q=narrow?clamp((p-.45)/.55):p,stage=combinedStage(data,q),max=Math.max(...data.weightStages.flatMap(a=>a.grid));
  if(narrow){const s=mapsize(w,h-20),x=(w-s)/2+12,y=39;label(svg,w/2,16,stage.label,"middle",BLUE,16);heatmap(svg,x,y,s,stage.grid,stage.size,max);}
  else{
    const tableW=w*.48;weightTable(svg,15,53,tableW,h-65,data,p);
    const s=Math.min(w*.39,h-100),x=w-s-28,y=46;label(svg,x+s/2,18,stage.label,"middle",BLUE,16);heatmap(svg,x,y,s,stage.grid,stage.size,max);
    label(svg,15,h-9,`The same averaging uses all ${data.meta.numTrees} trees and ${data.meta.n.toLocaleString("en-US")} observations.`,"start",MUTED);
  }
  return "Darker cells carry more combined observation weight. Shading uses a fixed scale throughout the animation.";
}
function estimateScene(svg,w,h,p,data){
  const stage=data.weightStages[data.weightStages.length-1],narrow=w<700;
  const signed=value=>(value>=0?"+":"−")+num(Math.abs(value));
  const labels=["Weighted treated mean","Weighted control mean","CATE: treated − control"];
  const values=[num(stage.treatedMean),num(stage.controlMean),signed(stage.prediction)+" points"];
  const details=[
    `${num(stage.treatedMean*stage.treatedWeight,4)} / ${num(stage.treatedWeight,4)}`,
    `${num(stage.controlMean*stage.controlWeight,4)} / ${num(stage.controlWeight,4)}`,
    `${num(stage.treatedMean)} − ${num(stage.controlMean)}`
  ];
  const x=narrow?15:w*.15,right=narrow?w-15:w*.85;
  const top=narrow?21:45,row=narrow?Math.min(92,(h-35)/3):Math.min(100,(h-55)/3);
  for(let i=0;i<3;i++){
    const reveal=ease(p*3-i),g=el(svg,"g",{opacity:.15+.85*reveal}),yy=top+i*row;
    label(g,x,yy,labels[i],"start",i===2?BLUE:MUTED,narrow?14:16);
    label(g,right,yy+(narrow?30:8),values[i],"end",i===2?RUST:BLUE,narrow?26:34);
    label(g,x,yy+(narrow?54:33),details[i],"start",MUTED,narrow?13:15);
    line(g,x,yy+(narrow?66:48),right,yy+(narrow?66:48),i===2?BLUE:RULE,i===2?1.5:1);
  }
  return "First average weights across trees. Within each treatment group, divide its weighted outcome sum by its total weight; then subtract the two means.";
}
function arrow(g,x1,y1,x2,y2,progress,color=BLUE){
  const t=clamp(progress),xx=mix(x1,x2,t),yy=mix(y1,y2,t);
  line(g,x1,y1,xx,yy,color,1.5);
  if(t>.02){
    const angle=Math.atan2(y2-y1,x2-x1),back=7;
    line(g,xx,yy,xx-back*Math.cos(angle-.5),yy-back*Math.sin(angle-.5),color,1.5);
    line(g,xx,yy,xx-back*Math.cos(angle+.5),yy-back*Math.sin(angle+.5),color,1.5);
  }
}
function adjustmentScene(svg,w,h,p){
  const narrow=w<700,t=ease(clamp(p/.5)),flow=ease(clamp((p-.35)/.65));
  const left=narrow?16:w*.1,right=narrow?w-16:w*.9;
  const rawX=narrow?left+15:w*.27,finalX=narrow?left+43:w*.32;
  const predictionX=narrow?w*.48:w*.58;
  const row1=narrow?49:h*.18,row2=narrow?122:h*.42;
  const formulaSize=narrow?26:32,small=narrow?12.5:14;
  label(svg,left,narrow?16:22,"Inputs before growing the trees","start",MUTED,narrow?14:16);
  [
    {y:row1,raw:"Y",subtract:"− m̂(X)",definition:"m̂(X): predicted outcome"},
    {y:row2,raw:"W",subtract:"− ê(X)",definition:"ê(X): predicted treatment probability"}
  ].forEach(row=>{
    label(svg,rawX,row.y,row.raw,"start",BLUE,formulaSize);
    const term=label(svg,mix(predictionX,finalX,t),row.y,row.subtract,"start",RUST,formulaSize);
    term.setAttribute("opacity",.15+.85*t);
    label(svg,left,row.y+25,row.definition,"start",MUTED,small);
  });
  // As adjustment is introduced, its outputs enter tree growth. At p=1 the
  // complete route remains visible for reduced-motion readers.
  const pipelineY=narrow?row2+69:h*.64;
  const g=el(svg,"g",{opacity:.15+.85*flow});
  if(narrow){
    arrow(g,w/2,row2+36,w/2,pipelineY-21,flow);
    label(g,w/2,pipelineY,"Grow trees using the residuals","middle",BLUE,14);
    label(g,w/2,pipelineY+28,"Average the new neighbor weights","middle",BLUE,14);
    label(g,w/2,pipelineY+56,"Fit a weighted residual regression","middle",BLUE,14);
    label(g,w/2,pipelineY+83,"With intercept: slope = CATE","middle",RUST,16);
  }else{
    const centers=[w*.2,w*.5,w*.8],labels=["Grow trees","Average neighbor weights","Fit a weighted regression"];
    arrow(g,(rawX+finalX)/2,row2+35,centers[0],pipelineY-23,flow);
    labels.forEach((text,i)=>label(g,centers[i],pipelineY,text,"middle",BLUE,16));
    for(let i=0;i<2;i++)arrow(g,centers[i]+(i===0?65:112),pipelineY-5,centers[i+1]-(i===0?112:108),pipelineY-5,clamp(flow*2-i));
    label(g,w/2,pipelineY+47,"Regress residual outcome on residual treatment","middle",RUST,19);
    label(g,w/2,pipelineY+75,"Include an intercept; the weighted slope is the CATE.","middle",MUTED,14);
  }
  return "Here, randomization makes e(X) known and constant; outcome adjustment can improve precision. Residualization precedes tree growth and can change the splits and weights.";
}
function curveScene(svg,w,h,p,data){
  const narrow=w<700,left=narrow?43:80,right=w-(narrow?18:50),top=35,bottom=h-65,x=t=>left+t*(right-left),y=v=>bottom-v/2.4*(bottom-top);
  for(const tick of[0,1,2]){line(svg,left,y(tick),right,y(tick),RULE,1,"2 4");label(svg,left-9,y(tick)+4,tick,"end",MUTED);}
  for(const tick of[0,1/3,2/3,1])label(svg,x(tick),bottom+22,tick===1/3?"1/3":tick===2/3?"2/3":tick,"middle",MUTED,14);
  label(svg,left,16,"Effect on intention-to-vote score","start",MUTED,narrow?13:16);
  label(svg,(left+right)/2,h-12,"Voter ideology","middle",MUTED);
  const truth=[[0,2],[1/3,2],[1/3,1],[2/3,1],[2/3,0],[1,0]];
  el(svg,"path",{d:truth.map(([xx,yy],i)=>(i?"L":"M")+x(xx)+","+y(yy)).join(" "),fill:"none",stroke:MUTED,"stroke-width":2,"stroke-dasharray":"6 4"});
  el(svg,"path",{d:data.curve.map((d,i)=>(i?"L":"M")+x(d.x1)+","+y(d.prediction)).join(" "),fill:"none",stroke:BLUE,"stroke-width":2.7});
  const index=Math.min(data.curve.length-1,Math.floor(p*data.curve.length)),point=data.curve[index];
  line(svg,x(point.x1),bottom,x(point.x1),y(point.prediction),RUST,1,"3 3");diamond(svg,x(point.x1),y(point.prediction),6);
  const anchor=point.x1>.7?"end":"start",tx=x(point.x1)+(anchor==="end"?-10:10);
  label(svg,tx,Math.max(top+12,y(point.prediction)-14),num(point.prediction,2),anchor,RUST,15);
  // Separate labeled line samples remain meaningful without color.
  line(svg,right-(narrow?136:224),top+9,right-(narrow?115:196),top+9,BLUE,2.7);label(svg,right-(narrow?109:189),top+14,"Forest", "start",BLUE,13);
  line(svg,right-(narrow?63:98),top+9,right-(narrow?42:70),top+9,MUTED,2,"6 4");label(svg,right-(narrow?36:63),top+14,"Truth","start",MUTED,13);
  return "Move the target along voter ideology while holding assigned-canvasser ideology at 0.25. The dashed line is known truth.";
}
export function drawForestScene(svg,w,h,p,mode,data){
  svg.replaceChildren();p=clamp(p);svg.setAttribute("viewBox",`0 0 ${w} ${h}`);
  if(mode==="trees")return treeScene(svg,w,h,p,data);
  if(mode==="combine")return combineScene(svg,w,h,p,data);
  if(mode==="estimate")return estimateScene(svg,w,h,p,data);
  if(mode==="curve")return curveScene(svg,w,h,p,data);
  if(mode==="adjustment")return adjustmentScene(svg,w,h,p);
  throw new Error("Unknown forest scene: "+mode);
}
