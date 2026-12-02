const NS = 'http://www.w3.org/2000/svg';
const XHTML = 'http://www.w3.org/1999/xhtml';
const C = {blue:'#234e70',rust:'#a54f32',ink:'#242424',muted:'#606060',rule:'#767676',light:'#dedede'};
const clamp = x => Math.max(0,Math.min(1,x));
const smooth = x => {const t=clamp(x);return t*t*(3-2*t);};
const mathCache = new Map();

// A separate, explicitly illustrative region. These are not observations from
// the unadjusted GRF fit. With e = 1/2, treatment residuals are -1/2 and +1/2.
const points = [-1,1].flatMap(sign=>[.45,.60,.90,1.05].map(y=>({w:sign*.5,y:sign*y})));
const bestSlope = points.reduce((sum,d)=>sum+d.w*d.y,0)/points.reduce((sum,d)=>sum+d.w*d.w,0);
const loss = t => points.reduce((sum,d)=>sum+(d.y-t*d.w)**2,0)/points.length;

function add(parent,tag,attrs={},content){
  const el=document.createElementNS(NS,tag);
  for(const [key,value] of Object.entries(attrs)) el.setAttribute(key,value);
  if(content!==undefined) el.textContent=content;
  parent.append(el);return el;
}
function label(parent,x,y,content,{size=14,anchor='start',fill=C.muted,...attrs}={}){
  return add(parent,'text',{x,y,'text-anchor':anchor,style:`font:${size}px Arial,Helvetica,sans-serif;fill:${fill}`,...attrs},content);
}
function line(parent,x1,y1,x2,y2,attrs={}){
  return add(parent,'line',{x1,y1,x2,y2,stroke:C.rule,'stroke-width':1,...attrs});
}
function math(parent,x,y,width,height,tex,size=20,align='center'){
  const outer=add(parent,'foreignObject',{x,y,width,height,overflow:'visible'});
  const inner=document.createElementNS(XHTML,'div');
  inner.style.cssText=`height:100%;display:flex;align-items:center;justify-content:${align};font-size:${size}px;line-height:1.2;color:${C.blue};`;
  if(window.katex){
    if(!mathCache.has(tex)) mathCache.set(tex,window.katex.renderToString(tex,{throwOnError:true}));
    inner.innerHTML=mathCache.get(tex);
  }else inner.textContent=tex;
  outer.append(inner);return outer;
}

/** One scroll-controlled candidate effect, with its actual residuals and loss. */
export function drawRLoss(svg,width,height,progress){
  const p=clamp(progress),narrow=width<700,compact=height<350;
  const t=-.25+(bestSlope+.25)*smooth((p-.12)/.70);
  const value=loss(t),font=narrow?11:14;
  const root=add(svg,'g',{'data-r-loss':'true','data-candidate-effect':t,'data-region-loss':value});
  add(root,'desc',{},'Illustrative observations in one region: controls in the left stack and treated observations in the right stack. The axes show outcome and treatment residuals. A candidate constant treatment effect changes the line through the origin; vertical errors change and their mean square shrinks as the candidate approaches the best slope.');

  math(root,0,0,width/2,36,String.raw`\widetilde Y_i=Y_i-\widehat m_i`,narrow?15:23);
  math(root,width/2,0,width/2,36,String.raw`\widetilde W_i=W_i-\widehat e_i`,narrow?15:23);
  label(root,width*.25,45,'Outcome residual',{anchor:'middle',size:font});
  label(root,width*.75,45,'Treatment residual',{anchor:'middle',size:font});
  math(root,0,53,width,narrow?51:64,String.raw`\widehat L_R(f)=\frac1n\sum_i\left[\widetilde Y_i-\widetilde W_i f(X_i)\right]^2`,narrow?16:28);

  const top=narrow?128:154,bottom=height-(narrow?48:82);
  const left=narrow?31:Math.max(48,width*.09);
  const right=narrow?width*.60:width*.48;
  const sx=w=>left+(w+.75)/1.5*(right-left);
  const sy=y=>bottom-(y+1.35)/2.7*(bottom-top);
  const plotMid=(left+right)/2;
  if(narrow) label(root,plotMid,top-13,'One region',{anchor:'middle',size:font});
  else math(root,left,top-42,right-left,38,String.raw`\text{One region: }f(X_i)=t`,20);
  line(root,left,sy(0),right,sy(0),{stroke:C.light});
  line(root,sx(0),top,sx(0),bottom,{stroke:C.light});
  for(const v of [-1,0,1]) label(root,left-7,sy(v)+4,String(v),{anchor:'end',size:font});
  for(const [v,group] of [[-.5,'Control'],[.5,'Treated']]){
    label(root,sx(v),bottom+17,group,{anchor:'middle',size:font,fill:C.ink});
    label(root,sx(v),bottom+33,v<0?'−0.5':'+0.5',{anchor:'middle',size:font});
  }
  // Leave enough height for KaTeX accents; the former boxes clipped the tildes.
  math(root,Math.max(0,left-51),top-34,56,42,String.raw`\widetilde{Y}_i`,narrow?17:23);
  math(root,plotMid-(narrow?24:36),bottom+(narrow?4:36),narrow?48:72,42,String.raw`\widetilde{W}_i`,narrow?17:23);

  // One square makes the squared-error geometry legible; all eight vertical
  // error segments contribute to the displayed mean loss.
  const focus=points[points.length-1],errorPixels=Math.abs(sy(focus.y)-sy(t*focus.w));
  add(root,'rect',{x:sx(focus.w)-errorPixels,y:Math.min(sy(focus.y),sy(t*focus.w)),width:errorPixels,height:errorPixels,fill:C.rust,'fill-opacity':.10,stroke:C.rust,'stroke-width':1,'data-squared-error':(focus.y-t*focus.w)**2});
  for(const d of points){
    line(root,sx(d.w),sy(d.y),sx(d.w),sy(t*d.w),{stroke:C.rust,'stroke-width':1.3,'stroke-dasharray':'3 3'});
  }
  line(root,sx(-.7),sy(-.7*t),sx(.7),sy(.7*t),{stroke:C.blue,'stroke-width':2.4});
  for(const d of points) add(root,'circle',{cx:sx(d.w),cy:sy(d.y),r:narrow?3.2:4.4,fill:'white',stroke:C.ink,'stroke-width':1.4});

  if(narrow){
    const x=width*.65,boxWidth=width-x;
    math(root,x,top-7,boxWidth,26,String.raw`f(X_i)=t`,15);
    math(root,x,top+(compact?25:43),boxWidth,27,`t=${t.toFixed(2)}`,17);
    label(root,x+boxWidth/2,top+(compact?69:103),'R-loss in this region',{anchor:'middle',size:10.5});
    label(root,x+boxWidth/2,top+(compact?94:132),value.toFixed(3),{anchor:'middle',size:22,fill:C.rust});
  }else{
    const x0=width*.64,x1=width*.94,y0=top,y1=bottom;
    const lx=s=>x0+(s+.5)/3*(x1-x0),ly=v=>y1-v/1.15*(y1-y0);
    label(root,(x0+x1)/2,top-13,'R-loss in this region',{anchor:'middle',size:font});
    line(root,x0,y0,x0,y1);line(root,x0,y1,x1,y1);
    for(const v of [0,.5,1]){line(root,x0-4,ly(v),x0,ly(v));label(root,x0-9,ly(v)+4,String(v),{anchor:'end',size:12});}
    for(const v of [0,1,2]) label(root,lx(v),y1+18,String(v),{anchor:'middle',size:12});
    const curve=Array.from({length:81},(_,i)=>{const s=-.5+3*i/80;return `${i?'L':'M'}${lx(s)},${ly(loss(s))}`;}).join(' ');
    add(root,'path',{d:curve,fill:'none',stroke:C.blue,'stroke-width':2.2});
    line(root,lx(t),ly(value),lx(t),y1,{stroke:C.rust,'stroke-dasharray':'3 3'});
    add(root,'circle',{cx:lx(t),cy:ly(value),r:5,fill:C.rust});
    label(root,Math.min(x1-48,lx(t)+12),Math.max(y0+13,ly(value)-13),value.toFixed(3),{size:16,fill:C.rust});
    math(root,x0,y1+24,x1-x0,26,`t=${t.toFixed(2)}`,19);
  }
  return 'The fitted tree below omits outcome adjustment. GRF uses a gradient approximation to score cuts.';
}
