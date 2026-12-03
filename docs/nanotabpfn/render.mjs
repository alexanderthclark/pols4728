import{renderNoise}from'./noise.mjs?v=38';
import{renderTimeSeries}from'./timeseries.mjs?v=26';
import{renderResidual}from'./residual.mjs?v=22';
import{clamp,mix,smooth,escape,difference,weighted,stage,last,queryName,maxAbs}from'./math.mjs';
const C={ink:'#242424',muted:'#606060',blue:'#234e70',rust:'#a54f32',rule:'#d5d5d5',faint:'#eeeeee'};
let EM=4,DM=4,VM=1,AM=.3;const bitmapCache=new WeakMap();
export function configure(data){EM=0;VM=0;AM=0;DM=0;for(const c of Object.values(data.conditions)){for(const s of c.stages){EM=Math.max(EM,maxAbs(s.embeddings));if(s.attention){if(s.attention.kind==='row')AM=Math.max(AM,maxAbs(s.attention.weights));if(s.attention.values)VM=Math.max(VM,maxAbs(s.attention.values));}}for(let q=0;q<4;q++)DM=Math.max(DM,maxAbs(difference(last(data.conditions.original).embeddings[16+q][2],last(c).embeddings[16+q][2])))}VM=VM||1;DM=DM||EM}
const text=(x,y,s,size=20,fill=C.ink,anchor='start',extra='')=>`<text x="${x}" y="${y}" fill="${fill}" font-size="${size}" text-anchor="${anchor}" ${extra}>${escape(s)}</text>`;
const rect=(x,y,w,h,fill='none',stroke='none',sw=1,extra='')=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${fill}" stroke="${stroke}" stroke-width="${sw}" ${extra}/>`;
const line=(x1,y1,x2,y2,stroke=C.rule,sw=1,extra='')=>`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${stroke}" stroke-width="${sw}" ${extra}/>`;
const arrow=(x1,y1,x2,y2,stroke=C.ink,sw=1.5)=>line(x1,y1,x2,y2,stroke,sw,'marker-end="url(#arrow)"');
const defs=`<defs><marker id="arrow" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0 0L7 3.5L0 7" fill="none" stroke="context-stroke"/></marker></defs>`;
function rgb(v,scale){const target=v<0?[165,79,50]:[35,78,112],t=clamp(Math.abs(v)/scale);return target.map(k=>Math.round(255+(k-255)*t))}
const color=(v,scale)=>`rgb(${rgb(v,scale).join(',')})`;
function raster(v,scale){let cache=bitmapCache.get(v);if(!cache){cache=new Map();bitmapCache.set(v,cache)}if(cache.has(scale))return cache.get(scale);const canvas=document.createElement('canvas');canvas.width=v.length;canvas.height=1;const ctx=canvas.getContext('2d'),im=ctx.createImageData(v.length,1);v.forEach((a,i)=>{im.data.set([...rgb(a,scale),255],4*i)});ctx.putImageData(im,0,0);const url=canvas.toDataURL();cache.set(scale,url);return url}
function strip(v,x,y,w,h,scale=EM,alpha=1,tip=''){return `<image x="${x}" y="${y}" width="${w}" height="${h}" href="${raster(v,scale)}" preserveAspectRatio="none" style="image-rendering:pixelated" opacity="${alpha}" ${tip?`data-tip="${escape(tip)}"`:''}/>`}
function coordinates(v,x,y,w,h,scale=EM,label='',progress=1){const cw=w/v.length,count=Math.floor(clamp(progress)*v.length);return v.slice(0,count).map((a,i)=>rect(x+i*cw,y,cw+.05,h,color(a,scale),'none',1,`data-tip="${escape(label)} · coordinate ${i+1}: ${a.toFixed(5)}"`)).join('')}
const frame=(body,desc)=>`<title>${escape(desc)}</title>${defs}${body}`;
function geometry(mobile){return mobile?{W:480,H:620,x:58,w:99,gap:23,y:70,dy:22,h:17}:{W:900,H:620,x:135,w:153,gap:44,y:70,dy:22,h:17}}
function table(data,{mobile=false,condition='original',vectors=null,from=null,t=1,spot=null,labelsTransition=false,reveal=false}={}){const g=geometry(mobile),c=data.conditions[condition],orig=data.conditions.original;let b='';['Brown','Lie down','Survived'].forEach((s,j)=>b+=text(g.x+j*(g.w+g.gap)+g.w/2,37,s,mobile?18:21,C.muted,'middle'));
for(let i=0;i<20;i++){const y=g.y+i*g.dy+(i>=16?20:0);const isQuery=i>=16;for(let j=0;j<3;j++){const x=g.x+j*(g.w+g.gap);const alpha=spot?(spot(i,j)?1:.15):1;
 b+=`<g opacity="${alpha}">`;
 if(vectors){if(reveal&&t<1){const scalar=j<2?(isQuery?data.queries.x[i-16][j]:data.context.x[i][j]):(isQuery?'?':c.labels[i]);b+=text(x+g.w/2,y+g.h-1,scalar,19,C.ink,'middle',`opacity="${1-t}"`)}if(from&&t<1)b+=strip(from[i][j],x,y,g.w,g.h,EM,1);b+=strip(vectors[i][j],x,y,g.w,g.h,EM,(from||reveal)?t:1,`${isQuery?'Query '+(i-15):'Context '+(i+1)} · ${['brown','lie down','target'][j]}`);b+=rect(x,y,g.w,g.h,'none',isQuery?C.ink:C.rule,isQuery?1.2:.5)}else{const val=j<2?(isQuery?data.queries.x[i-16][j]:data.context.x[i][j]):(isQuery?'?':c.labels[i]);const original=j<2?val:orig.labels[i];const changed=j===2&&!isQuery&&val!==original;b+=rect(x,y,g.w,g.h,'#fff',changed?C.rust:isQuery?C.ink:C.rule,changed?1.8:1);if(labelsTransition&&changed&&t<1){b+=text(x+g.w/2,y+g.h-1,original,19,C.ink,'middle',`opacity="${1-t}"`);b+=text(x+g.w/2,y+g.h-1,val,19,C.rust,'middle',`opacity="${t}"`)}else b+=text(x+g.w/2,y+g.h-1,val,19,changed?C.rust:C.ink,'middle');}b+='</g>';}
}b+=line(g.x-5,g.y+16*g.dy+3,g.x+3*g.w+2*g.gap+5,g.y+16*g.dy+3,C.rule,1,'stroke-dasharray="4 5"');b+=text(g.x,g.y+20*g.dy+60,'Context above. Queries below.',mobile?17:19,C.muted);return b}
function embeddingAnswer(data,t){
 const c=data.conditions.original,before=stage(c,'embed').embeddings,after=stage(c,'block1-feature').embeddings;
 const contextRows=[0,1].map(a=>data.context.x.findIndex(row=>row[0]===0&&row[1]===a)).sort((a,b)=>a-b);
 const rows=[...contextRows,16,17],left=175,right=550,width=285;
 let body=text(left+width/2,85,'Before attention',24,C.muted,'middle')+text(right+width/2,85,'After feature attention',24,C.muted,'middle');
 rows.forEach((row,i)=>{
  const y=150+i*100,label=row<16?`Context ${row+1}`:`Query ${row-15}`;
  body+=text(30,y+25,label,22,C.ink);
  body+=coordinates(before[row][0],left,y,width,36,EM,`${label}, brown = 0, before attention`)+rect(left,y,width,36,'none',C.rule);
  body+=arrow(left+width+20,y+18,right-20,y+18,C.muted);
  body+=`<g opacity="${t}">`+coordinates(after[row][0],right,y,width,36,EM,`${label}, brown = 0, after feature attention`)+rect(right,y,width,36,'none',C.rule)+'</g>';
 });
 body+=text(450,595,'The brown = 0 cell in each encounter',22,C.muted,'middle');
 return body;
}
function hero(){return '<image href="../tabular-foundation-models/assets/learning-tables.png" x="0" y="0" width="900" height="600" preserveAspectRatio="xMidYMid meet"/>'}
function bearRule(data){
 const leaves=[{x:110,parent:225,action:'Fight (0)',p:data.meta.p_match},{x:325,parent:225,action:'Lie down (1)',p:data.meta.p_mismatch},{x:575,parent:675,action:'Fight (0)',p:data.meta.p_mismatch},{x:790,parent:675,action:'Lie down (1)',p:data.meta.p_match}];
 let b=line(450,107,225,208,C.rule,2)+line(450,107,675,208,C.rule,2);
 b+=rect(350,47,200,60,'#fff',C.ink,1.5)+text(450,86,'Bear type',28,C.ink,'middle');
 b+=text(290,155,'Black (0)',24,C.ink,'middle')+text(610,155,'Brown (1)',24,C.ink,'middle');
 for(const x of [225,675])b+=rect(x-90,208,180,50,'#fff',C.ink,1.2)+text(x,241,'Response',26,C.ink,'middle');
 for(const leaf of leaves){
  const high=leaf.p>.5,tone=high?C.blue:C.rust;
  b+=line(leaf.parent,258,leaf.x,350,C.rule,2)+rect(leaf.x-83,295,166,35,'#fff')+text(leaf.x,320,leaf.action,23,C.ink,'middle');
  b+=rect(leaf.x-83,350,166,75,high?'#eef3f7':'#fbf1ed',tone,1.2)+text(leaf.x,400,`${(leaf.p*100).toFixed(1)}%`,38,tone,'middle');
 }
 b+=text(450,462,'Probability of survival',23,C.muted,'middle');
 b+=text(450,540,'We will test how well TFMs learn this relationship.',26,C.ink,'middle');
 b+=text(450,578,'Recall CART-based algorithms struggled.',22,C.muted,'middle');
 return b;
}
function feature(data,t,mobile,condition='original',block=0,head=0,q=3){const c=data.conditions[condition],s=stage(c,`block${block+1}-feature`),before=block?stage(c,`block${block}-mlp`):stage(c,'embed');const v0=before.embeddings[16+q],v1=s.embeddings[16+q],w=s.attention.weights[16+q][head][2];const W=mobile?480:900,x=mobile?30:95,gap=mobile?20:45,cw=(W-2*x-2*gap)/3,yy=mobile?170:185;let b=text(W/2,80,queryName(data.queries.x[q]),mobile?23:28,C.ink,'middle');['Brown','Lie down','Target'].forEach((label,j)=>{const xx=x+j*(cw+gap);b+=text(xx+cw/2,yy-25,label,20,C.muted,'middle');b+=strip(v0[j],xx,yy,cw,40,EM);b+=rect(xx,yy,cw,40,'none',j===2?C.blue:C.rule,j===2?2:1);});
for(let j=0;j<3;j++){const xx=x+j*(cw+gap)+cw/2,tx=x+2*(cw+gap)+cw/2,y2=yy+175;const opacity=.2+.8*t;b+=`<path d="M${xx} ${yy+45}C${xx} ${yy+100},${tx} ${yy+115},${tx} ${y2}" fill="none" stroke="${C.blue}" stroke-width="${1+8*w[j]}" opacity="${opacity}"/>`;b+=text(xx,yy+80,`${(w[j]*100).toFixed(1)}%`,mobile?18:20,C.blue,'middle');}b+=strip(v1[2],x+2*(cw+gap),yy+183,cw,40);b+=text(W/2,yy+295,'Updated target · all heads + residual + LayerNorm',mobile?18:23,C.muted,'middle');return b}
function rows(data,t,mobile,condition='original',block=0,head=0,q=3){
 const c=data.conditions[condition],s=stage(c,'block'+(block+1)+'-row'),before=stage(c,'block'+(block+1)+'-feature'),weights=s.attention.weights[2][head][16+q];
 const W=mobile?480:900,x=mobile?35:120,y=105,dy=22,vw=mobile?175:245,bx=mobile?240:460,bw=mobile?185:260,max=Math.max(...weights);
 let b=text(x,50,'Context target cells',mobile?19:23,C.muted)+text(x,78,'After feature attention',mobile?16:19,C.muted)+text(bx,50,'Target’s attention',mobile?19:23,C.muted);
 for(let i=0;i<16;i++){
  b+=strip(before.embeddings[i][2],x,y+i*dy,vw,15,EM,1,'Context '+(i+1)+' target embedding, after feature attention');
  b+=rect(bx,y+i*dy,bw*weights[i]/max*t,15,C.blue,'none',1,'data-tip="Query target reads context '+(i+1)+' target: '+(weights[i]*100).toFixed(2)+'%"');
 }
 const qy=510;
 b+=arrow(x+vw/2,470,x+vw/2,qy-10,C.ink)+strip(before.embeddings[16+q][2],x,qy,vw,27)+strip(s.embeddings[16+q][2],x,qy,vw,27,EM,t)+rect(x,qy,vw,27,'none',C.ink,1.5);
 b+=text(bx,qy+19,'Updated query target',mobile?18:24)+text(bx,qy+49,queryName(data.queries.x[q]),mobile?16:20,C.muted);
 b+=text(W/2,610,'Each context target already contains information from its row.',mobile?16:21,C.muted,'middle');
 return b;
}
function rowCells(data,column=2,reader=19,t=1){
 const labels=['Brown','Lie down','Target'],c=data.conditions.original;
 const col=Number.isInteger(column)&&column>=0&&column<3?column:2;
 const row=Number.isInteger(reader)&&reader>=0&&reader<20?reader:19;
 const x=200,w=120,gap=50,y=72,dy=23,h=21,queryGap=24;
 const rowY=i=>y+i*dy+(i>=16?queryGap:0),sourceFill='#e5eef5';
 let b='';
 labels.forEach((label,j)=>{
  const xx=x+j*(w+gap),selected=j===col;
  b+=`<g data-row-column="${j}" role="button" tabindex="0" aria-label="Inspect ${label} column" aria-pressed="${selected}" style="cursor:pointer">`;
  b+=rect(xx-4,24,w+8,37,'#fff')+text(xx+w/2,49,label,22,selected?C.blue:C.muted,'middle');
  if(selected)b+=line(xx+10,59,xx+w-10,59,C.blue,2);
  b+='</g>';
 });
 for(let i=0;i<20;i++){
  const yy=rowY(i),isQuery=i>=16,rowLabel=isQuery?`Query ${i-15}`:`Context ${i+1}`;
  b+=text(x-20,yy+h/2+1,isQuery?i-15:i+1,15,C.muted,'end','dominant-baseline="middle"');
  for(let j=0;j<3;j++){
   const xx=x+j*(w+gap),source=i<16&&j===col,selected=i===row&&j===col;
   const value=j<2?(isQuery?data.queries.x[i-16][j]:data.context.x[i][j]):(isQuery?'?':c.labels[i]);
   const label=`Inspect ${rowLabel}, ${labels[j]} = ${value}`;
   b+=`<g data-row-reader="${i}" data-row-column="${j}"${source?' data-attention-source="true"':''}${selected?' data-selected-reader="true"':''} role="button" tabindex="0" aria-label="${escape(label)}" aria-pressed="${selected}" style="cursor:pointer">`;
   b+=rect(xx,yy,w,h,'#fff',C.rule,.8);
   if(source)b+=rect(xx,yy,w,h,sourceFill,C.blue,1.1,`opacity="${clamp(t*21-i)}"`);
   if(selected)b+=rect(xx,yy,w,h,'none',C.rust,3);
   b+=text(xx+w/2,yy+h/2+1,value,18,selected?C.rust:C.ink,'middle','dominant-baseline="middle"');
   b+='</g>';
  }
 }
 const contextBottom=rowY(15)+h,queryTop=rowY(16),queryBottom=rowY(19)+h;
 const bandX=147;
 b+=`<path d="M${bandX+9} ${y}H${bandX}V${contextBottom}H${bandX+9}M${bandX+9} ${queryTop}H${bandX}V${queryBottom}H${bandX+9}" fill="none" stroke="${C.rule}" stroke-width="1.5"/>`;
 b+=text(130,(y+contextBottom)/2+6,'Context',20,C.muted,'end')+text(130,(queryTop+queryBottom)/2+6,'Queries',20,C.muted,'end');
 b+=line(x-4,(contextBottom+queryTop)/2,x+3*w+2*gap+4,(contextBottom+queryTop)/2,C.rule,1,'stroke-dasharray="4 5"');
 const cellRight=x+col*(w+gap)+w,bracketX=cellRight+16,readerY=rowY(row)+h/2;
 b+=`<path d="M${cellRight+7} ${y}H${bracketX}V${contextBottom}H${cellRight+7}" fill="none" stroke="${C.blue}" stroke-width="1.5" pathLength="1" stroke-dasharray="${clamp(t/.78)} 1"/>`;
 const arrival=clamp((t-.78)/.22);
 if(row>=16)b+=line(bracketX,contextBottom,bracketX,contextBottom+(readerY-contextBottom)*arrival,C.blue,1.5);
 b+=`<g opacity="${arrival}">`+arrow(bracketX,readerY,cellRight+3,readerY,C.blue,1.5)+'</g>';
 b+=rect(713,221,21,18,sourceFill,C.blue,1.1)+text(747,235,'16 context',19,C.blue)+text(747,260,'sources',19,C.blue);
 b+=rect(713,309,21,18,'#fff',C.rust,2.5)+text(747,324,'Reader',19,C.rust);
 b+=text(713,354,row<16?`Context ${row+1}`:`Query ${row-15}`,19,C.ink)+text(713,380,labels[col],19,C.muted);
 b+=text(450,602,'Cell labels shown; attention uses updated vectors.',20,C.muted,'middle');
 return b;
}
function informationFlow(data,t){
 const c=data.conditions.original,initial=stage(c,'embed').embeddings,within=stage(c,'block1-feature').embeddings,across=stage(c,'block1-row').embeddings;
 const first=clamp(t*2),second=clamp(t*2-1),xs=[190,410,630],width=160;
 let b='';
 ['Brown','Lie down','Target'].forEach((label,j)=>b+=text(xs[j]+width/2,58,label,24,C.muted,'middle'));
 [{row:1,y:190,label:'Context 2'},{row:19,y:435,label:'Query 4'}].forEach(({row,y,label})=>{
  b+=text(25,y+26,label,23,C.ink);
  xs.forEach((x,j)=>{
   const onPath=(row===1&&(j===0||j===2))||(row===19&&j===2);
   b+='<g opacity="'+(onPath?1:.2)+'">';
   b+=strip(initial[row][j],x,y,width,38,EM,1,label+' · initial '+['Brown','Lie down','Target'][j]);
   if(row!==1||j!==0)b+=strip(within[row][j],x,y,width,38,EM,first,label+' · after within-row attention');
   if(row===19&&j===2)b+=strip(across[row][j],x,y,width,38,EM,second,'Query 4 target · after across-row attention');
   b+=rect(x,y,width,38,'none',onPath?C.blue:C.rule,onPath?1.5:1)+'</g>';
  });
 });
 b+=text(490,100,'1 · Across the row',24,C.blue,'middle');
 b+='<path d="M270 184 C270 108 710 108 710 184" fill="none" stroke="'+C.blue+'" stroke-width="2.5" pathLength="1" stroke-dasharray="'+first+' 1"/>';
 if(first>.98)b+=arrow(710,177,710,184,C.blue,2.5);
 b+='<g opacity="'+second+'">'+text(680,337,'2 · Down the column',24,C.blue,'end')+arrow(710,240,710,422,C.blue,2.5)+'</g>';
 b+=text(450,580,'Different row. Different column. One block.',23,C.muted,'middle');
 return b;
}
function values(data,t,mobile,condition='original',block=0,head=0,q=3){
 const c=data.conditions[condition],s=stage(c,`block${block+1}-row`),weights=s.attention.weights[2][head][16+q],vs=s.attention.values?.[2]?.[head];
 if(!vs)return rows(data,t,mobile,condition,block,head,q);
 const W=mobile?480:900,x=mobile?25:50,y=100,dy=23,vw=mobile?200:255,bx=mobile?245:350,bw=mobile?100:150,max=Math.max(...weights);
 const revealed=weights.map((w,i)=>w*clamp(t*weights.length-i)),out=weighted(revealed,vs);
 // Label dominant sources, leaving the remaining rows available through hover.
 const prominent=weights.map(w=>w>=.8*max&&w>=2/weights.length);
 let b=text(x,y-35,'Context target values',22,C.muted)+text(bx,y-35,'Weights',mobile?20:22,C.muted);
 if(!mobile&&prominent.some(Boolean))b+=text(525,y-35,'Context row',22,C.muted);
 for(let i=0;i<weights.length;i++){
  const yy=y+i*dy,alpha=clamp(t*weights.length-i),label=`${i+1} · ${queryName(data.context.x[i])} · ${c.labels[i]?'survived':'died'}`;
  const tip=`Context ${label} · attention ${(weights[i]*100).toFixed(2)}%`;
  b+=strip(vs[i],x,yy,vw,16,VM,1,tip);
  b+=rect(bx,yy,bw*revealed[i]/max,16,C.blue,'none',1,`data-tip="${escape(tip)}"`);
  if(!mobile&&prominent[i]){
   b+=text(bx+bw*weights[i]/max-8,yy+13,`${(weights[i]*100).toFixed(1)}%`,17,'white','end',`opacity="${clamp((alpha-.8)*5)}"`);
   b+=text(525,yy+14,label,19,C.ink,'start',`opacity="${alpha}"`);
  }
 }
 b+=arrow(mobile?390:870,130,mobile?390:870,495,C.ink);
 b+=coordinates(out,x,530,mobile?350:820,35,VM,`Head ${head+1} output for ${queryName(data.queries.x[q])} query-target cell`);
 b+=text(W/2,605,'One head’s output for this query-target cell',mobile?20:24,C.muted,'middle');
 return b;
}
function predictions(data,mobile,condition='original',t=1,showVectors=true){const c=data.conditions[condition],base=data.conditions.original,W=mobile?480:900,x=mobile?25:65,vx=mobile?25:300,vw=mobile?240:255,bx=mobile?310:645,bw=mobile?125:180;let b='';data.queries.x.forEach((query,q)=>{const y=90+q*125,p=mix(base.probabilities[q][1],c.probabilities[q][1],t);b+=text(x,y,queryName(query),mobile?23:24);if(showVectors){b+=strip(last(base).embeddings[16+q][2],vx,y+20,vw,25);if(condition!=='original')b+=strip(last(c).embeddings[16+q][2],vx,y+20,vw,25,EM,t);}b+=rect(bx,y+20,bw,25,'#f2f2f2');b+=rect(bx,y+20,bw*p,25,C.blue);b+=text(bx+bw*p,y+7,`${(p*100).toFixed(1)}%`,mobile?20:24,C.blue,p>.86?'end':'start');const oracle=query[0]===query[1]?1/(1+Math.exp(-1)):1/(1+Math.exp(1));b+=line(bx+bw*oracle,y+14,bx+bw*oracle,y+50,C.ink,1,'stroke-dasharray="3 3"');});b+=text(W/2,605,'Dashed marks: generating probabilities',mobile?17:21,C.muted,'middle');return b}
function comparison(data,t,mobile,condition='shuffled',q=3){
 const base=data.conditions.original,c=data.conditions[condition],a=last(base).embeddings[16+q][2],b=last(c).embeddings[16+q][2],d=difference(a,b),W=mobile?480:900,x=mobile?28:65,w=W-2*x;
 let s=text(W/2,60,queryName(data.queries.x[q]),mobile?23:28,C.ink,'middle');
 const names=['Original',({original:'Original',shuffled:'Shuffled',flipped:'Flipped',allzero:'All zero'})[condition],'Difference'];
 // Reveal recorded coordinates, then their exact differences. No intermediate
 // activation or probability is presented as another model prediction.
 const progress=[1,clamp(t/.45),clamp((t-.45)/.4)];
 [a,b,d].forEach((v,i)=>{
  const y=145+i*100;
  s+=`<g data-comparison-row="${i}">`+text(x,y-18,names[i],mobile?20:23,C.muted);
  s+=coordinates(v,x,y,w,38,i===2?DM:EM,names[i],progress[i]);
  s+=rect(x,y,w,38,'none',C.rule,1)+'</g>';
 });
 const p0=base.probabilities[q][1],p1=c.probabilities[q][1];
 s+=text(x,490,`${(p0*100).toFixed(1)}%`,mobile?45:55,C.blue);
 if(t>=.9)s+='<g data-comparison-prediction="changed">'+arrow(x+135,474,x+195,474,C.muted)+text(x+225,490,`${(p1*100).toFixed(1)}%`,mobile?45:55,C.rust)+'</g>';
 s+=text(x,530,'Predicted survival',mobile?20:23,C.muted);
 s+=text(W/2,605,'The same coordinate stays in the same position.',mobile?17:21,C.muted,'middle');
 return s;
}
function attentionComparison(data,t,mobile,condition='allzero',block=2,head=0,q=3){
 const a=stage(data.conditions.original,`block${block+1}-row`).attention,b=stage(data.conditions[condition],`block${block+1}-row`).attention,wa=a.weights[2][head][16+q],wb=b.weights[2][head][16+q],W=mobile?480:900,x=mobile?35:90,y=85,bw=mobile?170:290,max=Math.max(...wa,...wb),rx=mobile?275:550;
 let s=text(x,y-25,'Original',22,C.muted)+text(rx,y-25,condition==='allzero'?'All zero':'Changed',22,C.muted);
 // All changed bars reach their measured lengths before the resulting head
 // output is revealed; the output always uses all sixteen exact weights.
 const bars=clamp(t/.7),output=clamp((t-.7)/.3);
 for(let i=0;i<16;i++){
  s+=rect(x,y+i*21,bw*wa[i]/max,13,C.blue,'none',1,`data-tip="Context ${i+1}: ${(100*wa[i]).toFixed(2)}%"`);
  s+=rect(rx,y+i*21,bw*wb[i]/max*bars,13,C.rust,'none',1,`data-attention-condition="changed"${bars===1?` data-tip="Context ${i+1}: ${(100*wb[i]).toFixed(2)}%"`:''}`);
 }
 if(a.values&&b.values){
  const va=weighted(wa,a.values[2][head]),vb=weighted(wb,b.values[2][head]);
  s+=text(x,475,'Head outputs',22,C.muted);
  s+=coordinates(va,x,500,bw,34,VM,'Original head output');
  s+='<g data-attention-output="changed">'+coordinates(vb,rx,500,bw,34,VM,'Changed head output',output)+'</g>';
  s+=text(W/2,565,'Weighted sums of values',mobile?18:22,C.muted,'middle');
 }
 s+=text(W/2,605,'Bar length is attention weight.',mobile?18:22,C.muted,'middle');
 return s;
}
function attentionMaps(data,mobile,condition,block,head,q){const c=data.conditions[condition],f=stage(c,`block${block+1}-feature`).attention.weights[16+q][head],r=stage(c,`block${block+1}-row`).attention.weights[2][head],W=mobile?480:900,cw=mobile?54:72,x=mobile?160:160,yy=mobile?85:130;let s=text(mobile?240:265,mobile?45:65,'Across columns',24,C.ink,'middle');for(let i=0;i<3;i++)for(let j=0;j<3;j++)s+=rect(x+j*cw,yy+i*cw,cw-3,cw-3,color(f[i][j],1),'none',1,`data-tip="Reader ${['brown','lie down','target'][i]} · source ${['brown','lie down','target'][j]}: ${(f[i][j]*100).toFixed(3)}%"`)+text(x+j*cw+cw/2,yy+i*cw+cw/2+6,f[i][j].toFixed(2),mobile?16:20,f[i][j]>.5?'white':C.ink,'middle');['B','A','Y'].forEach((n,j)=>s+=text(x+j*cw+cw/2,yy-12,n,19,C.muted,'middle'));const x2=mobile?45:510,y2=mobile?390:170,ww=mobile?390:335,hh=mobile?37:45;const max=AM;s+=text(x2+ww/2,y2-45,'Across rows',24,C.ink,'middle');for(let i=0;i<4;i++)for(let j=0;j<16;j++)s+=rect(x2+j*ww/16,y2+i*hh,ww/16-1,hh-3,color(r[16+i][j],max),'none',1,`data-tip="${queryName(data.queries.x[i])} reads context ${j+1}: ${(100*r[16+i][j]).toFixed(3)}%"`);s+=rect(x2-4,y2+q*hh-3,ww+8,hh+2,'none',C.ink,1.5);s+=text(x2+ww/2,y2+4*hh+30,'16 context sources',mobile?19:21,C.muted,'middle');if(!mobile)s+=text(x2+ww/2,y2+4*hh+66,'Four query-target readers',19,C.muted,'middle');return s}
function performance(data,mobile){const W=mobile?480:900;const e=data.evaluation;let b=text(W/2,110,'Measured predictions',mobile?28:34,C.ink,'middle');if(!e)return b+text(W/2,270,'See the recorded evaluation.',22,C.muted,'middle');const result=e.summary??e;const auc=result.original?.mean_auc;const vals=[['nanoTabPFN',auc,C.blue],['Population oracle',1/(1+Math.exp(-1)),C.muted]];if(typeof auc!=='number')return b+text(W/2,290,'Evaluation results in About this model.',mobile?21:25,C.muted,'middle');const x=mobile?35:95,w=W-2*x;vals.forEach(([label,a,col],i)=>{const y=235+i*135;b+=text(x,y-25,label,23,C.ink)+rect(x,y,w,30,'#f0f0f0')+rect(x,y,w*a,30,col)+text(x+w*a,y+65,a.toFixed(3),30,col,'middle')});b+=text(W/2,585,'ROC AUC · higher is better',mobile?20:24,C.muted,'middle');return b}
function comprehension(scene){
 let b='';
 if(scene.view==='checkTimeOrder'){
  b+=text(60,110,'Time features and model inputs are fixed.',28,C.muted);
  b+=text(60,190,'Shuffle the context rows.',32)+text(60,235,'Do the forecasts change?',32);
  if(scene.answer)b+=text(60,335,'No. Time is carried by the features.',26,C.blue)+text(60,390,'Move each target with its complete feature row.',23,C.muted)+text(60,470,'Reorder query rows: their predictions reorder too.',23,C.muted);
 }else if(scene.view==='checkOrder'){
  b+=text(60,90,'Shuffle the context rows.',32)+text(60,135,'Do predictions change?',30);
  if(scene.answer)b+=text(60,195,'Predictions stay the same.',25,C.blue)+text(60,232,'Keep each label attached to its row.',23,C.muted);
  b+=text(60,340,'Shuffle the predictor columns.',32)+text(60,385,'Do predictions change?',30);
  if(scene.answer)b+=text(60,445,'Predictions stay the same.',25,C.blue)+text(60,482,'Use the same order in context and queries;',23,C.muted)+text(60,519,'keep the target separate.',23,C.muted);
 }else{
  b+=text(60,130,'A new dataset has an extra predictor.',32)+text(60,180,'Can the same checkpoint handle it?',30);
  if(scene.answer)b+=text(60,285,'Yes. Each new cell becomes another token.',26,C.blue)+text(60,330,'Use the new column in both context and queries.',23,C.muted)+text(60,405,'The learned network parameters stay fixed.',23,C.muted)+text(60,450,'Predictions—and accuracy—can change.',23,C.muted);
 }
 return b;
}
export function renderScene(data,scene,phase,mobile){const t=smooth(clamp((phase-.12)/.67)),c=data.conditions.original;let b='';if(['attentionProduct','residualBlock'].includes(scene.view))return frame(renderResidual(scene.view),scene.title+' '+scene.caption);if(scene.view.startsWith('ts'))return frame(renderTimeSeries(scene.view,t,scene),scene.title+' '+scene.caption);if(scene.view.startsWith('noise'))return frame(renderNoise(data.noise,scene.view,t,scene),scene.title+' '+scene.caption);switch(scene.view){case'checkTimeOrder':case'checkOrder':case'checkColumn':b=comprehension(scene);break;case'hero':b=hero(mobile);break;case'bearRule':b=bearRule(data);break;case'table':b=table(data,{mobile});break;case'embed':b=table(data,{mobile,vectors:stage(c,'embed').embeddings,t,reveal:true});break;case'embeddingQuestion':b=table(data,{mobile:false,spot:(i,j)=>j===0&&(i<16?data.context.x[i][0]:data.queries.x[i-16][0])===0});break;case'embeddingAnswer':b=embeddingAnswer(data,t);break;case'features':b=feature(data,t,mobile);break;case'rows':b=rowCells(data,scene.column,scene.reader,t);break;case'informationFlow':b=informationFlow(data,t);break;case'values':b=values(data,t,false);break;case'repeat':{const index=Math.min(2,Math.floor(t*3));const next=stage(c,`block${index+1}-mlp`),prev=index?stage(c,`block${index}-mlp`):stage(c,'block1-row');b=table(data,{mobile,vectors:next.embeddings,from:prev.embeddings,t:clamp(t*3-index)});b+=text(mobile?240:450,605,`Block ${index+1} of 3`,mobile?20:24,C.blue,'middle');break}case'decode':b=predictions(data,mobile);break;case'intervention':b=table(data,{mobile,condition:scene.condition,t,labelsTransition:true});break;case'comparison':b=comparison(data,t,mobile,scene.condition);break;case'attentionComparison':b=attentionComparison(data,t,mobile,scene.condition);break;case'performance':b=performance(data,mobile);break}return frame(b,scene.title.replace(/<[^>]*>/g,'')+' '+scene.caption)}
export function renderExplore(data,{view='embeddings',condition='shuffled',query=3,block=2,head=0,mobile=false}){const b=view==='embeddings'?comparison(data,1,mobile,condition,query):view==='attention'?attentionMaps(data,mobile,condition,block,head,query):values(data,1,mobile,condition,block,head,query);return frame(b,`Inspect ${view}, ${condition} labels, ${queryName(data.queries.x[query])}, block ${block+1}, head ${head+1}.`)}
